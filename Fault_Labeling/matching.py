"""Read-only preprocessed DB loading and physics-based sensor-hit-to-decision matching."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import FaultLabelingConfig


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 fingerprint of a file in streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_preprocessed_database_readonly(
    db_path: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Open `preprocessed_4h.db` strictly in SQLite read-only mode and load all 4 tables."""
    if not db_path.exists():
        raise FileNotFoundError(f"Preprocessed database not found: {db_path}")

    sha256 = compute_file_sha256(db_path)
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        tables = {
            "decision": pd.read_sql_query("SELECT * FROM decision ORDER BY t_ms, id", conn),
            "sensor_hit": pd.read_sql_query("SELECT * FROM sensor_hit ORDER BY t_ms, id", conn),
            "event": pd.read_sql_query("SELECT * FROM event ORDER BY t_ms, id", conn),
            "machine_state": pd.read_sql_query("SELECT * FROM machine_state ORDER BY run_id, t_ms", conn),
        }
    finally:
        conn.close()

    meta = {
        "source_path": str(db_path.resolve()),
        "source_name": db_path.name,
        "size_bytes": db_path.stat().st_size,
        "sha256": sha256,
        "integrity_check": integrity,
        "row_counts": {k: len(v) for k, v in tables.items()},
    }
    return tables, meta


def match_sensor_hits_to_decisions(
    decisions: pd.DataFrame,
    sensor_hits: pd.DataFrame,
    cfg: FaultLabelingConfig,
    tolerance_cups: float | None = None,
) -> tuple[pd.DataFrame, set[int]]:
    """Match every `sensor_hit` to physically plausible preceding `decision` records.

    Uses grouped lookup by `(run_id, lane, cup_index)` and binary search on `t_ms`
    so every preceding candidate within `[expected - tol, expected + tol]` cups of
    estimated belt movement is evaluated (never blindly selecting the latest decision).

    Enforces strict one-to-one matching:
    - 0 plausible candidates -> `unmatched_sensor_hit`
    - >1 plausible candidates -> `ambiguous_sensor_hit`
    - Multiple sensor hits claiming the same `decision_id` -> all marked `ambiguous_sensor_hit`
    - Unique valid match with `outlet == 0` -> `expected_sensor_hit`
    - Unique valid match with `outlet > 0` and valid solenoid -> `observed_missed_ejection`

    Returns:
        `(matches_df, ambiguous_decision_ids)` where `ambiguous_decision_ids` contains any
        decision IDs involved in an ambiguous match so downstream labeling marks them unknown.
    """
    tol = float(cfg.distance_tolerance_cups if tolerance_cups is None else tolerance_cups)
    expected_dist = cfg.expected_decision_to_sensor_cups
    min_dist = expected_dist - tol
    max_dist = expected_dist + tol
    outlets_per_lane = cfg.machine.outlets_per_lane

    # Build fast per-(run_id, lane, cup_index) numpy index of decisions sorted by (t_ms, id)
    dec_sorted = decisions.sort_values(["run_id", "lane", "cup_index", "t_ms", "id"], kind="mergesort")
    dec_groups: dict[tuple[int, int, int], dict[str, np.ndarray]] = {}
    for key, grp in dec_sorted.groupby(["run_id", "lane", "cup_index"], sort=False):
        k = (int(key[0]), int(key[1]), int(key[2]))
        dec_groups[k] = {
            "id": grp["id"].to_numpy(dtype=np.int64),
            "t_ms": grp["t_ms"].to_numpy(dtype=np.int64),
            "pos": grp["estimated_belt_position_cups"].to_numpy(dtype=np.float64),
            "outlet": grp["outlet"].to_numpy(dtype=np.int64),
            "solenoid": grp["solenoid"].to_numpy(dtype=np.float64),
        }

    hit_sorted = sensor_hits.sort_values(["t_ms", "id"], kind="mergesort")
    records: list[dict[str, Any]] = []
    ambiguous_decision_ids: set[int] = set()

    for row in hit_sorted.itertuples(index=False):
        hit_id = int(row.id)
        run_id = int(row.run_id)
        lane = int(row.lane)
        cup_idx = int(row.cup_index)
        hit_t = int(row.t_ms)
        hit_pos = float(row.estimated_belt_position_cups) if pd.notna(row.estimated_belt_position_cups) else np.nan

        if np.isnan(hit_pos):
            records.append(
                {
                    "sensor_hit_id": hit_id,
                    "decision_id": None,
                    "run_id": run_id,
                    "lane": lane,
                    "cup_index": cup_idx,
                    "sensor_t_ms": hit_t,
                    "decision_t_ms": None,
                    "outlet": None,
                    "solenoid": None,
                    "travel_time_s": None,
                    "travel_distance_cups": None,
                    "distance_residual_cups": None,
                    "candidate_count": 0,
                    "match_status": "unmatched_sensor_hit",
                    "match_reason": "missing_sensor_belt_position",
                }
            )
            continue

        grp = dec_groups.get((run_id, lane, cup_idx))
        if grp is None:
            records.append(
                {
                    "sensor_hit_id": hit_id,
                    "decision_id": None,
                    "run_id": run_id,
                    "lane": lane,
                    "cup_index": cup_idx,
                    "sensor_t_ms": hit_t,
                    "decision_t_ms": None,
                    "outlet": None,
                    "solenoid": None,
                    "travel_time_s": None,
                    "travel_distance_cups": None,
                    "distance_residual_cups": None,
                    "candidate_count": 0,
                    "match_status": "unmatched_sensor_hit",
                    "match_reason": "no_decision_for_lane_cup",
                }
            )
            continue

        # All decisions strictly preceding hit_t
        t_arr = grp["t_ms"]
        end_idx = int(np.searchsorted(t_arr, hit_t, side="left"))
        if end_idx == 0:
            records.append(
                {
                    "sensor_hit_id": hit_id,
                    "decision_id": None,
                    "run_id": run_id,
                    "lane": lane,
                    "cup_index": cup_idx,
                    "sensor_t_ms": hit_t,
                    "decision_t_ms": None,
                    "outlet": None,
                    "solenoid": None,
                    "travel_time_s": None,
                    "travel_distance_cups": None,
                    "distance_residual_cups": None,
                    "candidate_count": 0,
                    "match_status": "unmatched_sensor_hit",
                    "match_reason": "no_preceding_decision",
                }
            )
            continue

        # Evaluate travel distance for all preceding candidates on this (run_id, lane, cup_index)
        pos_slice = grp["pos"][:end_idx]
        valid_pos_mask = ~np.isnan(pos_slice)
        dist_slice = hit_pos - pos_slice
        plausible_idx = np.where(valid_pos_mask & (dist_slice >= min_dist) & (dist_slice <= max_dist))[0]
        n_cand = int(len(plausible_idx))

        if n_cand == 0:
            records.append(
                {
                    "sensor_hit_id": hit_id,
                    "decision_id": None,
                    "run_id": run_id,
                    "lane": lane,
                    "cup_index": cup_idx,
                    "sensor_t_ms": hit_t,
                    "decision_t_ms": None,
                    "outlet": None,
                    "solenoid": None,
                    "travel_time_s": None,
                    "travel_distance_cups": None,
                    "distance_residual_cups": None,
                    "candidate_count": 0,
                    "match_status": "unmatched_sensor_hit",
                    "match_reason": "no_candidate_within_distance_tolerance",
                }
            )
        elif n_cand > 1:
            for ci in plausible_idx:
                ambiguous_decision_ids.add(int(grp["id"][ci]))
            records.append(
                {
                    "sensor_hit_id": hit_id,
                    "decision_id": None,
                    "run_id": run_id,
                    "lane": lane,
                    "cup_index": cup_idx,
                    "sensor_t_ms": hit_t,
                    "decision_t_ms": None,
                    "outlet": None,
                    "solenoid": None,
                    "travel_time_s": None,
                    "travel_distance_cups": None,
                    "distance_residual_cups": None,
                    "candidate_count": n_cand,
                    "match_status": "ambiguous_sensor_hit",
                    "match_reason": "multiple_plausible_decisions",
                }
            )
        else:
            ci = int(plausible_idx[0])
            dec_id = int(grp["id"][ci])
            dec_t = int(t_arr[ci])
            travel_dist = float(dist_slice[ci])
            resid = travel_dist - expected_dist
            travel_time_s = (hit_t - dec_t) / 1000.0
            outlet = int(grp["outlet"][ci])
            sol_raw = grp["solenoid"][ci]
            solenoid = None if np.isnan(sol_raw) else int(sol_raw)

            if outlet == 0:
                status = "expected_sensor_hit"
                reason = "matched_decision_outlet_zero"
            else:
                expected_sol = (lane - 1) * outlets_per_lane + outlet
                if solenoid is not None and solenoid == expected_sol:
                    status = "observed_missed_ejection"
                    reason = "matched_ejection_request"
                else:
                    status = "ambiguous_sensor_hit"
                    reason = "invalid_solenoid_mapping"
                    ambiguous_decision_ids.add(dec_id)

            records.append(
                {
                    "sensor_hit_id": hit_id,
                    "decision_id": dec_id,
                    "run_id": run_id,
                    "lane": lane,
                    "cup_index": cup_idx,
                    "sensor_t_ms": hit_t,
                    "decision_t_ms": dec_t,
                    "outlet": outlet,
                    "solenoid": solenoid,
                    "travel_time_s": travel_time_s,
                    "travel_distance_cups": travel_dist,
                    "distance_residual_cups": resid,
                    "candidate_count": 1,
                    "match_status": status,
                    "match_reason": reason,
                }
            )

    matches_df = pd.DataFrame(records)

    # Enforce strict one-to-one matching: any decision_id claimed by >1 sensor hit becomes ambiguous
    if not matches_df.empty:
        matched_mask = matches_df["decision_id"].notna()
        dup_dec_ids = set(
            matches_df.loc[matched_mask & matches_df.duplicated(subset=["decision_id"], keep=False), "decision_id"]
            .astype(int)
            .tolist()
        )
        if dup_dec_ids:
            ambiguous_decision_ids.update(dup_dec_ids)
            conflict_mask = matches_df["decision_id"].isin(dup_dec_ids)
            matches_df.loc[conflict_mask, "match_status"] = "ambiguous_sensor_hit"
            matches_df.loc[conflict_mask, "match_reason"] = "multiple_sensor_hits_same_decision"
            matches_df.loc[conflict_mask, "decision_id"] = None
            matches_df.loc[conflict_mask, "decision_t_ms"] = None
            matches_df.loc[conflict_mask, "outlet"] = None
            matches_df.loc[conflict_mask, "solenoid"] = None

    # Enforce clean nullable integer dtypes
    for col in ["sensor_hit_id", "run_id", "lane", "cup_index", "sensor_t_ms", "candidate_count"]:
        matches_df[col] = matches_df[col].astype("int64")
    for col in ["decision_id", "decision_t_ms", "outlet", "solenoid"]:
        matches_df[col] = matches_df[col].astype("Int64")
    for col in ["travel_time_s", "travel_distance_cups", "distance_residual_cups"]:
        matches_df[col] = matches_df[col].astype("float64")
    for col in ["match_status", "match_reason"]:
        matches_df[col] = matches_df[col].astype("string")

    return matches_df, ambiguous_decision_ids


def evaluate_tolerance_sensitivity(
    decisions: pd.DataFrame,
    sensor_hits: pd.DataFrame,
    cfg: FaultLabelingConfig,
) -> pd.DataFrame:
    """Evaluate matching counts and residual bounds across candidate physical tolerances."""
    rows = []
    for tol in cfg.sensitivity_tolerances_cups:
        mdf, _ = match_sensor_hits_to_decisions(decisions, sensor_hits, cfg, tolerance_cups=tol)
        vc = mdf["match_status"].value_counts()
        matched = mdf[mdf["match_status"].isin(["expected_sensor_hit", "observed_missed_ejection"])]
        rows.append(
            {
                "Tolerance (±cups)": tol,
                "Window (cups)": f"[{cfg.expected_decision_to_sensor_cups - tol:.1f}, {cfg.expected_decision_to_sensor_cups + tol:.1f}]",
                "Expected Hits": int(vc.get("expected_sensor_hit", 0)),
                "Observed Misses": int(vc.get("observed_missed_ejection", 0)),
                "Total Matched": len(matched),
                "Unmatched": int(vc.get("unmatched_sensor_hit", 0)),
                "Ambiguous": int(vc.get("ambiguous_sensor_hit", 0)),
                "Matched %": f"{len(matched) / len(mdf) * 100:.2f}%" if len(mdf) else "0.00%",
                "Min Resid (cups)": round(float(matched["distance_residual_cups"].min()), 3) if len(matched) else np.nan,
                "Max Resid (cups)": round(float(matched["distance_residual_cups"].max()), 3) if len(matched) else np.nan,
            }
        )
    return pd.DataFrame(rows)
