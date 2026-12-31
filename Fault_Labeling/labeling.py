"""Ejection outcome labeling, delayed availability calculation, descriptive fault stats, and SQLite persistence."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import FaultLabelingConfig


# ---------------------------------------------------------------------------
# 1. Observation-Window Completion Time Calculation
# ---------------------------------------------------------------------------
def compute_observation_completion_times(
    decisions_ejected: pd.DataFrame,
    machine_state: pd.DataFrame,
    cfg: FaultLabelingConfig,
    tolerance_cups: float | None = None,
    cutoff_t_ms: int | None = None,
) -> np.ndarray:
    """Compute the earliest timestamp (`t_ms`) at which each ejection request completes
    its full physically plausible sensor-arrival observation window (`expected + tolerance` cups).

    Uses the piecewise-constant `machine_state` timeline per `run_id`, properly handling
    variable belt speeds and zero-speed belt stops. Returns `np.nan` when the observation
    window does not complete before the end of the available run / cutoff.
    """
    tol = float(cfg.distance_tolerance_cups if tolerance_cups is None else tolerance_cups)
    required_travel = cfg.expected_decision_to_sensor_cups + tol

    obs_t = np.full(len(decisions_ejected), np.nan, dtype=np.float64)
    if decisions_ejected.empty or machine_state.empty:
        return obs_t

    ms_sorted = machine_state.sort_values(["run_id", "t_ms"], kind="mergesort")
    ms_by_run: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for run_id, grp in ms_sorted.groupby("run_id", sort=True):
        t_arr = grp["t_ms"].to_numpy(dtype=np.int64)
        pos_arr = grp["estimated_belt_position_cups"].to_numpy(dtype=np.float64)
        spd_arr = grp["belt_speed_cps"].to_numpy(dtype=np.float64)

        # If a prefix cutoff extends beyond the last state transition in this run,
        # append the exact causal position reached at cutoff_t_ms using only the prior speed.
        if cutoff_t_ms is not None and cutoff_t_ms > t_arr[-1]:
            last_spd = spd_arr[-1]
            dt_s = (cutoff_t_ms - t_arr[-1]) / 1000.0
            end_pos = pos_arr[-1] + (last_spd * dt_s if (not np.isnan(last_spd) and last_spd > 0.0) else 0.0)
            t_arr = np.append(t_arr, int(cutoff_t_ms))
            pos_arr = np.append(pos_arr, end_pos)
            spd_arr = np.append(spd_arr, last_spd)

        ms_by_run[int(run_id)] = (t_arr, pos_arr, spd_arr)

    run_vals = decisions_ejected["run_id"].to_numpy(dtype=np.int64)
    dec_t_vals = decisions_ejected["t_ms"].to_numpy(dtype=np.int64)
    dec_pos_vals = decisions_ejected["estimated_belt_position_cups"].to_numpy(dtype=np.float64)

    for run_id, (t_arr, pos_arr, spd_arr) in ms_by_run.items():
        mask = (run_vals == run_id) & (~np.isnan(dec_pos_vals))
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue

        targets = dec_pos_vals[idxs] + required_travel
        max_pos = float(pos_arr[-1])
        reachable = targets <= max_pos
        reach_idxs = idxs[reachable]
        reach_targets = targets[reachable]

        if len(reach_idxs) == 0:
            continue

        # Binary search on monotonic non-decreasing pos_arr; side='left' skips flat stop plateaus
        seg_right = np.searchsorted(pos_arr, reach_targets, side="left")
        for out_i, tgt, r_i in zip(reach_idxs, reach_targets, seg_right):
            if r_i == 0:
                t_complete = int(t_arr[0])
            else:
                l_i = int(r_i) - 1
                p_left = float(pos_arr[l_i])
                spd_left = float(spd_arr[l_i])
                if np.isnan(spd_left) or spd_left <= 0.0:
                    continue
                dt_ms = math.ceil(((float(tgt) - p_left) / spd_left) * 1000.0)
                t_complete = int(t_arr[l_i]) + dt_ms
                if t_complete > int(t_arr[r_i]):
                    t_complete = int(t_arr[r_i])

            # Ensure completion never precedes decision timestamp and fits within cutoff
            if t_complete < int(dec_t_vals[out_i]):
                t_complete = int(dec_t_vals[out_i])
            if cutoff_t_ms is not None and t_complete > cutoff_t_ms:
                continue
            obs_t[out_i] = float(t_complete)

    return obs_t


# ---------------------------------------------------------------------------
# 2. Ejection Outcome Labeling (`outlet > 0` decisions only)
# ---------------------------------------------------------------------------
def build_ejection_labels(
    decisions: pd.DataFrame,
    matches_df: pd.DataFrame,
    ambiguous_decision_ids: set[int],
    machine_state: pd.DataFrame,
    cfg: FaultLabelingConfig,
    tolerance_cups: float | None = None,
    cutoff_t_ms: int | None = None,
) -> pd.DataFrame:
    """Generate one outcome record for every decision with `outlet > 0`."""
    ejected = (
        decisions[decisions["outlet"] > 0]
        .sort_values(["t_ms", "id"], kind="mergesort")
        .reset_index(drop=True)
    )

    # Map valid missed-ejection matches by decision_id
    missed_matches = matches_df[matches_df["match_status"] == "observed_missed_ejection"]
    miss_map: dict[int, tuple[int, int]] = {
        int(r.decision_id): (int(r.sensor_hit_id), int(r.sensor_t_ms))
        for r in missed_matches.itertuples(index=False)
    }

    neg_obs_t_arr = compute_observation_completion_times(
        ejected, machine_state, cfg, tolerance_cups=tolerance_cups, cutoff_t_ms=cutoff_t_ms
    )

    rows: list[dict[str, Any]] = []
    for i, r in enumerate(ejected.itertuples(index=False)):
        dec_id = int(r.id)
        dec_t = int(r.t_ms)
        run_id = int(r.run_id)
        lane = int(r.lane)
        cup_idx = int(r.cup_index)
        outlet = int(r.outlet)
        solenoid = None if pd.isna(r.solenoid) else int(r.solenoid)
        has_pos = pd.notna(r.estimated_belt_position_cups)

        if dec_id in ambiguous_decision_ids:
            label = None
            status = "unknown"
            reason = "ambiguous_sensor_hit_match"
            hit_id = None
            obs_t = None
            obs_complete = 0
        elif dec_id in miss_map:
            hit_id, obs_t = miss_map[dec_id]
            label = 1
            status = "observed_missed_ejection"
            reason = "matched_lane_end_sensor_hit"
            obs_complete = 1
        elif not has_pos:
            label = None
            status = "unknown"
            reason = "missing_belt_position"
            hit_id = None
            obs_t = None
            obs_complete = 0
        elif np.isnan(neg_obs_t_arr[i]):
            label = None
            status = "unknown"
            reason = "right_censored_incomplete_observation_window"
            hit_id = None
            obs_t = None
            obs_complete = 0
        else:
            label = 0
            status = "no_observed_miss"
            reason = "observation_window_completed_without_hit"
            hit_id = None
            obs_t = int(neg_obs_t_arr[i])
            obs_complete = 1

        delay_s = None if obs_t is None else (obs_t - dec_t) / 1000.0
        rows.append(
            {
                "decision_id": dec_id,
                "run_id": run_id,
                "decision_t_ms": dec_t,
                "lane": lane,
                "cup_index": cup_idx,
                "outlet": outlet,
                "solenoid": solenoid,
                "matched_sensor_hit_id": hit_id,
                "ejection_failure_label": label,
                "outcome_status": status,
                "outcome_reason": reason,
                "observable_t_ms": obs_t,
                "observation_delay_s": delay_s,
                "observation_complete": obs_complete,
            }
        )

    labels_df = pd.DataFrame(rows)
    for col in ["decision_id", "run_id", "decision_t_ms", "lane", "cup_index", "outlet", "observation_complete"]:
        labels_df[col] = labels_df[col].astype("int64")
    for col in ["solenoid", "matched_sensor_hit_id", "observable_t_ms"]:
        labels_df[col] = labels_df[col].astype("Int64")
    labels_df["ejection_failure_label"] = labels_df["ejection_failure_label"].astype("Int8")
    labels_df["observation_delay_s"] = labels_df["observation_delay_s"].astype("float64")
    for col in ["outcome_status", "outcome_reason"]:
        labels_df[col] = labels_df[col].astype("string")

    return labels_df


# ---------------------------------------------------------------------------
# 3. Descriptive Fault Statistics (No Health Scores / No ML Features)
# ---------------------------------------------------------------------------
def _max_consecutive_misses(labels_series: pd.Series) -> int:
    """Compute maximum consecutive observed missed ejections (`label == 1`).

    Unknown (`NULL`) outcomes interrupt/censor any consecutive streak (resetting
    the streak to 0), because uninterrupted failure continuity cannot be confirmed.
    """
    max_streak = 0
    curr = 0
    for val in labels_series.tolist():
        if pd.notna(val) and int(val) == 1:
            curr += 1
            if curr > max_streak:
                max_streak = curr
        else:
            curr = 0
    return max_streak


def compute_descriptive_fault_stats(
    matches_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    machine_state: pd.DataFrame,
    cfg: FaultLabelingConfig,
) -> dict[str, Any]:
    """Compute overall, per-lane, per-outlet, all-144-solenoid, and temporal descriptive stats."""
    hit_counts = matches_df["match_status"].value_counts().to_dict()
    total_hits = len(matches_df)
    expected_hits = int(hit_counts.get("expected_sensor_hit", 0))
    missed_hits = int(hit_counts.get("observed_missed_ejection", 0))
    unmatched_hits = int(hit_counts.get("unmatched_sensor_hit", 0))
    ambiguous_hits = int(hit_counts.get("ambiguous_sensor_hit", 0))

    total_req = len(labels_df)
    completed = labels_df[labels_df["observation_complete"] == 1]
    unknown = labels_df[labels_df["observation_complete"] == 0]
    n_completed = len(completed)
    n_pos = int((completed["ejection_failure_label"] == 1).sum())
    n_neg = int((completed["ejection_failure_label"] == 0).sum())
    n_unknown = len(unknown)
    overall_rate = n_pos / n_completed if n_completed > 0 else np.nan

    unknown_reasons_df = (
        unknown["outcome_reason"].value_counts().reset_index().rename(columns={"outcome_reason": "Unknown Reason", "count": "Count"})
        if n_unknown > 0
        else pd.DataFrame(columns=["Unknown Reason", "Count"])
    )

    # Delay distribution by label
    delay_rows = []
    for lbl, name in [(1, "Observed Missed Ejection (1)"), (0, "No Observed Miss (0)")]:
        s = completed.loc[completed["ejection_failure_label"] == lbl, "observation_delay_s"]
        delay_rows.append(
            {
                "Outcome": name,
                "Count": len(s),
                "Mean Delay (s)": round(float(s.mean()), 3) if len(s) else np.nan,
                "Std (s)": round(float(s.std()), 3) if len(s) else np.nan,
                "Min (s)": round(float(s.min()), 3) if len(s) else np.nan,
                "Median (s)": round(float(s.median()), 3) if len(s) else np.nan,
                "P99 (s)": round(float(s.quantile(0.99)), 3) if len(s) else np.nan,
                "Max (s)": round(float(s.max()), 3) if len(s) else np.nan,
            }
        )
    delay_df = pd.DataFrame(delay_rows)

    # Per-lane stats
    lane_rows = []
    for ln in cfg.machine.lanes:
        g = labels_df[labels_df["lane"] == ln].sort_values(["decision_t_ms", "decision_id"])
        g_comp = g[g["observation_complete"] == 1]
        pos = int((g_comp["ejection_failure_label"] == 1).sum())
        neg = int((g_comp["ejection_failure_label"] == 0).sum())
        unk = int((g["observation_complete"] == 0).sum())
        lane_rows.append(
            {
                "Lane": ln,
                "Requested": len(g),
                "Completed": len(g_comp),
                "Observed Misses (1)": pos,
                "No Observed Miss (0)": neg,
                "Unknown (NULL)": unk,
                "Observed Miss Rate %": round(pos / len(g_comp) * 100, 4) if len(g_comp) else np.nan,
                "Max Consec. Misses": _max_consecutive_misses(g["ejection_failure_label"]),
            }
        )
    lane_stats_df = pd.DataFrame(lane_rows)

    # Per-outlet stats (all 24 outlets)
    outlet_rows = []
    for out in cfg.machine.outlets:
        g = labels_df[labels_df["outlet"] == out].sort_values(["decision_t_ms", "decision_id"])
        g_comp = g[g["observation_complete"] == 1]
        pos = int((g_comp["ejection_failure_label"] == 1).sum())
        neg = int((g_comp["ejection_failure_label"] == 0).sum())
        unk = int((g["observation_complete"] == 0).sum())
        outlet_rows.append(
            {
                "Outlet": out,
                "Requested": len(g),
                "Completed": len(g_comp),
                "Observed Misses (1)": pos,
                "No Observed Miss (0)": neg,
                "Unknown (NULL)": unk,
                "Observed Miss Rate %": round(pos / len(g_comp) * 100, 4) if len(g_comp) else np.nan,
                "Max Consec. Misses": _max_consecutive_misses(g["ejection_failure_label"]),
            }
        )
    outlet_stats_df = pd.DataFrame(outlet_rows)

    # All 144 configured solenoids
    sol_rows = []
    sol_rate_grid = pd.DataFrame(np.nan, index=cfg.machine.lanes, columns=cfg.machine.outlets, dtype=float)
    grouped_sol = {int(k): g for k, g in labels_df.groupby("solenoid", sort=False)}
    for sol_id in range(1, cfg.machine.total_solenoids + 1):
        ln = (sol_id - 1) // cfg.machine.outlets_per_lane + 1
        out = (sol_id - 1) % cfg.machine.outlets_per_lane + 1
        g = grouped_sol.get(sol_id)
        if g is None or g.empty:
            sol_rows.append(
                {
                    "Solenoid": sol_id,
                    "Lane": ln,
                    "Outlet": out,
                    "Coverage": "Unobserved",
                    "Requested": 0,
                    "Completed": 0,
                    "Observed Misses (1)": 0,
                    "No Observed Miss (0)": 0,
                    "Unknown (NULL)": 0,
                    "Observed Miss Rate %": np.nan,
                    "Max Consec. Misses": 0,
                }
            )
        else:
            g = g.sort_values(["decision_t_ms", "decision_id"])
            g_comp = g[g["observation_complete"] == 1]
            pos = int((g_comp["ejection_failure_label"] == 1).sum())
            neg = int((g_comp["ejection_failure_label"] == 0).sum())
            unk = int((g["observation_complete"] == 0).sum())
            rate_pct = pos / len(g_comp) * 100.0 if len(g_comp) else np.nan
            sol_rate_grid.loc[ln, out] = rate_pct
            sol_rows.append(
                {
                    "Solenoid": sol_id,
                    "Lane": ln,
                    "Outlet": out,
                    "Coverage": "Active (0 Misses)" if pos == 0 else "Active (Misses Observed)",
                    "Requested": len(g),
                    "Completed": len(g_comp),
                    "Observed Misses (1)": pos,
                    "No Observed Miss (0)": neg,
                    "Unknown (NULL)": unk,
                    "Observed Miss Rate %": round(rate_pct, 4) if not np.isnan(rate_pct) else np.nan,
                    "Max Consec. Misses": _max_consecutive_misses(g["ejection_failure_label"]),
                }
            )
    sol_stats_df = pd.DataFrame(sol_rows)

    # Temporal failure patterns (5-minute bins of completed outcomes)
    run_start_ms = int(machine_state["t_ms"].min())
    comp_tmp = completed[["decision_t_ms", "lane", "solenoid", "ejection_failure_label"]].copy()
    comp_tmp["bin_5m"] = ((comp_tmp["decision_t_ms"] - run_start_ms) // (5 * 60 * 1000)) * 5
    comp_tmp["is_miss"] = (comp_tmp["ejection_failure_label"] == 1).astype(int)

    time_overall = (
        comp_tmp.groupby("bin_5m")
        .agg(completed=("is_miss", "size"), misses=("is_miss", "sum"))
        .reset_index()
    )
    time_overall["miss_rate_pct"] = time_overall["misses"] / time_overall["completed"] * 100.0

    # Top solenoids with misses over time (for pattern characterization)
    top_sols = (
        sol_stats_df[sol_stats_df["Observed Misses (1)"] > 0]
        .sort_values("Observed Misses (1)", ascending=False)
    )
    top_sol_ids = top_sols["Solenoid"].head(10).tolist()
    sol_time_rows = []
    for sid in top_sol_ids:
        sub = comp_tmp[comp_tmp["solenoid"] == sid]
        by_bin = sub.groupby("bin_5m").agg(completed=("is_miss", "size"), misses=("is_miss", "sum"))
        by_bin["rate_pct"] = by_bin["misses"] / by_bin["completed"] * 100.0
        first_miss_min = int(by_bin[by_bin["misses"] > 0].index.min()) if (by_bin["misses"] > 0).any() else -1
        last_miss_min = int(by_bin[by_bin["misses"] > 0].index.max()) if (by_bin["misses"] > 0).any() else -1
        sol_time_rows.append(
            {
                "Solenoid": sid,
                "Lane": int((sid - 1) // cfg.machine.outlets_per_lane + 1),
                "Outlet": int((sid - 1) % cfg.machine.outlets_per_lane + 1),
                "Observed Misses": int(sub["is_miss"].sum()),
                "Overall Miss Rate %": round(float(sub["is_miss"].mean() * 100.0), 2),
                "First Miss Bin (min)": first_miss_min,
                "Last Miss Bin (min)": last_miss_min,
                "Active Miss Bins (5m)": int((by_bin["misses"] > 0).sum()),
                "Peak 5m Rate %": round(float(by_bin["rate_pct"].max()), 2),
            }
        )
    top_sol_temporal_df = pd.DataFrame(sol_time_rows)

    # Full 5-min series for top 6 solenoids for plotting
    top6_ids = top_sols["Solenoid"].head(6).tolist()
    top6_time_rate = (
        comp_tmp[comp_tmp["solenoid"].isin(top6_ids)]
        .groupby(["bin_5m", "solenoid"])["is_miss"]
        .mean()
        .unstack(fill_value=0.0)
        * 100.0
    )

    return {
        "overall": {
            "total_sensor_hits": total_hits,
            "expected_sensor_hits": expected_hits,
            "observed_missed_ejections_hits": missed_hits,
            "unmatched_sensor_hits": unmatched_hits,
            "ambiguous_sensor_hits": ambiguous_hits,
            "total_ejection_requests": total_req,
            "completed_observations": n_completed,
            "observed_missed_ejections": n_pos,
            "no_observed_misses": n_neg,
            "unknown_outcomes": n_unknown,
            "overall_missed_ejection_rate": overall_rate,
            "active_solenoids_with_misses": int((sol_stats_df["Observed Misses (1)"] > 0).sum()),
            "active_solenoids_zero_misses": int((sol_stats_df["Coverage"] == "Active (0 Misses)").sum()),
            "unobserved_solenoids": int((sol_stats_df["Coverage"] == "Unobserved").sum()),
        },
        "unknown_reasons_df": unknown_reasons_df,
        "delay_df": delay_df,
        "lane_stats_df": lane_stats_df,
        "outlet_stats_df": outlet_stats_df,
        "sol_stats_df": sol_stats_df,
        "sol_rate_grid": sol_rate_grid,
        "time_overall": time_overall,
        "top_sols_df": top_sols,
        "top_sol_temporal_df": top_sol_temporal_df,
        "top6_time_rate": top6_time_rate,
    }


# ---------------------------------------------------------------------------
# 4. SQLite Persistence (Temporary DB -> Validate -> Atomic Publish)
# ---------------------------------------------------------------------------
SCHEMA_SQL = """
CREATE TABLE sensor_hit_matches (
    sensor_hit_id          INTEGER PRIMARY KEY,
    decision_id            INTEGER,
    run_id                 INTEGER NOT NULL,
    lane                   INTEGER NOT NULL,
    cup_index              INTEGER NOT NULL,
    sensor_t_ms            INTEGER NOT NULL,
    decision_t_ms          INTEGER,
    outlet                 INTEGER,
    solenoid               INTEGER,
    travel_time_s          REAL,
    travel_distance_cups   REAL,
    distance_residual_cups REAL,
    candidate_count        INTEGER NOT NULL,
    match_status           TEXT    NOT NULL,
    match_reason           TEXT    NOT NULL
);

CREATE TABLE ejection_labels (
    decision_id            INTEGER PRIMARY KEY,
    run_id                 INTEGER NOT NULL,
    decision_t_ms          INTEGER NOT NULL,
    lane                   INTEGER NOT NULL,
    cup_index              INTEGER NOT NULL,
    outlet                 INTEGER NOT NULL,
    solenoid               INTEGER NOT NULL,
    matched_sensor_hit_id  INTEGER,
    ejection_failure_label INTEGER CHECK (ejection_failure_label IN (0, 1) OR ejection_failure_label IS NULL),
    outcome_status         TEXT    NOT NULL,
    outcome_reason         TEXT    NOT NULL,
    observable_t_ms        INTEGER,
    observation_delay_s    REAL,
    observation_complete   INTEGER NOT NULL CHECK (observation_complete IN (0, 1))
);

CREATE TABLE labeling_metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

INDEXES_SQL = """
CREATE INDEX idx_matches_decision   ON sensor_hit_matches (decision_id);
CREATE INDEX idx_matches_status     ON sensor_hit_matches (match_status);
CREATE INDEX idx_matches_lane_time  ON sensor_hit_matches (lane, sensor_t_ms);
CREATE INDEX idx_matches_run_time   ON sensor_hit_matches (run_id, sensor_t_ms);

CREATE INDEX idx_labels_time        ON ejection_labels (decision_t_ms, decision_id);
CREATE INDEX idx_labels_observable  ON ejection_labels (observable_t_ms);
CREATE INDEX idx_labels_solenoid    ON ejection_labels (solenoid, decision_t_ms);
CREATE INDEX idx_labels_lane_time   ON ejection_labels (lane, decision_t_ms);
CREATE INDEX idx_labels_status      ON ejection_labels (outcome_status, observation_complete);
"""


def _to_sqlite_records(df: pd.DataFrame, columns: list[str]) -> list[tuple[Any, ...]]:
    sub = df[columns]
    cols_data = []
    for c in columns:
        s = sub[c]
        if pd.api.types.is_integer_dtype(s.dtype):
            cols_data.append([None if pd.isna(v) else int(v) for v in s.tolist()])
        elif pd.api.types.is_float_dtype(s.dtype):
            cols_data.append([None if pd.isna(v) else float(v) for v in s.tolist()])
        else:
            cols_data.append([None if pd.isna(v) else str(v) for v in s.tolist()])
    return list(zip(*cols_data))


def build_labeling_metadata(source_meta: dict[str, Any], cfg: FaultLabelingConfig) -> list[tuple[str, str]]:
    """Create auditable key-value metadata rows for `labeling_metadata`."""
    return [
        ("labeling_version", cfg.labeling_version),
        ("source_db_name", str(source_meta["source_name"])),
        ("source_db_path", str(source_meta["source_path"])),
        ("source_db_sha256", str(source_meta["sha256"])),
        ("source_db_size_bytes", str(source_meta["size_bytes"])),
        (
            "machine_geometry_assumptions",
            json.dumps(
                {
                    "n_lanes": cfg.machine.n_lanes,
                    "outlets_per_lane": cfg.machine.outlets_per_lane,
                    "total_solenoids": cfg.machine.total_solenoids,
                    "cup_index_range": [cfg.machine.cup_index_min, cfg.machine.cup_index_max],
                    "nominal_belt_speed_cps": cfg.machine.nominal_belt_speed_cps,
                    "cup_pitch_m": cfg.machine.cup_pitch_m,
                    "decision_offset_cups": cfg.machine.decision_offset_cups,
                    "outlet1_offset_cups": cfg.machine.outlet1_offset_cups,
                    "outlet_step_cups": cfg.machine.outlet_step_cups,
                    "lane_end_sensor_offset_cups": cfg.machine.lane_end_sensor_offset_cups,
                    "expected_decision_to_sensor_cups": cfg.expected_decision_to_sensor_cups,
                }
            ),
        ),
        ("selected_distance_tolerance_cups", str(cfg.distance_tolerance_cups)),
        ("plausible_distance_window_cups", f"[{cfg.min_plausible_distance_cups}, {cfg.max_plausible_distance_cups}]"),
        (
            "observation_window_policy",
            f"Negative label (0) finalized only after cumulative belt movement reaches expected + tolerance ({cfg.max_plausible_distance_cups} cups) within the same run with no matched miss or ambiguity; event timestamps approximate availability latency.",
        ),
        (
            "label_definitions",
            json.dumps(
                {
                    "1": "observed_missed_ejection (valid 1-to-1 matched lane-end sensor hit for outlet > 0; not directly confirmed actuator hardware failure)",
                    "0": "no_observed_miss (completed observation window without valid hit; not directly confirmed successful ejection)",
                    "NULL": "unknown (right-censored at run end, ambiguous match, or missing belt position)",
                }
            ),
        ),
    ]


def write_fault_labels_database(
    db_path: Path,
    matches_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    metadata_rows: list[tuple[str, str]],
) -> dict[str, Any]:
    """Write `sensor_hit_matches`, `ejection_labels`, and `labeling_metadata` to SQLite."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    match_cols = [
        "sensor_hit_id", "decision_id", "run_id", "lane", "cup_index",
        "sensor_t_ms", "decision_t_ms", "outlet", "solenoid",
        "travel_time_s", "travel_distance_cups", "distance_residual_cups",
        "candidate_count", "match_status", "match_reason",
    ]
    label_cols = [
        "decision_id", "run_id", "decision_t_ms", "lane", "cup_index",
        "outlet", "solenoid", "matched_sensor_hit_id", "ejection_failure_label",
        "outcome_status", "outcome_reason", "observable_t_ms",
        "observation_delay_s", "observation_complete",
    ]

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode = DELETE;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.executescript(SCHEMA_SQL)

        cur.executemany(
            f"INSERT INTO sensor_hit_matches ({', '.join(match_cols)}) VALUES ({', '.join(['?']*len(match_cols))})",
            _to_sqlite_records(matches_df, match_cols),
        )
        cur.executemany(
            f"INSERT INTO ejection_labels ({', '.join(label_cols)}) VALUES ({', '.join(['?']*len(label_cols))})",
            _to_sqlite_records(labels_df, label_cols),
        )
        cur.executemany(
            "INSERT INTO labeling_metadata (key, value) VALUES (?, ?)",
            metadata_rows,
        )
        cur.executescript(INDEXES_SQL)
        conn.commit()
    finally:
        conn.close()

    return {"path": str(db_path.resolve()), "size_bytes": db_path.stat().st_size}
