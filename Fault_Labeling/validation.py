"""Automated validation suite and causal prefix-replay leakage tests for Phase 3."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import FaultLabelingConfig
from labeling import build_ejection_labels
from matching import compute_file_sha256, match_sensor_hits_to_decisions


def _ms_to_utc(t_ms: int) -> str:
    dt = datetime.fromtimestamp(t_ms / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def run_prefix_replay_test(
    decisions: pd.DataFrame,
    sensor_hits: pd.DataFrame,
    machine_state: pd.DataFrame,
    events: pd.DataFrame,
    full_labels_df: pd.DataFrame,
    cfg: FaultLabelingConfig,
) -> pd.DataFrame:
    """Replay matching and labeling strictly using data available up to temporal cutoffs.

    Cutoffs span before, during, and after the recorded encoder fault, plus near recording end.
    Verifies:
    - Outcomes already observable by cutoff (`full.observable_t_ms <= cutoff`) match full-run results identically.
    - Outcomes not yet observable (`full.observable_t_ms > cutoff` or NULL) remain unresolved (`NULL`).
    - Zero premature negative labels and zero future-event leakage.
    """
    run_start = int(machine_state["t_ms"].min())
    run_end = int(machine_state["t_ms"].max())
    ef_evts = events[events["kind"] == "encoder_fault"].sort_values("t_ms")
    if len(ef_evts) >= 2:
        ef_start = int(ef_evts["t_ms"].iloc[0])
        ef_end = int(ef_evts["t_ms"].iloc[1])
    else:
        ef_start = run_start + int((run_end - run_start) * 0.75)
        ef_end = ef_start + 8_000

    cutoffs = [
        ("Before encoder fault (mid-run)", run_start + 90 * 60 * 1000),
        ("During encoder fault / belt stop", (ef_start + ef_end) // 2),
        ("Shortly after encoder fault recovery", ef_end + 20_000),
        ("Near recording end (censoring boundary)", run_end - 15_000),
    ]

    full_indexed = full_labels_df.set_index("decision_id")
    rows = []

    for label_name, cutoff_ms in cutoffs:
        dec_pre = decisions[decisions["t_ms"] <= cutoff_ms].copy()
        hit_pre = sensor_hits[sensor_hits["t_ms"] <= cutoff_ms].copy()
        ms_pre = machine_state[machine_state["t_ms"] <= cutoff_ms].copy()

        m_pre, amb_pre = match_sensor_hits_to_decisions(dec_pre, hit_pre, cfg)
        l_pre = build_ejection_labels(
            dec_pre, m_pre, amb_pre, ms_pre, cfg, cutoff_t_ms=cutoff_ms
        )

        # Align with full-recording labels for the same decisions
        sub_full = full_indexed.loc[l_pre["decision_id"]].reset_index()

        # 1. Outcomes already observable by cutoff in full run
        obs_by_cut = sub_full["observable_t_ms"].notna() & (sub_full["observable_t_ms"] <= cutoff_ms)
        # 2. Outcomes not yet observable by cutoff in full run
        not_obs_by_cut = ~obs_by_cut

        cols_cmp = ["ejection_failure_label", "outcome_status", "matched_sensor_hit_id", "observable_t_ms", "observation_complete"]
        finalized_agree = l_pre.loc[obs_by_cut, cols_cmp].reset_index(drop=True).equals(
            sub_full.loc[obs_by_cut, cols_cmp].reset_index(drop=True)
        )
        unresolved_ok = bool(
            l_pre.loc[not_obs_by_cut, "ejection_failure_label"].isna().all()
            and (l_pre.loc[not_obs_by_cut, "observation_complete"] == 0).all()
            and l_pre.loc[not_obs_by_cut, "observable_t_ms"].isna().all()
        )
        no_future_obs_t = bool(
            (l_pre["observable_t_ms"].dropna() <= cutoff_ms).all()
        )

        passed = bool(finalized_agree and unresolved_ok and no_future_obs_t)
        rows.append(
            {
                "Cutoff Scenario": label_name,
                "Cutoff (UTC)": _ms_to_utc(cutoff_ms),
                "Ejection Requests <= Cutoff": len(l_pre),
                "Finalized & Identical": int(obs_by_cut.sum()),
                "Unresolved (Censored)": int(not_obs_by_cut.sum()),
                "Status": "PASS" if passed else "FAIL",
            }
        )

    res_df = pd.DataFrame(rows)
    if (res_df["Status"] != "PASS").any():
        raise AssertionError(f"Prefix-replay test FAILED:\n{res_df.to_string(index=False)}")
    return res_df


def validate_fault_labels_database(
    source_db_path: Path,
    source_sha_before: str,
    temp_db_path: Path,
    decisions: pd.DataFrame,
    sensor_hits: pd.DataFrame,
    machine_state: pd.DataFrame,
    events: pd.DataFrame,
    cfg: FaultLabelingConfig,
    prefix_replay_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate the temporary fault-label database read back from disk before publishing."""
    uri = f"file:{temp_db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        m_df = pd.read_sql_query("SELECT * FROM sensor_hit_matches ORDER BY sensor_hit_id", conn)
        l_df = pd.read_sql_query("SELECT * FROM ejection_labels ORDER BY decision_id", conn)
        meta_df = pd.read_sql_query("SELECT * FROM labeling_metadata", conn)
    finally:
        conn.close()

    checks: list[dict[str, str]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"Validation Check": name, "Status": "PASS" if passed else "FAIL", "Details": detail})

    # 1. Source DB unchanged
    sha_after = compute_file_sha256(source_db_path)
    add_check("Input preprocessed_4h.db unchanged", sha_after == source_sha_before, f"SHA-256={sha_after[:16]}...")

    # 2. Output SQLite integrity
    add_check("Output SQLite integrity_check", integrity == ["ok"], f"PRAGMA integrity_check={integrity}")

    # 3. Unique identifiers & exact 1-to-1 coverage of sensor hits and ejection requests
    ejected_dec = decisions[decisions["outlet"] > 0]
    add_check(
        "Every sensor_hit classified once (unique PK)",
        m_df["sensor_hit_id"].is_unique and len(m_df) == len(sensor_hits) and set(m_df["sensor_hit_id"]) == set(sensor_hits["id"]),
        f"{len(m_df):,} sensor_hit_matches == {len(sensor_hits):,} sensor_hits",
    )
    add_check(
        "Every ejection request labeled once (unique PK, outlet > 0 only)",
        l_df["decision_id"].is_unique and len(l_df) == len(ejected_dec) and set(l_df["decision_id"]) == set(ejected_dec["id"]) and (l_df["outlet"] > 0).all(),
        f"{len(l_df):,} ejection_labels == {len(ejected_dec):,} decisions with outlet > 0",
    )

    # 4. Valid foreign IDs & no cross-run / cross-lane / cup-index mismatches
    matched = m_df[m_df["decision_id"].notna()].copy()
    dec_lookup = decisions.set_index("id")
    hit_lookup = sensor_hits.set_index("id")

    fk_ok = set(matched["decision_id"].astype(int)).issubset(set(decisions["id"]))
    m_dec = dec_lookup.loc[matched["decision_id"].astype(int)]
    m_hit = hit_lookup.loc[matched["sensor_hit_id"].astype(int)]

    same_run = bool((m_dec["run_id"].values == m_hit["run_id"].values).all())
    same_lane = bool((m_dec["lane"].values == m_hit["lane"].values).all())
    same_cup = bool((m_dec["cup_index"].values == m_hit["cup_index"].values).all())
    dec_before_hit = bool((m_dec["t_ms"].values < m_hit["t_ms"].values).all())
    add_check(
        "Valid FKs & no cross-run/cross-lane/cup mismatches",
        fk_ok and same_run and same_lane and same_cup and dec_before_hit,
        f"Verified across {len(matched):,} matched pairs (decision_t_ms < sensor_t_ms)",
    )

    # 5. Physically plausible travel distances & no duplicate matched decisions/hits
    dist_ok = bool(
        (matched["travel_distance_cups"] >= cfg.min_plausible_distance_cups).all()
        and (matched["travel_distance_cups"] <= cfg.max_plausible_distance_cups).all()
    )
    no_dup_dec = bool(matched["decision_id"].is_unique)
    no_dup_hit = bool(matched["sensor_hit_id"].is_unique)
    add_check(
        "Physically plausible distances & strict 1-to-1 matching",
        dist_ok and no_dup_dec and no_dup_hit,
        f"Travel distance range [{matched['travel_distance_cups'].min():.2f}, {matched['travel_distance_cups'].max():.2f}] cups within [{cfg.min_plausible_distance_cups:.1f}, {cfg.max_plausible_distance_cups:.1f}]",
    )

    # 6. Solenoid mapping & expected sensor hits excluded from ejection failures
    exp_sol = (l_df["lane"] - 1) * cfg.machine.outlets_per_lane + l_df["outlet"]
    sol_ok = bool((l_df["solenoid"] == exp_sol).all())
    expected_hit_ids = set(m_df.loc[m_df["match_status"] == "expected_sensor_hit", "sensor_hit_id"])
    labeled_hit_ids = set(l_df["matched_sensor_hit_id"].dropna().astype(int))
    expected_excluded = len(expected_hit_ids.intersection(labeled_hit_ids)) == 0
    add_check(
        "Solenoid mapping valid & expected hits excluded from failures",
        sol_ok and expected_excluded,
        f"{len(expected_hit_ids):,} expected hits (outlet=0) completely excluded from ejection_labels",
    )

    # 7. Label consistency: positives have valid hit, negatives have completed windows, unknowns have NULL obs_t
    pos = l_df[l_df["ejection_failure_label"] == 1]
    neg = l_df[l_df["ejection_failure_label"] == 0]
    unk = l_df[l_df["ejection_failure_label"].isna()]

    missed_hit_ids = set(m_df.loc[m_df["match_status"] == "observed_missed_ejection", "sensor_hit_id"])
    pos_ok = bool(
        len(pos) == len(missed_hit_ids)
        and set(pos["matched_sensor_hit_id"].dropna().astype(int)) == missed_hit_ids
        and (pos["observation_complete"] == 1).all()
        and pos["observable_t_ms"].notna().all()
    )
    neg_ok = bool(
        neg["matched_sensor_hit_id"].isna().all()
        and (neg["observation_complete"] == 1).all()
        and neg["observable_t_ms"].notna().all()
    )
    unk_ok = bool(
        unk["matched_sensor_hit_id"].isna().all()
        and (unk["observation_complete"] == 0).all()
        and unk["observable_t_ms"].isna().all()
    )
    add_check(
        "Label category & NULL accounting consistency",
        pos_ok and neg_ok and unk_ok and (len(pos) + len(neg) + len(unk) == len(l_df)),
        f"pos={len(pos):,}, neg={len(neg):,}, unknown={len(unk):,} (sum={len(l_df):,})",
    )

    # 8. Outcome availability timestamps valid (observable_t_ms >= decision_t_ms and <= run_end)
    run_end = int(machine_state["t_ms"].max())
    comp = l_df[l_df["observation_complete"] == 1]
    obs_t_ok = bool(
        (comp["observable_t_ms"] >= comp["decision_t_ms"]).all()
        and (comp["observable_t_ms"] <= run_end).all()
        and (comp["observation_delay_s"] >= 0).all()
    )
    add_check(
        "Valid outcome availability timestamps (`decision_t_ms <= observable_t_ms <= run_end`)",
        obs_t_ok,
        f"Delay range: [{comp['observation_delay_s'].min():.3f}s, {comp['observation_delay_s'].max():.3f}s]",
    )

    # 9. Belt-stop & wrap-around handling checks
    ef_evts = events[events["kind"] == "encoder_fault"].sort_values("t_ms")
    if len(ef_evts) >= 2:
        ef_s, ef_e = int(ef_evts["t_ms"].iloc[0]), int(ef_evts["t_ms"].iloc[1])
        stop_cross_hits = matched[(matched["decision_t_ms"] < ef_s) & (matched["sensor_t_ms"] > ef_e)]
        stop_ok = len(stop_cross_hits) > 0 and (stop_cross_hits["distance_residual_cups"].abs() <= cfg.distance_tolerance_cups).all()
        stop_detail = f"{len(stop_cross_hits)} hits spanning the 8s belt stop matched with max |resid|={stop_cross_hits['distance_residual_cups'].abs().max():.3f} cups"
    else:
        stop_ok, stop_detail = True, "No belt stop present"
    add_check("Variable belt speed & belt-stop matching", stop_ok, stop_detail)

    # Wrap-around check: hits with cup_index near 1..110 or 1940..2047 matched cleanly
    wrap_hits = matched[(matched["cup_index"] <= 50) | (matched["cup_index"] >= 2000)]
    add_check(
        "Cup-index wrap-around matching",
        len(wrap_hits) > 0 and (wrap_hits["distance_residual_cups"].abs() <= cfg.distance_tolerance_cups).all(),
        f"{len(wrap_hits):,} boundary cup-index hits (<=50 or >=2000) matched cleanly",
    )

    # Recording-end censoring check: decisions near end of run whose belt travel < 106+tol must be unknown
    max_belt_pos = float(machine_state["estimated_belt_position_cups"].max())
    ejected_pos = decisions.set_index("id").loc[l_df["decision_id"], "estimated_belt_position_cups"].values
    should_be_censored = (ejected_pos + cfg.max_plausible_distance_cups > max_belt_pos) & (l_df["ejection_failure_label"].fillna(-1) != 1)
    censor_ok = bool(l_df.loc[should_be_censored, "ejection_failure_label"].isna().all())
    add_check(
        "Recording-end right-censoring (no premature negative labels)",
        censor_ok,
        f"{int(should_be_censored.sum()):,} end-of-run decisions without full observation window preserved as NULL",
    )

    # 10. Metadata table populated
    add_check("Metadata table populated", len(meta_df) >= 8, f"{len(meta_df)} metadata entries written")

    # 11. Prefix-replay leakage test
    add_check(
        "Causal prefix-replay test (4 temporal cutoffs)",
        bool((prefix_replay_df["Status"] == "PASS").all()),
        f"All {len(prefix_replay_df)} cutoffs PASSED with zero future-label leakage",
    )

    val_df = pd.DataFrame(checks)
    if (val_df["Status"] != "PASS").any():
        failed = val_df[val_df["Status"] != "PASS"]
        raise AssertionError(f"Phase 3 validation FAILED:\n{failed.to_string(index=False)}")
    return val_df
