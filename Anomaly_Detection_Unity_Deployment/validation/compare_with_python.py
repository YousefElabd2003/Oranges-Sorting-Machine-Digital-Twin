"""
Automated Python-to-C# Parity Validator for Standalone Unity Deployment.

Compares C# replay outputs in `validation/replay_out/` stage-by-stage against
the validated Python Rev. 3 databases (opened strictly read-only):
  1. `outputs_4h/preprocessed_4h.db` (`machine_state`)
  2. `outputs_4h/fault_labels_4h.db` (`sensor_hit_matches`, `ejection_outcomes`)
  3. `outputs_4h/solenoid_anomalies_4h.db` (`solenoid_updates`, `solenoid_rankings`)

Requires 100% exact final `current_anomaly_status` and `historical_max_severity`
agreement across all 144 configured solenoids.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEPLOY_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = DEPLOY_DIR.parent
OUT_4H = PROJECT_ROOT / "outputs_4h"
REPLAY_OUT = DEPLOY_DIR / "validation" / "replay_out"

PREPROC_DB = OUT_4H / "preprocessed_4h.db"
FAULTS_DB = OUT_4H / "fault_labels_4h.db"
ANOM_DB = OUT_4H / "solenoid_anomalies_4h.db"


def read_sqlite_ro(db_path: Path, query: str) -> pd.DataFrame:
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def main() -> int:
    print("=" * 72)
    print("  Python Rev. 3 vs. C# Streaming Replay — Stage-by-Stage Parity Audit")
    print("=" * 72)

    results: dict[str, object] = {}
    all_passed = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal all_passed
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}: {detail}")
        results[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            all_passed = False

    # ------------------------------------------------------------------
    # Stage 1: Machine State & Belt Position
    # ------------------------------------------------------------------
    py_ms = read_sqlite_ro(
        PREPROC_DB,
        "SELECT run_id, t_ms, belt_speed_cps, encoder_fault_active, belt_stopped, "
        "machine_state, estimated_belt_position_cups FROM machine_state ORDER BY run_id, t_ms",
    )
    cs_ms = pd.read_csv(REPLAY_OUT / "machine_state.csv")
    ms_rows_match = len(py_ms) == len(cs_ms)
    if ms_rows_match:
        max_pos_diff = float(
            np.max(np.abs(py_ms["estimated_belt_position_cups"].to_numpy() - cs_ms["estimated_belt_position_cups"].to_numpy()))
        )
        state_match = bool((py_ms["machine_state"].astype(str) == cs_ms["machine_state"].astype(str)).all())
    else:
        max_pos_diff = float("inf")
        state_match = False
    check(
        "stage1_machine_state",
        ms_rows_match and state_match and max_pos_diff < 1e-6,
        f"rows py={len(py_ms)} cs={len(cs_ms)}, state_exact={state_match}, max_pos_diff={max_pos_diff:.3e} cups",
    )

    # ------------------------------------------------------------------
    # Stage 2: Physics-Based Sensor-Hit Matching
    # ------------------------------------------------------------------
    py_m = read_sqlite_ro(
        FAULTS_DB,
        "SELECT sensor_hit_id, decision_id, match_status, travel_distance_cups "
        "FROM sensor_hit_matches ORDER BY sensor_hit_id",
    )
    cs_m = pd.read_csv(REPLAY_OUT / "sensor_hit_matches.csv").sort_values("sensor_hit_id").reset_index(drop=True)
    m_rows_match = len(py_m) == len(cs_m)
    if m_rows_match:
        m_status_eq = bool((py_m["match_status"].astype(str) == cs_m["match_status"].astype(str)).all())
        py_did = py_m["decision_id"].fillna(-1).astype(np.int64)
        cs_did = cs_m["decision_id"].fillna(-1).astype(np.int64)
        m_did_eq = bool((py_did == cs_did).all())
        mismatches = int((py_m["match_status"].astype(str) != cs_m["match_status"].astype(str)).sum())
    else:
        m_status_eq = False
        m_did_eq = False
        mismatches = -1
    check(
        "stage2_sensor_hit_matching",
        m_rows_match and m_status_eq and m_did_eq,
        f"rows py={len(py_m)} cs={len(cs_m)}, status_exact={m_status_eq}, decision_id_exact={m_did_eq}, mismatches={mismatches}",
    )

    # ------------------------------------------------------------------
    # Stage 3: Ejection Outcomes & Delayed Labels
    # ------------------------------------------------------------------
    py_o = read_sqlite_ro(
        FAULTS_DB,
        "SELECT decision_id, ejection_failure_label, outcome_status, observable_t_ms, observation_complete "
        "FROM ejection_labels ORDER BY decision_id",
    )
    cs_o = pd.read_csv(REPLAY_OUT / "ejection_outcomes.csv").sort_values("decision_id").reset_index(drop=True)
    o_rows_match = len(py_o) == len(cs_o)
    if o_rows_match:
        py_lbl = py_o["ejection_failure_label"].fillna(-1).astype(np.int64)
        cs_lbl = cs_o["ejection_failure_label"].fillna(-1).astype(np.int64)
        o_lbl_eq = bool((py_lbl == cs_lbl).all())
        o_stat_eq = bool((py_o["outcome_status"].astype(str) == cs_o["outcome_status"].astype(str)).all())
        obs_t_diff = np.abs(
            py_o["observable_t_ms"].fillna(0).to_numpy(dtype=np.int64)
            - cs_o["observable_t_ms"].fillna(0).to_numpy(dtype=np.int64)
        )
        max_obs_t_diff_ms = int(obs_t_diff.max())
        lbl_diffs = int((py_lbl != cs_lbl).sum())
    else:
        o_lbl_eq = False
        o_stat_eq = False
        max_obs_t_diff_ms = -1
        lbl_diffs = -1
    check(
        "stage3_ejection_outcomes",
        o_rows_match and o_lbl_eq and o_stat_eq and max_obs_t_diff_ms <= 1,
        f"rows py={len(py_o)} cs={len(cs_o)}, label_exact={o_lbl_eq} (diffs={lbl_diffs}), status_exact={o_stat_eq}, max_obs_t_diff={max_obs_t_diff_ms} ms",
    )

    # ------------------------------------------------------------------
    # Stage 4: Rolling Features, CUSUM, IF Scores (10s valid updates)
    # ------------------------------------------------------------------
    py_u = read_sqlite_ro(
        ANOM_DB,
        "SELECT run_id, update_t_ms, solenoid_id, is_valid_5m, completed_obs_5m, observed_miss_5m, "
        "miss_rate_1m, miss_rate_5m, miss_rate_15m, max_consec_misses_5m, trend_1m_vs_15m, peer_mad_zscore_5m, "
        "request_freq_per_min_5m, operational_anomaly_flag, inc_completed_obs, inc_observed_miss, "
        "cusum_fleet_s, cusum_self_s, if_score, current_anomaly_status "
        "FROM solenoid_update_scores WHERE is_valid_5m = 1 ORDER BY run_id, update_t_ms, solenoid_id",
    )
    cs_u_all = pd.read_csv(REPLAY_OUT / "solenoid_updates.csv")
    cs_u = cs_u_all[cs_u_all["is_valid_5m"] == 1].sort_values(["run_id", "update_t_ms", "solenoid_id"]).reset_index(drop=True)

    merged_u = py_u.merge(
        cs_u,
        on=["run_id", "update_t_ms", "solenoid_id"],
        suffixes=("_py", "_cs"),
        how="outer",
    )
    u_key_exact = len(merged_u) == len(py_u) == len(cs_u)

    def max_diff(col: str) -> float:
        a = merged_u[f"{col}_py"].to_numpy(dtype=np.float64)
        b = merged_u[f"{col}_cs"].to_numpy(dtype=np.float64)
        both_nan = np.isnan(a) & np.isnan(b)
        one_nan = np.isnan(a) ^ np.isnan(b)
        if one_nan.any():
            return float("inf")
        valid = ~both_nan
        return float(np.max(np.abs(a[valid] - b[valid]))) if valid.any() else 0.0

    diff_mr5 = max_diff("miss_rate_5m")
    diff_peer = max_diff("peer_mad_zscore_5m")
    diff_cusum_f = max_diff("cusum_fleet_s")
    diff_cusum_s = max_diff("cusum_self_s")
    diff_if = max_diff("if_score")
    u_status_mismatches = int(
        (merged_u["current_anomaly_status_py"].astype(str) != merged_u["current_anomaly_status_cs"].astype(str)).sum()
    )
    check(
        "stage4_features_and_detectors",
        u_key_exact and diff_mr5 < 1e-6 and diff_cusum_f < 1e-5 and diff_cusum_s < 1e-5 and diff_if < 1e-5 and u_status_mismatches == 0,
        f"valid_rows py={len(py_u)} cs={len(cs_u)}, key_exact={u_key_exact}, "
        f"max_diff(mr5={diff_mr5:.2e}, peer={diff_peer:.2e}, cusum_f={diff_cusum_f:.2e}, cusum_s={diff_cusum_s:.2e}, if={diff_if:.2e}), "
        f"update_status_mismatches={u_status_mismatches}",
    )

    # ------------------------------------------------------------------
    # Stage 5: Final 144-Solenoid Rankings & Detection Timestamps
    # ------------------------------------------------------------------
    py_r = read_sqlite_ro(
        ANOM_DB,
        "SELECT rank, solenoid_id, current_anomaly_status, historical_max_severity, "
        "completed_obs_count, observed_miss_count, missed_ejection_rate, anomaly_score, "
        "operational_anomaly_flag, first_flagged_t_ms, last_flagged_t_ms "
        "FROM solenoid_rankings ORDER BY solenoid_id",
    )
    cs_r = pd.read_csv(REPLAY_OUT / "solenoid_rankings.csv").sort_values("solenoid_id").reset_index(drop=True)

    r_count_ok = len(py_r) == 144 and len(cs_r) == 144
    cur_stat_eq = bool((py_r["current_anomaly_status"].astype(str) == cs_r["current_anomaly_status"].astype(str)).all())
    hist_stat_eq = bool((py_r["historical_max_severity"].astype(str) == cs_r["historical_max_severity"].astype(str)).all())
    op_flag_eq = bool((py_r["operational_anomaly_flag"].astype(int) == cs_r["operational_anomaly_flag"].astype(int)).all())
    first_flag_eq = bool(
        (py_r["first_flagged_t_ms"].fillna(-1).astype(np.int64) == cs_r["first_flagged_t_ms"].fillna(-1).astype(np.int64)).all()
    )

    if not cur_stat_eq or not hist_stat_eq or not first_flag_eq:
        diff_df = py_r.merge(cs_r, on="solenoid_id", suffixes=("_py", "_cs"))
        bad = diff_df[
            (diff_df["current_anomaly_status_py"] != diff_df["current_anomaly_status_cs"])
            | (diff_df["historical_max_severity_py"] != diff_df["historical_max_severity_cs"])
            | (diff_df["first_flagged_t_ms_py"].fillna(-1) != diff_df["first_flagged_t_ms_cs"].fillna(-1))
        ]
        print("\n  Ranking mismatches:")
        print(
            bad[
                [
                    "solenoid_id",
                    "current_anomaly_status_py",
                    "current_anomaly_status_cs",
                    "historical_max_severity_py",
                    "historical_max_severity_cs",
                    "first_flagged_t_ms_py",
                    "first_flagged_t_ms_cs",
                ]
            ].to_string(index=False)
        )

    check(
        "stage5_final_144_rankings",
        r_count_ok and cur_stat_eq and hist_stat_eq and op_flag_eq and first_flag_eq,
        f"count={len(cs_r)}/144, current_status_exact={cur_stat_eq}, hist_max_exact={hist_stat_eq}, "
        f"op_flag_exact={op_flag_eq}, first_flagged_t_ms_exact={first_flag_eq}",
    )

    summary_path = DEPLOY_DIR / "validation" / "parity_summary.json"
    summary_path.write_text(json.dumps({"all_passed": all_passed, "checks": results}, indent=2), encoding="utf-8")
    print("=" * 72)
    print(f"  OVERALL PARITY RESULT: {'ALL CHECKS PASSED' if all_passed else 'FAILED'}")
    print(f"  Summary written to: {summary_path}")
    print("=" * 72)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
