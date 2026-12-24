"""Automated validation suite and in-memory future-event perturbation test for Phase 2."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from config import MachineConfig
from machine_state import align_machine_state_backward, build_machine_state_timeline
from utils import ms_to_utc_iso


def run_future_event_perturbation_test(
    dec_base: pd.DataFrame,
    hit_base: pd.DataFrame,
    evt_base: pd.DataFrame,
    runs_df: pd.DataFrame,
) -> dict[str, Any]:
    """Perturb future belt_speed and encoder_fault events in memory and prove zero effect on earlier rows."""
    evt_sorted = evt_base.sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)
    ef_rows = evt_sorted[evt_sorted["kind"] == "encoder_fault"]
    perturb_t_ms = int(ef_rows["t_ms"].iloc[0]) if not ef_rows.empty else int(evt_sorted["t_ms"].quantile(0.75))

    evt_pert = evt_base.copy()
    mask_future_bs = (evt_pert["t_ms"] >= perturb_t_ms) & (evt_pert["kind"] == "belt_speed")
    evt_pert.loc[mask_future_bs, "value"] = 0.0
    mask_future_ef = (evt_pert["t_ms"] >= perturb_t_ms) & (evt_pert["kind"] == "encoder_fault")
    evt_pert.loc[mask_future_ef, "value"] = 1.0

    ms_pert, _ = build_machine_state_timeline(evt_pert, runs_df)

    aligned_cols = [
        "belt_speed_cps", "belt_speed_event_t_ms", "encoder_fault_active",
        "encoder_fault_event_t_ms", "belt_stopped", "machine_state",
        "state_event_t_ms", "estimated_belt_position_cups",
    ]
    dec_pert = align_machine_state_backward(dec_base.drop(columns=aligned_cols), ms_pert)
    hit_pert = align_machine_state_backward(hit_base.drop(columns=aligned_cols), ms_pert)

    dec_before_base = dec_base[dec_base["t_ms"] < perturb_t_ms][aligned_cols].reset_index(drop=True)
    dec_before_pert = dec_pert[dec_pert["t_ms"] < perturb_t_ms][aligned_cols].reset_index(drop=True)
    hit_before_base = hit_base[hit_base["t_ms"] < perturb_t_ms][aligned_cols].reset_index(drop=True)
    hit_before_pert = hit_pert[hit_pert["t_ms"] < perturb_t_ms][aligned_cols].reset_index(drop=True)

    dec_identical = dec_before_base.equals(dec_before_pert)
    hit_identical = hit_before_base.equals(hit_before_pert)

    return {
        "perturb_t_ms": perturb_t_ms,
        "perturb_utc": ms_to_utc_iso(perturb_t_ms),
        "decision_rows_tested": len(dec_before_base),
        "sensor_hit_rows_tested": len(hit_before_base),
        "decision_earlier_identical": bool(dec_identical),
        "sensor_hit_earlier_identical": bool(hit_identical),
        "passed": bool(dec_identical and hit_identical),
    }


def validate_preprocessed_database(
    raw_tables: dict[str, pd.DataFrame],
    out_db_path: Path,
    cfg: MachineConfig,
    runs_df: pd.DataFrame,
    perturbation_res: dict[str, Any],
) -> pd.DataFrame:
    """Read back `preprocessed_4h.db` from disk and verify every Phase 2 requirement."""
    uri = f"file:{out_db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        p_dec = pd.read_sql_query("SELECT * FROM decision ORDER BY t_ms, id", conn)
        p_hit = pd.read_sql_query("SELECT * FROM sensor_hit ORDER BY t_ms, id", conn)
        p_evt = pd.read_sql_query("SELECT * FROM event ORDER BY t_ms, id", conn)
        p_ms = pd.read_sql_query("SELECT * FROM machine_state ORDER BY run_id, t_ms", conn)
    finally:
        conn.close()

    r_dec = raw_tables["decision"].sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)
    r_hit = raw_tables["sensor_hit"].sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)
    r_evt = raw_tables["event"].sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)

    checks = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"Validation Check": name, "Status": "PASS" if passed else "FAIL", "Details": detail})

    add_check("SQLite integrity_check", integrity == ["ok"], f"PRAGMA integrity_check = {integrity}")
    add_check(
        "Row counts preserved",
        (len(p_dec) == len(r_dec)) and (len(p_hit) == len(r_hit)) and (len(p_evt) == len(r_evt)),
        f"decision={len(p_dec):,}, sensor_hit={len(p_hit):,}, event={len(p_evt):,}, machine_state={len(p_ms):,}",
    )
    add_check(
        "Primary keys preserved",
        p_dec["id"].equals(r_dec["id"]) and p_hit["id"].equals(r_hit["id"]) and p_evt["id"].equals(r_evt["id"]),
        "Exact PK equality across decision, sensor_hit, event",
    )
    add_check(
        "Original columns & timestamps preserved",
        all(c in p_dec.columns for c in r_dec.columns)
        and p_dec["t_ms"].equals(r_dec["t_ms"])
        and p_hit["t_ms"].equals(r_hit["t_ms"])
        and p_evt["t_ms"].equals(r_evt["t_ms"]),
        "All original columns retained; t_ms bit-for-bit identical",
    )

    max_float_diff = max(
        float((p_dec[c].fillna(-999.0) - r_dec[c].fillna(-999.0)).abs().max())
        for c in ["diameter_mm", "hue", "blemish"]
    )
    add_check("Measurement precision preserved", max_float_diff == 0.0, f"Max abs diff across float columns = {max_float_diff}")

    nulls_match = all(int(p_dec[c].isna().sum()) == int(r_dec[c].isna().sum()) for c in r_dec.columns)
    add_check(
        "Structural missing values preserved",
        nulls_match,
        f"solenoid NULL={int(p_dec['solenoid'].isna().sum()):,}, grade NULL={int(p_dec['grade'].isna().sum()):,}, diameter_mm NULL={int(p_dec['diameter_mm'].isna().sum()):,}",
    )

    chrono_ok = (
        bool(p_dec["t_ms"].is_monotonic_increasing)
        and bool(p_hit["t_ms"].is_monotonic_increasing)
        and bool(p_evt["t_ms"].is_monotonic_increasing)
        and bool(p_ms["t_ms"].is_monotonic_increasing)
    )
    add_check("Chronological ordering (ORDER BY t_ms, id)", chrono_ok, "Monotonic non-decreasing t_ms in all 4 tables")

    ejected = p_dec[p_dec["outlet"] > 0]
    sol_ok = int((ejected["solenoid"] != (ejected["lane"] - 1) * cfg.outlets_per_lane + ejected["outlet"]).sum()) == 0
    sol_null_ok = int(p_dec.loc[p_dec["outlet"] == 0, "solenoid"].notna().sum()) == 0
    add_check("Machine configuration & solenoid mapping", sol_ok and sol_null_ok, "0 formula mismatches; 0 non-null solenoids when outlet=0")

    dec_causal = (
        int((p_dec["state_event_t_ms"].dropna() > p_dec.loc[p_dec["state_event_t_ms"].notna(), "t_ms"]).sum()) == 0
        and int((p_dec["belt_speed_event_t_ms"].dropna() > p_dec.loc[p_dec["belt_speed_event_t_ms"].notna(), "t_ms"]).sum()) == 0
        and int((p_dec["encoder_fault_event_t_ms"].dropna() > p_dec.loc[p_dec["encoder_fault_event_t_ms"].notna(), "t_ms"]).sum()) == 0
    )
    hit_causal = (
        int((p_hit["state_event_t_ms"].dropna() > p_hit.loc[p_hit["state_event_t_ms"].notna(), "t_ms"]).sum()) == 0
        and int((p_hit["belt_speed_event_t_ms"].dropna() > p_hit.loc[p_hit["belt_speed_event_t_ms"].notna(), "t_ms"]).sum()) == 0
        and int((p_hit["encoder_fault_event_t_ms"].dropna() > p_hit.loc[p_hit["encoder_fault_event_t_ms"].notna(), "t_ms"]).sum()) == 0
    )
    add_check("Backward-only alignment (`source_t_ms <= record_t_ms`)", dec_causal and hit_causal, "0 causal violations across decision and sensor_hit")

    zero_rows = p_ms[p_ms["belt_speed_cps"] == 0.0]
    zero_move_ok = True
    max_stop_delta = 0.0
    for idx in zero_rows.index:
        if idx + 1 < len(p_ms) and p_ms.loc[idx + 1, "run_id"] == p_ms.loc[idx, "run_id"]:
            delta = abs(float(p_ms.loc[idx + 1, "estimated_belt_position_cups"] - p_ms.loc[idx, "estimated_belt_position_cups"]))
            max_stop_delta = max(max_stop_delta, delta)
            if delta > 1e-9:
                zero_move_ok = False
    add_check("Zero belt movement during stopped intervals", zero_move_ok, f"Max movement delta during belt_speed=0 intervals = {max_stop_delta:.6f} cups")

    ef_before_first = p_dec[p_dec["t_ms"] < int(p_evt.loc[p_evt["kind"] == "encoder_fault", "t_ms"].min())]
    ef_init_unknown = bool(ef_before_first["encoder_fault_active"].isna().all())
    add_check(
        "Encoder fault initialization (unknown before first event)",
        ef_init_unknown,
        f"{len(ef_before_first):,} rows before first encoder_fault event preserved as NULL (unknown)",
    )

    l3_s2 = int(((p_dec["lane"] == 3) & (p_dec["status"] == 2)).sum())
    l6_cnt = int((p_dec["lane"] == 6).sum())
    l45_hits = int(p_hit["lane"].isin([4, 5]).sum())
    abn_ok = (
        l3_s2 == int(((r_dec["lane"] == 3) & (r_dec["status"] == 2)).sum())
        and l6_cnt == int((r_dec["lane"] == 6).sum())
        and l45_hits == int(r_hit["lane"].isin([4, 5]).sum())
    )
    add_check(
        "Abnormal operating conditions preserved",
        abn_ok,
        f"Lane 3 status=2 ({l3_s2:,}), Lane 6 rows ({l6_cnt:,}), Lanes 4-5 sensor_hits ({l45_hits:,}) intact",
    )

    r0_start, r0_stop = int(runs_df["run_start_t_ms"].min()), int(runs_df["run_stop_t_ms"].max())
    bounds_ok = (
        int(p_dec["t_ms"].min()) >= r0_start
        and int(p_dec["t_ms"].max()) <= r0_stop
        and int(p_hit["t_ms"].min()) >= r0_start
        and int(p_hit["t_ms"].max()) <= r0_stop
    )
    add_check("Run-boundary consistency", bounds_ok, f"All records fall within [{ms_to_utc_iso(r0_start)}, {ms_to_utc_iso(r0_stop)}]")

    add_check(
        "Future-event perturbation test (zero leakage)",
        perturbation_res["passed"],
        f"Perturbed events >= {perturbation_res['perturb_utc']}; {perturbation_res['decision_rows_tested']:,} decision & {perturbation_res['sensor_hit_rows_tested']:,} sensor_hit earlier rows bit-for-bit identical",
    )

    val_df = pd.DataFrame(checks)
    if (val_df["Status"] != "PASS").any():
        failed = val_df[val_df["Status"] != "PASS"]
        raise AssertionError(f"Validation failed:\n{failed.to_string(index=False)}")
    return val_df
