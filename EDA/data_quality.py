"""Data quality validation for missingness, duplicates, ranges, timestamps, and machine configuration."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import (
    EXPECTED_CUP_MAX,
    EXPECTED_CUP_MIN,
    EXPECTED_OUTLETS,
    EXPECTED_STATUSES,
)
from utils import ms_to_utc_str


def analyze_data_quality(tables: dict[str, pd.DataFrame], db_meta: dict[str, Any]) -> dict[str, Any]:
    """Validate missingness, duplicates, ranges, timestamps, machine config, and solenoid mapping."""
    dec = tables["decision"]
    hit = tables["sensor_hit"]
    evt = tables["event"]

    # Missingness by status in decision
    miss_by_status_rows = []
    for st, grp in dec.groupby("status", sort=True):
        row = {"Status": f"{st} ({EXPECTED_STATUSES.get(int(st), 'Unknown')})", "Rows": len(grp)}
        for col in ["solenoid", "grade", "diameter_mm", "hue", "blemish", "mould_rot", "skin_cracks"]:
            row[col] = f"{int(grp[col].isna().sum()):,} ({grp[col].isna().mean() * 100:.1f}%)"
        miss_by_status_rows.append(row)
    miss_by_status_df = pd.DataFrame(miss_by_status_rows)

    # Structural vs unexpected missingness checks
    unexpected_nulls = {
        "decision_status0_solenoid_null": int(((dec["status"] == 0) & dec["solenoid"].isna()).sum()),
        "decision_status0_grade_null": int(((dec["status"] == 0) & dec["grade"].isna()).sum()),
        "decision_status_nonzero_solenoid_notnull": int(((dec["status"] != 0) & dec["solenoid"].notna()).sum()),
        "decision_status_nonzero_grade_notnull": int(((dec["status"] != 0) & dec["grade"].notna()).sum()),
        "decision_status_012_feature_null": int(
            (dec["status"].isin([0, 1, 2]) & dec[["diameter_mm", "hue", "blemish", "mould_rot", "skin_cracks"]].isna().any(axis=1)).sum()
        ),
        "decision_status3_feature_notnull": int(
            ((dec["status"] == 3) & dec[["diameter_mm", "hue", "blemish", "mould_rot", "skin_cracks"]].notna().any(axis=1)).sum()
        ),
        "sensor_hit_any_null": int(hit.isna().sum().sum()),
        "event_value_null_unexpected": int((evt["kind"].isin(["belt_speed", "encoder_fault"]) & evt["value"].isna()).sum()),
        "event_text_null_unexpected": int(((evt["kind"] == "plc_counters") & evt["text"].isna()).sum()),
    }

    # Primary key & duplicate checks
    dup_checks = {
        "decision_id_unique": bool(dec["id"].is_unique),
        "decision_id_monotonic": bool(dec["id"].is_monotonic_increasing),
        "decision_exact_dups_excl_id": int(dec.duplicated(subset=dec.columns.drop("id")).sum()),
        "decision_same_t_lane_cup": int(dec.duplicated(subset=["t_ms", "lane", "cup_index"]).sum()),
        "sensor_hit_id_unique": bool(hit["id"].is_unique),
        "sensor_hit_id_monotonic": bool(hit["id"].is_monotonic_increasing),
        "sensor_hit_exact_dups_excl_id": int(hit.duplicated(subset=["t_ms", "lane", "cup_index"]).sum()),
        "event_id_unique": bool(evt["id"].is_unique),
        "event_id_monotonic": bool(evt["id"].is_monotonic_increasing),
        "event_exact_dups_excl_id": int(evt.duplicated(subset=["t_ms", "kind", "lane", "value", "text"]).sum()),
    }

    # Configuration & range validation
    lanes_obs = sorted(dec["lane"].dropna().astype(int).unique().tolist())
    hit_lanes_obs = sorted(hit["lane"].dropna().astype(int).unique().tolist())
    outlets_obs = sorted(dec["outlet"].dropna().astype(int).unique().tolist())
    active_outlets = [o for o in outlets_obs if o > 0]
    unused_outlets = sorted(set(EXPECTED_OUTLETS) - set(active_outlets))
    statuses_obs = sorted(dec["status"].dropna().astype(int).unique().tolist())
    cup_min, cup_max = int(dec["cup_index"].min()), int(dec["cup_index"].max())
    hit_cup_min, hit_cup_max = int(hit["cup_index"].min()), int(hit["cup_index"].max())

    # Solenoid formula validation: solenoid = (lane - 1) * 24 + outlet when outlet > 0; NULL when outlet == 0
    ejected = dec[dec["outlet"] > 0]
    not_ejected = dec[dec["outlet"] == 0]
    expected_sol = (ejected["lane"] - 1) * 24 + ejected["outlet"]
    sol_formula_mismatches = int((ejected["solenoid"] != expected_sol).sum())
    sol_null_when_outlet0_violations = int(not_ejected["solenoid"].notna().sum())
    outlet0_vs_status_nonzero_mismatch = int(((dec["outlet"] == 0) != (dec["status"] != 0)).sum())

    # Physical / domain range checks on measured fruits
    measured = dec[dec["diameter_mm"].notna()]
    invalid_values = {
        "diameter_le_0": int((measured["diameter_mm"] <= 0).sum()),
        "hue_outside_0_120": int(((measured["hue"] < 0) | (measured["hue"] > 120)).sum()),
        "blemish_outside_0_1": int(((measured["blemish"] < 0) | (measured["blemish"] > 1)).sum()),
        "mould_rot_not_01": int((~measured["mould_rot"].isin([0, 1])).sum()),
        "skin_cracks_not_01": int((~measured["skin_cracks"].isin([0, 1])).sum()),
        "outlet_outside_0_24": int(((dec["outlet"] < 0) | (dec["outlet"] > 24)).sum()),
        "solenoid_outside_1_144": int(
            ((ejected["solenoid"] < 1) | (ejected["solenoid"] > 144)).sum()
        ),
        "cup_index_outside_1_2047_decision": int(
            ((dec["cup_index"] < EXPECTED_CUP_MIN) | (dec["cup_index"] > EXPECTED_CUP_MAX)).sum()
        ),
        "cup_index_outside_1_2047_sensor_hit": int(
            ((hit["cup_index"] < EXPECTED_CUP_MIN) | (hit["cup_index"] > EXPECTED_CUP_MAX)).sum()
        ),
        "negative_belt_speed": int((evt.loc[evt["kind"] == "belt_speed", "value"] < 0).sum()),
    }

    # Timestamps, ordering, duration, and machine runs
    ts_rows = []
    for tname, df in tables.items():
        tmin = int(df["t_ms"].min())
        tmax = int(df["t_ms"].max())
        dur_s = (tmax - tmin) / 1000.0
        neg_diffs = int((df["t_ms"].diff() < 0).sum())
        ts_rows.append(
            {
                "Table": tname,
                "Min t_ms": tmin,
                "Start (UTC)": ms_to_utc_str(tmin),
                "Max t_ms": tmax,
                "End (UTC)": ms_to_utc_str(tmax),
                "Duration (s)": round(dur_s, 3),
                "Duration (h)": round(dur_s / 3600.0, 4),
                "Global Monotonic": bool(df["t_ms"].is_monotonic_increasing),
                "Negative Diffs": neg_diffs,
            }
        )
    ts_summary_df = pd.DataFrame(ts_rows)

    within_lane_mono = {}
    for ln, grp in dec.groupby("lane", sort=True):
        diffs = grp["t_ms"].diff().dropna()
        within_lane_mono[int(ln)] = {
            "monotonic": bool(grp["t_ms"].is_monotonic_increasing),
            "neg_diffs": int((diffs < 0).sum()),
            "min_diff_ms": int(diffs.min()) if len(diffs) else 0,
            "median_diff_ms": float(diffs.median()) if len(diffs) else 0.0,
            "max_diff_ms": int(diffs.max()) if len(diffs) else 0,
        }

    run_starts_dec = dec["run_start"].unique().tolist()
    run_start_events = evt[evt["kind"] == "run_start"]
    run_stop_events = evt[evt["kind"] == "run_stop"]

    # Investigate ending timestamp vs nominal 4-hour run (14,400 s)
    evt_start_ms = int(run_start_events["t_ms"].iloc[0]) if len(run_start_events) else int(evt["t_ms"].min())
    evt_stop_ms = int(run_stop_events["t_ms"].iloc[-1]) if len(run_stop_events) else int(evt["t_ms"].max())
    nominal_4h_end_ms = evt_start_ms + 4 * 3600 * 1000
    extra_seconds = (evt_stop_ms - nominal_4h_end_ms) / 1000.0

    # Check encoder fault stop duration to explain the +8s
    ef = evt[evt["kind"] == "encoder_fault"].sort_values("t_ms")
    ef_total_s = 0.0
    if len(ef) >= 2:
        starts = ef[ef["value"] == 1]["t_ms"].values
        stops = ef[ef["value"] == 0]["t_ms"].values
        for s, e in zip(starts, stops):
            ef_total_s += (e - s) / 1000.0

    return {
        "integrity_check": db_meta["integrity_check"],
        "miss_by_status_df": miss_by_status_df,
        "unexpected_nulls": unexpected_nulls,
        "dup_checks": dup_checks,
        "config_checks": {
            "lanes_obs": lanes_obs,
            "hit_lanes_obs": hit_lanes_obs,
            "active_outlets": active_outlets,
            "unused_outlets": unused_outlets,
            "active_solenoids_count": int(ejected["solenoid"].nunique()),
            "statuses_obs": statuses_obs,
            "cup_range_decision": (cup_min, cup_max),
            "cup_range_sensor_hit": (hit_cup_min, hit_cup_max),
            "sol_formula_mismatches": sol_formula_mismatches,
            "sol_null_when_outlet0_violations": sol_null_when_outlet0_violations,
            "outlet0_vs_status_nonzero_mismatch": outlet0_vs_status_nonzero_mismatch,
        },
        "invalid_values": invalid_values,
        "ts_summary_df": ts_summary_df,
        "within_lane_mono": within_lane_mono,
        "run_starts_dec": run_starts_dec,
        "n_run_start_events": len(run_start_events),
        "n_run_stop_events": len(run_stop_events),
        "ending_ts_investigation": {
            "run_start_ms": evt_start_ms,
            "run_start_utc": ms_to_utc_str(evt_start_ms),
            "nominal_4h_end_ms": nominal_4h_end_ms,
            "nominal_4h_end_utc": ms_to_utc_str(nominal_4h_end_ms),
            "actual_event_end_ms": evt_stop_ms,
            "actual_event_end_utc": ms_to_utc_str(evt_stop_ms),
            "actual_decision_end_ms": int(dec["t_ms"].max()),
            "actual_decision_end_utc": ms_to_utc_str(int(dec["t_ms"].max())),
            "actual_sensor_hit_end_ms": int(hit["t_ms"].max()),
            "actual_sensor_hit_end_utc": ms_to_utc_str(int(hit["t_ms"].max())),
            "extra_seconds_over_4h": extra_seconds,
            "encoder_fault_pause_seconds": ef_total_s,
        },
    }
