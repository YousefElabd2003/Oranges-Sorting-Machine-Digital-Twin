"""Read-only SQLite loading and raw input validation for Phase 2 Data Preprocessing."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from config import MachineConfig


def load_raw_database_readonly(db_path: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Open raw SQLite database strictly in read-only mode and load all 3 tables."""
    if not db_path.exists():
        raise FileNotFoundError(f"Raw database not found: {db_path}")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        integrity = [r[0] for r in cur.execute("PRAGMA integrity_check").fetchall()]
        tables = {
            "decision": pd.read_sql_query("SELECT * FROM decision", conn),
            "sensor_hit": pd.read_sql_query("SELECT * FROM sensor_hit", conn),
            "event": pd.read_sql_query("SELECT * FROM event", conn),
        }
    finally:
        conn.close()

    meta = {
        "path": str(db_path.resolve()),
        "size_bytes": db_path.stat().st_size,
        "integrity": integrity,
        "row_counts": {k: len(v) for k, v in tables.items()},
    }
    return tables, meta


def validate_raw_inputs(tables: dict[str, pd.DataFrame], cfg: MachineConfig) -> dict[str, Any]:
    """Validate structural missingness, duplicates, ranges, and machine configuration."""
    dec = tables["decision"]
    hit = tables["sensor_hit"]
    evt = tables["event"]

    # Structural missingness verification
    unexpected_nulls = {
        "decision_status0_solenoid_null": int(((dec["status"] == 0) & dec["solenoid"].isna()).sum()),
        "decision_status0_grade_null": int(((dec["status"] == 0) & dec["grade"].isna()).sum()),
        "decision_status_nz_solenoid_notnull": int(((dec["status"] != 0) & dec["solenoid"].notna()).sum()),
        "decision_status_nz_grade_notnull": int(((dec["status"] != 0) & dec["grade"].notna()).sum()),
        "decision_status_012_feat_null": int(
            (dec["status"].isin([0, 1, 2]) & dec[["diameter_mm", "hue", "blemish", "mould_rot", "skin_cracks"]].isna().any(axis=1)).sum()
        ),
        "decision_status3_feat_notnull": int(
            ((dec["status"] == 3) & dec[["diameter_mm", "hue", "blemish", "mould_rot", "skin_cracks"]].notna().any(axis=1)).sum()
        ),
        "sensor_hit_any_null": int(hit.isna().sum().sum()),
        "event_numeric_kind_value_null": int((evt["kind"].isin(["belt_speed", "encoder_fault"]) & evt["value"].isna()).sum()),
        "event_plc_text_null": int(((evt["kind"] == "plc_counters") & evt["text"].isna()).sum()),
    }

    # Duplicate & primary key verification
    duplicates = {
        "decision_pk_unique": bool(dec["id"].is_unique),
        "sensor_hit_pk_unique": bool(hit["id"].is_unique),
        "event_pk_unique": bool(evt["id"].is_unique),
        "decision_exact_dups_excl_id": int(dec.duplicated(subset=dec.columns.drop("id")).sum()),
        "sensor_hit_exact_dups_excl_id": int(hit.duplicated(subset=["t_ms", "lane", "cup_index"]).sum()),
        "sensor_hit_same_t_lane": int(hit.duplicated(subset=["t_ms", "lane"]).sum()),
        "event_exact_dups_excl_id": int(evt.duplicated(subset=["t_ms", "kind", "lane", "value", "text"]).sum()),
    }

    # Machine configuration & solenoid mapping verification
    ejected = dec[dec["outlet"] > 0]
    not_ejected = dec[dec["outlet"] == 0]
    expected_sol = (ejected["lane"] - 1) * cfg.outlets_per_lane + ejected["outlet"]

    measured = dec[dec["diameter_mm"].notna()]
    config_checks = {
        "lanes_decision": sorted(dec["lane"].dropna().astype(int).unique().tolist()),
        "lanes_sensor_hit": sorted(hit["lane"].dropna().astype(int).unique().tolist()),
        "statuses": sorted(dec["status"].dropna().astype(int).unique().tolist()),
        "cup_range_decision": (int(dec["cup_index"].min()), int(dec["cup_index"].max())),
        "cup_range_sensor_hit": (int(hit["cup_index"].min()), int(hit["cup_index"].max())),
        "solenoid_formula_mismatches": int((ejected["solenoid"] != expected_sol).sum()),
        "solenoid_null_when_outlet0_violations": int(not_ejected["solenoid"].notna().sum()),
        "outlet0_vs_status_nz_mismatch": int(((dec["outlet"] == 0) != (dec["status"] != 0)).sum()),
        "active_outlets_count": int(ejected["outlet"].nunique()),
        "active_solenoids_count": int(ejected["solenoid"].nunique()),
        "unused_outlets": sorted(set(cfg.outlets) - set(ejected["outlet"].astype(int).unique())),
    }

    range_violations = {
        "diameter_le_0": int((measured["diameter_mm"] <= 0).sum()),
        "hue_outside_0_120": int(((measured["hue"] < 0) | (measured["hue"] > 120)).sum()),
        "blemish_outside_0_1": int(((measured["blemish"] < 0) | (measured["blemish"] > 1)).sum()),
        "mould_rot_not_01": int((~measured["mould_rot"].isin([0, 1])).sum()),
        "skin_cracks_not_01": int((~measured["skin_cracks"].isin([0, 1])).sum()),
        "outlet_outside_0_24": int(((dec["outlet"] < 0) | (dec["outlet"] > cfg.outlets_per_lane)).sum()),
        "solenoid_outside_1_144": int(((ejected["solenoid"] < 1) | (ejected["solenoid"] > cfg.total_solenoids)).sum()),
        "belt_speed_negative": int((evt.loc[evt["kind"] == "belt_speed", "value"] < 0).sum()),
        "encoder_fault_not_01": int((~evt.loc[evt["kind"] == "encoder_fault", "value"].isin([0, 1])).sum()),
    }

    return {
        "unexpected_nulls": unexpected_nulls,
        "total_unexpected_nulls": sum(unexpected_nulls.values()),
        "duplicates": duplicates,
        "config_checks": config_checks,
        "range_violations": range_violations,
        "total_range_violations": sum(range_violations.values()),
    }
