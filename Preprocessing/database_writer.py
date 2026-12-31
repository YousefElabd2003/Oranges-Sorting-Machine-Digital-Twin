"""Explicit SQLite schema creation and persistence for the preprocessed 4-hour database."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd


SCHEMA_SQL = """
CREATE TABLE decision (
    id                           INTEGER PRIMARY KEY,
    t_ms                         INTEGER NOT NULL,
    run_start                    TEXT    NOT NULL,
    lane                         INTEGER NOT NULL,
    cup_index                    INTEGER NOT NULL,
    status                       INTEGER NOT NULL,
    outlet                       INTEGER NOT NULL,
    solenoid                     INTEGER,
    grade                        TEXT,
    diameter_mm                  REAL,
    hue                          REAL,
    blemish                      REAL,
    mould_rot                    INTEGER,
    skin_cracks                  INTEGER,
    timestamp_utc                TEXT    NOT NULL,
    run_id                       INTEGER NOT NULL,
    elapsed_time_s               REAL    NOT NULL,
    belt_speed_cps               REAL,
    belt_speed_event_t_ms        INTEGER,
    encoder_fault_active         INTEGER,
    encoder_fault_event_t_ms     INTEGER,
    belt_stopped                 INTEGER,
    machine_state                TEXT    NOT NULL,
    state_event_t_ms             INTEGER,
    estimated_belt_position_cups REAL
);

CREATE TABLE sensor_hit (
    id                           INTEGER PRIMARY KEY,
    t_ms                         INTEGER NOT NULL,
    lane                         INTEGER NOT NULL,
    cup_index                    INTEGER NOT NULL,
    timestamp_utc                TEXT    NOT NULL,
    run_id                       INTEGER NOT NULL,
    elapsed_time_s               REAL    NOT NULL,
    belt_speed_cps               REAL,
    belt_speed_event_t_ms        INTEGER,
    encoder_fault_active         INTEGER,
    encoder_fault_event_t_ms     INTEGER,
    belt_stopped                 INTEGER,
    machine_state                TEXT    NOT NULL,
    state_event_t_ms             INTEGER,
    estimated_belt_position_cups REAL
);

CREATE TABLE event (
    id             INTEGER PRIMARY KEY,
    t_ms           INTEGER NOT NULL,
    kind           TEXT    NOT NULL,
    lane           INTEGER,
    value          REAL,
    text           TEXT,
    timestamp_utc  TEXT    NOT NULL,
    run_id         INTEGER NOT NULL,
    elapsed_time_s REAL    NOT NULL
);

CREATE TABLE machine_state (
    state_id                     INTEGER PRIMARY KEY,
    run_id                       INTEGER NOT NULL,
    t_ms                         INTEGER NOT NULL,
    timestamp_utc                TEXT    NOT NULL,
    elapsed_time_s               REAL    NOT NULL,
    belt_speed_cps               REAL,
    belt_speed_event_t_ms        INTEGER,
    encoder_fault_active         INTEGER,
    encoder_fault_event_t_ms     INTEGER,
    belt_stopped                 INTEGER,
    machine_state                TEXT    NOT NULL,
    estimated_belt_position_cups REAL
);
"""

INDEXES_SQL = """
CREATE INDEX idx_decision_time          ON decision (t_ms, id);
CREATE INDEX idx_decision_lane_time     ON decision (lane, t_ms, id);
CREATE INDEX idx_decision_lane_cup_time ON decision (lane, cup_index, t_ms);
CREATE INDEX idx_decision_run_time      ON decision (run_id, t_ms, id);

CREATE INDEX idx_sensor_hit_time          ON sensor_hit (t_ms, id);
CREATE INDEX idx_sensor_hit_lane_time     ON sensor_hit (lane, t_ms, id);
CREATE INDEX idx_sensor_hit_lane_cup_time ON sensor_hit (lane, cup_index, t_ms);
CREATE INDEX idx_sensor_hit_run_time      ON sensor_hit (run_id, t_ms, id);

CREATE INDEX idx_event_time      ON event (t_ms, id);
CREATE INDEX idx_event_kind_time ON event (kind, t_ms, id);
CREATE INDEX idx_event_run_time  ON event (run_id, t_ms, id);

CREATE INDEX idx_machine_state_run_time ON machine_state (run_id, t_ms);
"""


def _to_sqlite_records(df: pd.DataFrame, columns: list[str]) -> list[tuple[Any, ...]]:
    """Convert DataFrame rows to Python tuples with native None for NULLs and preserved ints/floats."""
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


def write_preprocessed_database(
    out_path: Path,
    dec: pd.DataFrame,
    hit: pd.DataFrame,
    evt: pd.DataFrame,
    ms_df: pd.DataFrame,
) -> dict[str, Any]:
    """Create `outputs_4h/preprocessed_4h.db` with explicit SQLite schemas and indexes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    conn = sqlite3.connect(str(out_path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode = DELETE;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.executescript(SCHEMA_SQL)

        dec_cols = [
            "id", "t_ms", "run_start", "lane", "cup_index", "status", "outlet",
            "solenoid", "grade", "diameter_mm", "hue", "blemish", "mould_rot", "skin_cracks",
            "timestamp_utc", "run_id", "elapsed_time_s",
            "belt_speed_cps", "belt_speed_event_t_ms", "encoder_fault_active",
            "encoder_fault_event_t_ms", "belt_stopped", "machine_state",
            "state_event_t_ms", "estimated_belt_position_cups",
        ]
        hit_cols = [
            "id", "t_ms", "lane", "cup_index",
            "timestamp_utc", "run_id", "elapsed_time_s",
            "belt_speed_cps", "belt_speed_event_t_ms", "encoder_fault_active",
            "encoder_fault_event_t_ms", "belt_stopped", "machine_state",
            "state_event_t_ms", "estimated_belt_position_cups",
        ]
        evt_cols = ["id", "t_ms", "kind", "lane", "value", "text", "timestamp_utc", "run_id", "elapsed_time_s"]
        ms_cols = [
            "state_id", "run_id", "t_ms", "timestamp_utc", "elapsed_time_s",
            "belt_speed_cps", "belt_speed_event_t_ms", "encoder_fault_active",
            "encoder_fault_event_t_ms", "belt_stopped", "machine_state",
            "estimated_belt_position_cups",
        ]

        cur.executemany(
            f"INSERT INTO decision ({', '.join(dec_cols)}) VALUES ({', '.join(['?']*len(dec_cols))})",
            _to_sqlite_records(dec, dec_cols),
        )
        cur.executemany(
            f"INSERT INTO sensor_hit ({', '.join(hit_cols)}) VALUES ({', '.join(['?']*len(hit_cols))})",
            _to_sqlite_records(hit, hit_cols),
        )
        cur.executemany(
            f"INSERT INTO event ({', '.join(evt_cols)}) VALUES ({', '.join(['?']*len(evt_cols))})",
            _to_sqlite_records(evt, evt_cols),
        )
        cur.executemany(
            f"INSERT INTO machine_state ({', '.join(ms_cols)}) VALUES ({', '.join(['?']*len(ms_cols))})",
            _to_sqlite_records(ms_df, ms_cols),
        )

        cur.executescript(INDEXES_SQL)
        conn.commit()
    finally:
        conn.close()

    return {
        "path": str(out_path.resolve()),
        "size_bytes": out_path.stat().st_size,
    }
