"""Read-only SQLite database loading and table profiling for Phase 1 EDA."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import TABLE_METADATA


def load_database_readonly(db_path: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Open SQLite database strictly in read-only mode and load all three tables."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        integrity = [r[0] for r in cur.execute("PRAGMA integrity_check").fetchall()]
        schema_rows = cur.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type, name"
        ).fetchall()
        tables = {
            "decision": pd.read_sql_query("SELECT * FROM decision", conn),
            "sensor_hit": pd.read_sql_query("SELECT * FROM sensor_hit", conn),
            "event": pd.read_sql_query("SELECT * FROM event", conn),
        }
    finally:
        conn.close()

    meta = {
        "db_path": str(db_path.resolve()),
        "file_size_bytes": db_path.stat().st_size,
        "integrity_check": integrity,
        "schema": schema_rows,
    }
    return tables, meta


def analyze_tables(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Compute shape, dtypes, memory usage, unique values, descriptive stats, and head(10)."""
    profiles: dict[str, Any] = {}
    for name, df in tables.items():
        mem_bytes = int(df.memory_usage(deep=True).sum())
        col_rows = []
        for col in df.columns:
            desc, unit = TABLE_METADATA[name]["columns"].get(col, ("", ""))
            n_null = int(df[col].isna().sum())
            col_rows.append(
                {
                    "Column": col,
                    "Dtype": str(df[col].dtype),
                    "Unit": unit,
                    "Unique (excl. NULL)": int(df[col].nunique(dropna=True)),
                    "Missing": n_null,
                    "Missing %": f"{n_null / len(df) * 100:.2f}%" if len(df) else "0.00%",
                    "Description": desc,
                }
            )
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        desc_df = (
            df[num_cols].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T.reset_index().rename(columns={"index": "Column"})
            if num_cols
            else pd.DataFrame()
        )
        profiles[name] = {
            "purpose": TABLE_METADATA[name]["purpose"],
            "n_rows": len(df),
            "n_cols": df.shape[1],
            "memory_mb": mem_bytes / (1024 ** 2),
            "columns_df": pd.DataFrame(col_rows),
            "head10": df.head(10).copy(),
            "describe_df": desc_df,
        }
    return profiles
