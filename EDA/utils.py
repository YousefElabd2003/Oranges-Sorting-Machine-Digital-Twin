"""Formatting and Markdown table rendering utilities for Phase 1 EDA."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd


def ms_to_utc_str(t_ms: int | float) -> str:
    """Convert Unix milliseconds to an ISO-8601 UTC string with millisecond precision."""
    dt = datetime.fromtimestamp(float(t_ms) / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + " UTC"


def fmt_int(val: Any) -> str:
    """Format an integer value with thousands separators."""
    return f"{int(val):,}"


def fmt_float(val: Any, decimals: int = 2) -> str:
    """Format a floating-point value with thousands separators and fixed decimals."""
    if pd.isna(val):
        return "NULL"
    return f"{float(val):,.{decimals}f}"


def fmt_pct(val: Any, decimals: int = 2) -> str:
    """Format a proportion in [0, 1] as a percentage string."""
    if pd.isna(val):
        return "N/A"
    return f"{float(val) * 100:.{decimals}f}%"


def df_to_md(df: pd.DataFrame, max_col_width: int = 250) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table without external dependencies."""
    cols = [str(c) for c in df.columns]
    dtypes = [df[c].dtype for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for row_vals in df.itertuples(index=False, name=None):
        cells = []
        for val, dt in zip(row_vals, dtypes):
            if pd.isna(val):
                s = "NULL"
            elif pd.api.types.is_bool_dtype(dt) or isinstance(val, (bool, np.bool_)):
                s = "True" if bool(val) else "False"
            elif pd.api.types.is_integer_dtype(dt):
                s = f"{int(val):,}"
            elif pd.api.types.is_float_dtype(dt) or isinstance(val, (float, np.floating)):
                s = f"{float(val):.4f}" if abs(float(val)) < 10 else f"{float(val):,.2f}"
            else:
                s = str(val)
            s = s.replace("|", "\\|").replace("\n", " ")
            if len(s) > max_col_width:
                s = s[: max_col_width - 3] + "..."
            cells.append(s)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])
