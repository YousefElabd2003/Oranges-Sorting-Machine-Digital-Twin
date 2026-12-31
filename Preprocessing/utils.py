"""UTC timestamp conversion and Markdown table rendering utilities for Phase 2."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd


def ms_to_utc_iso(t_ms: int | float) -> str:
    """Convert Unix milliseconds to an ISO-8601 UTC string with millisecond precision."""
    dt = datetime.fromtimestamp(float(t_ms) / 1000.0, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def ms_series_to_utc_iso(s: pd.Series) -> pd.Series:
    """Vectorized conversion of Unix millisecond Series to ISO-8601 UTC strings."""
    dt = pd.to_datetime(s, unit="ms", utc=True)
    return dt.dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z"


def df_to_md(df: pd.DataFrame, max_col_width: int = 250) -> str:
    """Render a DataFrame as a clean GitHub-flavored Markdown table."""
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
