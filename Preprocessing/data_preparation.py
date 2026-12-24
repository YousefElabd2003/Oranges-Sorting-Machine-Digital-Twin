"""Data type optimization, run-boundary extraction, timestamp assignment, and cup wrap-around analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import MachineConfig
from utils import ms_series_to_utc_iso, ms_to_utc_iso


def optimize_dtypes(tables: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Assign semantically appropriate dtypes while preserving NULLs and precision."""
    mem_before = {k: int(v.memory_usage(deep=True).sum()) for k, v in tables.items()}
    dtypes_before = {k: {c: str(v[c].dtype) for c in v.columns} for k, v in tables.items()}

    dec = tables["decision"].copy()
    dec["id"] = dec["id"].astype("int64")
    dec["t_ms"] = dec["t_ms"].astype("int64")
    dec["run_start"] = dec["run_start"].astype("string")
    dec["lane"] = dec["lane"].astype("int8")
    dec["cup_index"] = dec["cup_index"].astype("int16")
    dec["status"] = dec["status"].astype("int8")
    dec["outlet"] = dec["outlet"].astype("int8")
    dec["solenoid"] = dec["solenoid"].astype("Int16")
    dec["grade"] = dec["grade"].astype("category")
    dec["diameter_mm"] = dec["diameter_mm"].astype("float64")
    dec["hue"] = dec["hue"].astype("float64")
    dec["blemish"] = dec["blemish"].astype("float64")
    dec["mould_rot"] = dec["mould_rot"].astype("Int8")
    dec["skin_cracks"] = dec["skin_cracks"].astype("Int8")

    hit = tables["sensor_hit"].copy()
    hit["id"] = hit["id"].astype("int64")
    hit["t_ms"] = hit["t_ms"].astype("int64")
    hit["lane"] = hit["lane"].astype("int8")
    hit["cup_index"] = hit["cup_index"].astype("int16")

    evt = tables["event"].copy()
    evt["id"] = evt["id"].astype("int64")
    evt["t_ms"] = evt["t_ms"].astype("int64")
    evt["kind"] = evt["kind"].astype("category")
    evt["lane"] = pd.to_numeric(evt["lane"], errors="raise").astype("Int8")
    evt["value"] = evt["value"].astype("float64")
    evt["text"] = evt["text"].astype("string")

    optimized = {"decision": dec, "sensor_hit": hit, "event": evt}
    mem_after = {k: int(v.memory_usage(deep=True).sum()) for k, v in optimized.items()}
    dtypes_after = {k: {c: str(v[c].dtype) for c in v.columns} for k, v in optimized.items()}

    mem_rows = []
    for k in ["decision", "sensor_hit", "event"]:
        b_mb = mem_before[k] / (1024 ** 2)
        a_mb = mem_after[k] / (1024 ** 2)
        red_pct = (1.0 - a_mb / b_mb) * 100.0 if b_mb > 0 else 0.0
        mem_rows.append(
            {
                "Table": k,
                "Before (MB)": round(b_mb, 3),
                "After (MB)": round(a_mb, 3),
                "Saved (MB)": round(b_mb - a_mb, 3),
                "Reduction %": f"{red_pct:.1f}%",
            }
        )
    tot_b = sum(mem_before.values()) / (1024 ** 2)
    tot_a = sum(mem_after.values()) / (1024 ** 2)
    mem_rows.append(
        {
            "Table": "TOTAL",
            "Before (MB)": round(tot_b, 3),
            "After (MB)": round(tot_a, 3),
            "Saved (MB)": round(tot_b - tot_a, 3),
            "Reduction %": f"{(1.0 - tot_a / tot_b) * 100.0:.1f}%",
        }
    )

    dtype_rows = []
    for k in ["decision", "sensor_hit", "event"]:
        for c in optimized[k].columns:
            dtype_rows.append(
                {
                    "Table": k,
                    "Column": c,
                    "Raw Dtype": dtypes_before[k][c],
                    "Optimized Dtype": dtypes_after[k][c],
                }
            )

    return optimized, {
        "memory_df": pd.DataFrame(mem_rows),
        "dtype_changes_df": pd.DataFrame(dtype_rows),
    }


def extract_run_boundaries(evt: pd.DataFrame) -> pd.DataFrame:
    """Derive verified machine runs from chronological run_start and run_stop events."""
    evt_sorted = evt.sort_values(["t_ms", "id"], kind="mergesort")
    starts = evt_sorted[evt_sorted["kind"] == "run_start"][["id", "t_ms"]].reset_index(drop=True)
    stops = evt_sorted[evt_sorted["kind"] == "run_stop"][["id", "t_ms"]].reset_index(drop=True)

    if starts.empty:
        raise ValueError("No run_start event found in event table.")

    runs = []
    for i in range(len(starts)):
        s_ms = int(starts.loc[i, "t_ms"])
        matching_stops = stops[stops["t_ms"] >= s_ms]
        e_ms = int(matching_stops["t_ms"].iloc[0]) if not matching_stops.empty else int(evt_sorted["t_ms"].max())
        runs.append(
            {
                "run_id": i + 1,
                "run_start_t_ms": s_ms,
                "run_stop_t_ms": e_ms,
                "run_start_utc": ms_to_utc_iso(s_ms),
                "run_stop_utc": ms_to_utc_iso(e_ms),
                "duration_s": (e_ms - s_ms) / 1000.0,
            }
        )
    return pd.DataFrame(runs)


def assign_timestamps_and_runs(df: pd.DataFrame, runs_df: pd.DataFrame) -> pd.DataFrame:
    """Add timestamp_utc, run_id, elapsed_time_s, and sort chronologically by (t_ms, id)."""
    out = df.sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)
    out["timestamp_utc"] = ms_series_to_utc_iso(out["t_ms"]).astype("string")

    run_ids = np.full(len(out), -1, dtype=np.int16)
    run_starts_ms = np.full(len(out), -1, dtype=np.int64)
    t_vals = out["t_ms"].to_numpy(dtype=np.int64)

    for _, r in runs_df.iterrows():
        mask = (t_vals >= int(r["run_start_t_ms"])) & (t_vals <= int(r["run_stop_t_ms"]))
        run_ids[mask] = int(r["run_id"])
        run_starts_ms[mask] = int(r["run_start_t_ms"])

    if (run_ids == -1).any():
        n_oob = int((run_ids == -1).sum())
        raise ValueError(f"{n_oob} records fall outside verified run boundaries.")

    out["run_id"] = pd.Series(run_ids, dtype="int16")
    out["elapsed_time_s"] = ((t_vals - run_starts_ms) / 1000.0).astype("float64")
    return out


def analyze_cup_wraparound(dec: pd.DataFrame, hit: pd.DataFrame, cfg: MachineConfig) -> dict[str, Any]:
    """Analyze per-lane cup-index wrap-around, empty cups, and repeated cup separation."""
    modulus = cfg.cup_index_max  # 2047 (1..2047)
    lane_rows = []
    for ln in cfg.lanes:
        g = dec[dec["lane"] == ln].sort_values(["t_ms", "id"], kind="mergesort")
        c = g["cup_index"].to_numpy(dtype=np.int64)
        pos = g["estimated_belt_position_cups"].to_numpy(dtype=np.float64)

        mod_step = ((c[1:] - c[:-1] - 1) % modulus) + 1
        wraps = int(np.sum(c[1:] < c[:-1]))
        same_consec = int(np.sum(c[1:] == c[:-1]))
        empty_skipped = int(np.sum(mod_step - 1))
        total_cup_span = int(np.sum(mod_step)) + 1
        belt_pos_span = float(pos[-1] - pos[0]) if len(pos) > 1 else 0.0

        g_sorted_cup = g.sort_values(["cup_index", "t_ms"], kind="mergesort")
        same_cup_mask = g_sorted_cup["cup_index"].eq(g_sorted_cup["cup_index"].shift(1))
        repeat_dt_s = (g_sorted_cup["t_ms"].diff()[same_cup_mask] / 1000.0).dropna()

        lane_rows.append(
            {
                "Lane": ln,
                "Decision Rows": len(g),
                "Wrap-Arounds (2047→1)": wraps,
                "Same Consec. Cup": same_consec,
                "Max Step (cups)": int(mod_step.max()),
                "Empty Cups Skipped": empty_skipped,
                "Total Cup Span": total_cup_span,
                "Est. Belt Span (cups)": round(belt_pos_span, 2),
                "Min Repeat Δt (s)": round(float(repeat_dt_s.min()), 2) if len(repeat_dt_s) else np.nan,
                "Median Repeat Δt (s)": round(float(repeat_dt_s.median()), 2) if len(repeat_dt_s) else np.nan,
            }
        )

    hit_rows = []
    for ln in cfg.lanes:
        g = hit[hit["lane"] == ln].sort_values(["t_ms", "id"], kind="mergesort")
        c = g["cup_index"].to_numpy(dtype=np.int64)
        wraps = int(np.sum(c[1:] < c[:-1]))
        same_consec = int(np.sum(c[1:] == c[:-1]))
        hit_rows.append(
            {
                "Lane": ln,
                "Sensor Hits": len(g),
                "Unique Cups": int(g["cup_index"].nunique()),
                "Wrap-Arounds": wraps,
                "Same Consec. Cup": same_consec,
            }
        )

    return {
        "decision_cup_df": pd.DataFrame(lane_rows),
        "sensor_hit_cup_df": pd.DataFrame(hit_rows),
        "expected_full_cycle_s": modulus / cfg.nominal_belt_speed_cps,
        "expected_sensor_travel_s": cfg.lane_end_sensor_offset_cups / cfg.nominal_belt_speed_cps,
    }
