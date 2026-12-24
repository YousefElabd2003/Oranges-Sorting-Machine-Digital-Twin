"""PLC counter parsing, leak-free machine-state reconstruction, and backward temporal alignment."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from utils import ms_to_utc_iso


def parse_plc_counters(evt: pd.DataFrame) -> list[dict[str, Any]]:
    """Parse and validate JSON payloads from plc_counters events (audit only; never attached to earlier rows)."""
    parsed = []
    plc_rows = evt[evt["kind"] == "plc_counters"].sort_values(["t_ms", "id"], kind="mergesort")
    for _, r in plc_rows.iterrows():
        payload = json.loads(str(r["text"]))
        parsed.append(
            {
                "event_id": int(r["id"]),
                "run_id": int(r["run_id"]),
                "t_ms": int(r["t_ms"]),
                "timestamp_utc": str(r["timestamp_utc"]),
                "payload": payload,
            }
        )
    return parsed


def _derive_operating_state(
    belt_speed: float | None, in_run: bool, run_stopped: bool
) -> tuple[int | None, str]:
    """Derive `(belt_stopped, machine_state)` strictly from run status and belt speed."""
    if belt_speed is None:
        return None, ("stopped" if run_stopped else "unknown")
    if belt_speed == 0.0 or run_stopped:
        return 1, "stopped"
    if in_run and belt_speed > 0.0:
        return 0, "running"
    return 0, "unknown"


def _finalize_machine_state_df(state_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Construct the typed machine_state DataFrame from accumulated transition rows."""
    ms_df = pd.DataFrame(state_rows)
    ms_df["state_id"] = ms_df["state_id"].astype("int64")
    ms_df["run_id"] = ms_df["run_id"].astype("int16")
    ms_df["t_ms"] = ms_df["t_ms"].astype("int64")
    ms_df["timestamp_utc"] = ms_df["timestamp_utc"].astype("string")
    ms_df["elapsed_time_s"] = ms_df["elapsed_time_s"].astype("float64")
    ms_df["belt_speed_cps"] = ms_df["belt_speed_cps"].astype("float64")
    ms_df["belt_speed_event_t_ms"] = ms_df["belt_speed_event_t_ms"].astype("Int64")
    ms_df["encoder_fault_active"] = ms_df["encoder_fault_active"].astype("Int8")
    ms_df["encoder_fault_event_t_ms"] = ms_df["encoder_fault_event_t_ms"].astype("Int64")
    ms_df["belt_stopped"] = ms_df["belt_stopped"].astype("Int8")
    ms_df["machine_state"] = ms_df["machine_state"].astype("string")
    ms_df["estimated_belt_position_cups"] = ms_df["estimated_belt_position_cups"].astype("float64")
    return ms_df


def build_machine_state_timeline(evt: pd.DataFrame, runs_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct a deterministic, strictly causal machine operational state timeline.

    Rules:
    - Process events in chronological `(run_id, t_ms, id)` order.
    - Simultaneous events at the exact same `(run_id, t_ms)` are applied in ascending `id` order,
      emitting one consolidated state row per unique `(run_id, t_ms)` for deterministic `merge_asof`.
    - Cumulative belt movement (`estimated_belt_position_cups`) uses piecewise-constant belt speed:
      `pos(t) = pos(t_prev) + belt_speed_prev * (t - t_prev) / 1000.0`.
      During `belt_speed == 0.0`, zero movement is added. Never uses future speeds.
    - `encoder_fault_active` is initialized to `None` (unknown) at run start until an explicit
      `encoder_fault` event (`1` or `0`) is observed, avoiding undocumented assumptions.
    - `machine_state` is kept strictly separate from `encoder_fault_active`:
      `"running"` (active run & speed > 0), `"stopped"` (speed == 0 or run_stop), `"unknown"` otherwise.
    """
    evt_sorted = evt.sort_values(["run_id", "t_ms", "id"], kind="mergesort")
    relevant = evt_sorted[evt_sorted["kind"].isin(["run_start", "run_stop", "belt_speed", "encoder_fault"])]

    state_rows: list[dict[str, Any]] = []
    ef_intervals: list[dict[str, Any]] = []
    stop_intervals: list[dict[str, Any]] = []
    run_start_map = dict(zip(runs_df["run_id"], runs_df["run_start_t_ms"]))

    for run_id, run_evts in relevant.groupby("run_id", sort=True):
        run_id_int = int(run_id)
        run_start_ms = int(run_start_map[run_id_int])

        belt_speed: float | None = None
        belt_speed_t_ms: int | None = None
        ef_active: int | None = None  # Unknown until explicitly reported
        ef_t_ms: int | None = None
        in_run = False
        run_stopped = False

        cum_cups = 0.0
        prev_t_ms: int | None = None
        open_ef_start: int | None = None
        open_stop_start: int | None = None

        # Group by exact timestamp so simultaneous events resolve deterministically by ascending id
        for t_ms, grp in run_evts.groupby("t_ms", sort=True):
            t_ms_int = int(t_ms)

            # Advance cumulative belt movement over [prev_t_ms, t_ms_int] using PRIOR belt speed only
            if prev_t_ms is not None and belt_speed is not None and belt_speed > 0.0:
                dt_s = (t_ms_int - prev_t_ms) / 1000.0
                cum_cups += belt_speed * dt_s

            # Apply all events at this timestamp in deterministic `id` order
            for _, r in grp.iterrows():
                kind = str(r["kind"])
                if kind == "run_start":
                    in_run = True
                    run_stopped = False
                elif kind == "run_stop":
                    in_run = False
                    run_stopped = True
                elif kind == "belt_speed":
                    val = float(r["value"])
                    belt_speed = val
                    belt_speed_t_ms = t_ms_int
                    if val == 0.0 and open_stop_start is None:
                        open_stop_start = t_ms_int
                    elif val > 0.0 and open_stop_start is not None:
                        stop_intervals.append(
                            {
                                "run_id": run_id_int,
                                "start_t_ms": open_stop_start,
                                "end_t_ms": t_ms_int,
                                "start_utc": ms_to_utc_iso(open_stop_start),
                                "end_utc": ms_to_utc_iso(t_ms_int),
                                "duration_s": (t_ms_int - open_stop_start) / 1000.0,
                                "type": "mid_run_stop",
                            }
                        )
                        open_stop_start = None
                elif kind == "encoder_fault":
                    val_int = int(r["value"])
                    ef_active = val_int
                    ef_t_ms = t_ms_int
                    if val_int == 1 and open_ef_start is None:
                        open_ef_start = t_ms_int
                    elif val_int == 0 and open_ef_start is not None:
                        ef_intervals.append(
                            {
                                "run_id": run_id_int,
                                "start_t_ms": open_ef_start,
                                "end_t_ms": t_ms_int,
                                "start_utc": ms_to_utc_iso(open_ef_start),
                                "end_utc": ms_to_utc_iso(t_ms_int),
                                "duration_s": (t_ms_int - open_ef_start) / 1000.0,
                            }
                        )
                        open_ef_start = None

            belt_stopped, m_state = _derive_operating_state(belt_speed, in_run, run_stopped)

            state_rows.append(
                {
                    "state_id": len(state_rows) + 1,
                    "run_id": run_id_int,
                    "t_ms": t_ms_int,
                    "timestamp_utc": ms_to_utc_iso(t_ms_int),
                    "elapsed_time_s": (t_ms_int - run_start_ms) / 1000.0,
                    "belt_speed_cps": belt_speed,
                    "belt_speed_event_t_ms": belt_speed_t_ms,
                    "encoder_fault_active": ef_active,
                    "encoder_fault_event_t_ms": ef_t_ms,
                    "belt_stopped": belt_stopped,
                    "machine_state": m_state,
                    "estimated_belt_position_cups": cum_cups,
                }
            )
            prev_t_ms = t_ms_int

        # Record end-of-run stop if still open at run end
        if open_stop_start is not None:
            stop_intervals.append(
                {
                    "run_id": run_id_int,
                    "start_t_ms": open_stop_start,
                    "end_t_ms": prev_t_ms,
                    "start_utc": ms_to_utc_iso(open_stop_start),
                    "end_utc": ms_to_utc_iso(prev_t_ms),
                    "duration_s": (prev_t_ms - open_stop_start) / 1000.0 if prev_t_ms is not None else 0.0,
                    "type": "end_of_run_stop",
                }
            )

    ms_df = _finalize_machine_state_df(state_rows)
    summary = {
        "n_state_rows": len(ms_df),
        "total_estimated_cups": float(ms_df["estimated_belt_position_cups"].iloc[-1]) if len(ms_df) else 0.0,
        "ef_intervals_df": pd.DataFrame(ef_intervals),
        "stop_intervals_df": pd.DataFrame(stop_intervals),
    }
    return ms_df, summary


def align_machine_state_backward(df: pd.DataFrame, ms_df: pd.DataFrame) -> pd.DataFrame:
    """Align machine operational state to records using backward-only `pd.merge_asof`.

    - Matches strictly within the same `run_id` (`by="run_id"`).
    - Uses `direction="backward"` so `state_event_t_ms <= record.t_ms`.
    - Computes `estimated_belt_position_cups` at `record.t_ms` using only the prior
      piecewise-constant speed: `pos_at_state + belt_speed_cps * (t_ms - state_event_t_ms) / 1000.0`.
    """
    left = df.sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)
    right = (
        ms_df[
            [
                "run_id",
                "t_ms",
                "belt_speed_cps",
                "belt_speed_event_t_ms",
                "encoder_fault_active",
                "encoder_fault_event_t_ms",
                "belt_stopped",
                "machine_state",
                "estimated_belt_position_cups",
            ]
        ]
        .rename(columns={"t_ms": "state_event_t_ms", "estimated_belt_position_cups": "_state_pos_cups"})
        .sort_values(["state_event_t_ms", "run_id"], kind="mergesort")
    )

    aligned = pd.merge_asof(
        left,
        right,
        left_on="t_ms",
        right_on="state_event_t_ms",
        by="run_id",
        direction="backward",
        allow_exact_matches=True,
    )

    # Preserve unknown machine_state if no prior event existed
    aligned["machine_state"] = aligned["machine_state"].fillna("unknown").astype("string")
    aligned["state_event_t_ms"] = aligned["state_event_t_ms"].astype("Int64")

    # Advance estimated cumulative belt position from state_event_t_ms to record t_ms using ONLY prior speed
    dt_s = (aligned["t_ms"].astype("float64") - aligned["state_event_t_ms"].astype("float64")) / 1000.0
    speed = aligned["belt_speed_cps"].astype("float64")
    aligned["estimated_belt_position_cups"] = np.where(
        aligned["_state_pos_cups"].notna() & speed.notna(),
        aligned["_state_pos_cups"] + np.where(speed > 0.0, speed * dt_s, 0.0),
        np.nan,
    )
    aligned = aligned.drop(columns=["_state_pos_cups"])
    return aligned
