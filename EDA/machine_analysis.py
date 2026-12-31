"""Lane performance, machine event, requested solenoid utilization, and raw sensor-hit analyses."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from config import EXPECTED_LANES, EXPECTED_OUTLETS, EXPECTED_SOLENOIDS
from utils import ms_to_utc_str


def analyze_lane_performance(dec: pd.DataFrame, evt: pd.DataFrame) -> dict[str, Any]:
    """Analyze per-lane throughput, tracking errors, and 30s/60s temporal windows."""
    run_start_ms = int(evt["t_ms"].min())
    run_stop_ms = int(evt["t_ms"].max())
    duration_s = (run_stop_ms - run_start_ms) / 1000.0
    duration_min = duration_s / 60.0

    # Per-lane summary
    lane_rows = []
    for ln in EXPECTED_LANES:
        g = dec[dec["lane"] == ln]
        tot = len(g)
        c0 = int((g["status"] == 0).sum())
        c1 = int((g["status"] == 1).sum())
        c2 = int((g["status"] == 2).sum())
        c3 = int((g["status"] == 3).sum())
        lane_rows.append(
            {
                "Lane": ln,
                "Total Fruits": tot,
                "Fruits/sec": round(tot / duration_s, 3),
                "Fruits/min": round(tot / duration_min, 2),
                "Grading Completion %": round(c0 / tot * 100, 3),
                "No-Grade %": round(c1 / tot * 100, 3),
                "Seen-Too-Few %": round(c2 / tot * 100, 3),
                "Lost %": round(c3 / tot * 100, 3),
                "Tracking Error %": round((c2 + c3) / tot * 100, 3),
            }
        )
    lane_perf_df = pd.DataFrame(lane_rows)

    # Helper for windowed time series (30s and 60s)
    def build_window_df(win_s: int) -> pd.DataFrame:
        win_ms = win_s * 1000
        tmp = dec[["t_ms", "lane", "status"]].copy()
        tmp["win_idx"] = (tmp["t_ms"] - run_start_ms) // win_ms
        tmp["is_track_err"] = tmp["status"].isin([2, 3]).astype(int)
        tmp["is_seen_few"] = (tmp["status"] == 2).astype(int)
        tmp["is_lost"] = (tmp["status"] == 3).astype(int)
        agg = (
            tmp.groupby(["win_idx", "lane"])
            .agg(
                count=("status", "size"),
                track_err=("is_track_err", "sum"),
                seen_few=("is_seen_few", "sum"),
                lost=("is_lost", "sum"),
            )
            .reset_index()
        )
        # Reindex to include empty windows
        max_win = int((run_stop_ms - run_start_ms) // win_ms)
        full_idx = pd.MultiIndex.from_product([range(max_win + 1), EXPECTED_LANES], names=["win_idx", "lane"])
        agg = agg.set_index(["win_idx", "lane"]).reindex(full_idx, fill_value=0).reset_index()
        agg["t_start_ms"] = run_start_ms + agg["win_idx"] * win_ms
        agg["t_utc"] = pd.to_datetime(agg["t_start_ms"], unit="ms", utc=True)
        agg["elapsed_min"] = agg["win_idx"] * win_s / 60.0
        agg["throughput_fps"] = agg["count"] / float(win_s)
        agg["throughput_fpm"] = agg["count"] * (60.0 / float(win_s))
        agg["track_err_pct"] = np.where(agg["count"] > 0, agg["track_err"] / agg["count"] * 100.0, np.nan)
        return agg

    win_30s = build_window_df(30)
    win_60s = build_window_df(60)

    # Exclude final partial boundary window (< full width) when detecting anomalies
    full_60s = win_60s[win_60s["win_idx"] < win_60s["win_idx"].max()].copy()
    full_30s = win_30s[win_30s["win_idx"] < win_30s["win_idx"].max()].copy()

    # Detect abnormal periods per lane (60s windows):
    # - Elevated tracking error (> 3.0% in a 60s window)
    # - Low throughput / starvation (< 5.0 fruits/s in a 60s window)
    high_te_60 = full_60s[full_60s["track_err_pct"] > 3.0]
    low_tp_60 = full_60s[full_60s["throughput_fps"] < 5.0]

    def summarize_intervals(sub: pd.DataFrame, metric_col: str, win_s: int) -> pd.DataFrame:
        rows = []
        for ln, grp in sub.groupby("lane"):
            grp = grp.sort_values("win_idx")
            if grp.empty:
                continue
            # Merge contiguous windows (gap <= 1)
            splits = (grp["win_idx"].diff() > 1).cumsum()
            for _, seg in grp.groupby(splits):
                start_ms = int(seg["t_start_ms"].iloc[0])
                end_ms = int(seg["t_start_ms"].iloc[-1]) + win_s * 1000
                rows.append(
                    {
                        "Lane": int(ln),
                        "Start (UTC)": ms_to_utc_str(start_ms),
                        "End (UTC)": ms_to_utc_str(end_ms),
                        "Duration (min)": round((end_ms - start_ms) / 60000.0, 2),
                        "Windows": len(seg),
                        f"Mean {metric_col}": round(float(seg[metric_col].mean()), 2),
                        f"Peak/Min {metric_col}": round(
                            float(seg[metric_col].max() if "err" in metric_col else seg[metric_col].min()), 2
                        ),
                    }
                )
        return pd.DataFrame(rows)

    high_te_intervals = summarize_intervals(high_te_60, "track_err_pct", 60)
    low_tp_intervals = summarize_intervals(low_tp_60, "throughput_fps", 60)

    # Also summarize 30s window stats for precision check
    te_30_summary = (
        full_30s.groupby("lane")["track_err_pct"]
        .agg(["mean", "median", "max", lambda s: (s > 3.0).sum()])
        .reset_index()
    )
    te_30_summary.columns = ["Lane", "30s Mean Track Err %", "30s Median Track Err %", "30s Max Track Err %", "30s Windows >3%"]

    tp_30_summary = (
        full_30s.groupby("lane")["throughput_fps"]
        .agg(["mean", "median", "min", "max", lambda s: (s < 5.0).sum()])
        .reset_index()
    )
    tp_30_summary.columns = ["Lane", "30s Mean fps", "30s Median fps", "30s Min fps", "30s Max fps", "30s Windows <5 fps"]

    return {
        "duration_s": duration_s,
        "lane_perf_df": lane_perf_df,
        "win_30s": win_30s,
        "win_60s": win_60s,
        "high_te_intervals": high_te_intervals,
        "low_tp_intervals": low_tp_intervals,
        "te_30_summary": te_30_summary,
        "tp_30_summary": tp_30_summary,
    }


def analyze_events(evt: pd.DataFrame, dec: pd.DataFrame) -> dict[str, Any]:
    """Analyze machine events, belt speed, encoder faults, machine stops, and PLC counters."""
    kind_counts = evt["kind"].value_counts().reset_index()
    kind_counts.columns = ["Event Kind", "Count"]

    bs = evt[evt["kind"] == "belt_speed"].sort_values("t_ms").copy()
    bs_nonzero = bs[bs["value"] > 0]
    bs_stats = {
        "count_all": len(bs),
        "mean_all": float(bs["value"].mean()),
        "std_all": float(bs["value"].std()),
        "min_all": float(bs["value"].min()),
        "max_all": float(bs["value"].max()),
        "count_running": len(bs_nonzero),
        "mean_running": float(bs_nonzero["value"].mean()),
        "std_running": float(bs_nonzero["value"].std()),
        "min_running": float(bs_nonzero["value"].min()),
        "max_running": float(bs_nonzero["value"].max()),
        "sampling_interval_median_s": float(bs["t_ms"].diff().dropna().median() / 1000.0),
    }

    # Encoder fault intervals
    ef = evt[evt["kind"] == "encoder_fault"].sort_values("t_ms").copy()
    ef_intervals = []
    open_start = None
    for _, r in ef.iterrows():
        if r["value"] == 1:
            open_start = int(r["t_ms"])
        elif r["value"] == 0 and open_start is not None:
            end_ms = int(r["t_ms"])
            ef_intervals.append(
                {
                    "Start (UTC)": ms_to_utc_str(open_start),
                    "End (UTC)": ms_to_utc_str(end_ms),
                    "Start t_ms": open_start,
                    "End t_ms": end_ms,
                    "Duration (s)": round((end_ms - open_start) / 1000.0, 3),
                }
            )
            open_start = None
    ef_intervals_df = pd.DataFrame(ef_intervals)

    # Machine stops (belt_speed == 0)
    stops = []
    bs_reset = bs.reset_index(drop=True)
    for i, r in bs_reset[bs_reset["value"] == 0].iterrows():
        t_start = int(r["t_ms"])
        if i + 1 < len(bs_reset):
            t_next = int(bs_reset.loc[i + 1, "t_ms"])
            dur_s = (t_next - t_start) / 1000.0
            note = "Mid-run stop (resumed at next belt_speed > 0)"
        else:
            t_next = t_start
            dur_s = 0.0
            note = "End-of-run stop (coincident with run_stop)"
        stops.append(
            {
                "Stop Start (UTC)": ms_to_utc_str(t_start),
                "Next Speed Event (UTC)": ms_to_utc_str(t_next),
                "Duration (s)": round(dur_s, 3),
                "Context": note,
            }
        )
    stops_df = pd.DataFrame(stops)

    # PLC counters JSON
    plc_rows = evt[evt["kind"] == "plc_counters"]
    plc_parsed = []
    for _, r in plc_rows.iterrows():
        data = json.loads(r["text"]) if pd.notna(r["text"]) else {}
        plc_parsed.append({"t_ms": int(r["t_ms"]), "Timestamp (UTC)": ms_to_utc_str(int(r["t_ms"])), **data})

    # Temporal relationship around encoder fault (decisions during and +-30s around each fault)
    ef_throughput_checks = []
    for seg in ef_intervals:
        s_ms, e_ms = seg["Start t_ms"], seg["End t_ms"]
        n_before = int(((dec["t_ms"] >= s_ms - 30_000) & (dec["t_ms"] < s_ms)).sum())
        n_during = int(((dec["t_ms"] >= s_ms) & (dec["t_ms"] < e_ms)).sum())
        n_after = int(((dec["t_ms"] >= e_ms) & (dec["t_ms"] < e_ms + 30_000)).sum())
        # Also check largest gap in decision timestamps around the fault
        near = dec[(dec["t_ms"] >= s_ms - 5_000) & (dec["t_ms"] <= e_ms + 5_000)].sort_values("t_ms")
        max_gap_s = float(near["t_ms"].diff().max() / 1000.0) if len(near) > 1 else 0.0
        ef_throughput_checks.append(
            {
                "Fault Window": f"{seg['Start (UTC)']} → {seg['End (UTC)']}",
                "Decisions 30s Before (fps)": round(n_before / 30.0, 2),
                "Decisions During Fault": n_during,
                "Decisions 30s After (fps)": round(n_after / 30.0, 2),
                "Max Decision Gap (s)": round(max_gap_s, 3),
            }
        )

    return {
        "kind_counts": kind_counts,
        "bs": bs,
        "bs_stats": bs_stats,
        "ef_intervals_df": ef_intervals_df,
        "stops_df": stops_df,
        "plc_parsed": plc_parsed,
        "ef_throughput_df": pd.DataFrame(ef_throughput_checks),
        "non_bs_events": evt[evt["kind"] != "belt_speed"].copy(),
    }


def analyze_solenoids(dec: pd.DataFrame, evt: pd.DataFrame) -> dict[str, Any]:
    """Analyze requested solenoid activations across all 144 solenoids."""
    ejected = dec[dec["solenoid"].notna()].copy()
    ejected["solenoid_int"] = ejected["solenoid"].astype(int)

    sol_counts = ejected["solenoid_int"].value_counts().reindex(EXPECTED_SOLENOIDS, fill_value=0)
    active_sols = [s for s in EXPECTED_SOLENOIDS if int(sol_counts[s]) > 0]
    unobserved_sols = [s for s in EXPECTED_SOLENOIDS if int(sol_counts[s]) == 0]

    # Matrix: 6 lanes x 24 outlets
    grid = pd.DataFrame(0, index=EXPECTED_LANES, columns=EXPECTED_OUTLETS, dtype=int)
    for s_id, cnt in sol_counts.items():
        ln = (s_id - 1) // 24 + 1
        out = (s_id - 1) % 24 + 1
        grid.loc[ln, out] = int(cnt)

    lane_totals = grid.sum(axis=1).reset_index()
    lane_totals.columns = ["Lane", "Requested Ejections"]
    lane_totals["% of Total"] = (lane_totals["Requested Ejections"] / lane_totals["Requested Ejections"].sum() * 100).round(2)

    outlet_totals = grid.sum(axis=0).reset_index()
    outlet_totals.columns = ["Outlet", "Requested Ejections"]
    outlet_totals["% of Total"] = (outlet_totals["Requested Ejections"] / outlet_totals["Requested Ejections"].sum() * 100).round(2)

    active_series = sol_counts[sol_counts > 0]
    util_stats = {
        "total_requested_ejections": int(len(ejected)),
        "active_count": len(active_sols),
        "unobserved_count": len(unobserved_sols),
        "unobserved_solenoids": unobserved_sols,
        "active_mean": float(active_series.mean()),
        "active_std": float(active_series.std()),
        "active_min": int(active_series.min()),
        "active_median": float(active_series.median()),
        "active_max": int(active_series.max()),
        "top5_solenoids": sol_counts.sort_values(ascending=False).head(5).to_dict(),
        "bottom5_active_solenoids": active_series.sort_values(ascending=True).head(5).to_dict(),
    }

    # Requested ejections over time (5-minute bins)
    t0 = int(evt["t_ms"].min())
    ejected["bin_5m"] = ((ejected["t_ms"] - t0) // (5 * 60 * 1000)) * 5
    sol_time = ejected.groupby(["bin_5m", "lane"]).size().unstack(fill_value=0)

    return {
        "sol_counts": sol_counts,
        "grid": grid,
        "lane_totals": lane_totals,
        "outlet_totals": outlet_totals,
        "util_stats": util_stats,
        "sol_time": sol_time,
    }


def analyze_sensor_hits(hit: pd.DataFrame, evt: pd.DataFrame) -> dict[str, Any]:
    """Analyze raw lane-end sensor_hit records without matching to decisions."""
    run_start_ms = int(evt["t_ms"].min())
    run_stop_ms = int(evt["t_ms"].max())
    duration_s = (run_stop_ms - run_start_ms) / 1000.0
    duration_min = duration_s / 60.0

    total_hits = len(hit)
    lane_counts = hit["lane"].value_counts().reindex(EXPECTED_LANES, fill_value=0)
    lane_df = pd.DataFrame(
        {
            "Lane": EXPECTED_LANES,
            "Sensor Hits": [int(lane_counts[ln]) for ln in EXPECTED_LANES],
            "% of Total Hits": [round(int(lane_counts[ln]) / total_hits * 100, 2) for ln in EXPECTED_LANES],
            "Hits/min": [round(int(lane_counts[ln]) / duration_min, 2) for ln in EXPECTED_LANES],
            "Hits/sec": [round(int(lane_counts[ln]) / duration_s, 4) for ln in EXPECTED_LANES],
        }
    )

    # Temporal (5-minute bins per lane)
    tmp = hit.copy()
    tmp["bin_5m"] = ((tmp["t_ms"] - run_start_ms) // (5 * 60 * 1000)) * 5
    hit_time_5m = tmp.groupby(["bin_5m", "lane"]).size().unstack(fill_value=0).reindex(columns=EXPECTED_LANES, fill_value=0)

    # Cup index distribution
    cup_counts = hit["cup_index"].value_counts()
    cup_stats = {
        "unique_cups": int(hit["cup_index"].nunique()),
        "min_cup": int(hit["cup_index"].min()),
        "max_cup": int(hit["cup_index"].max()),
        "mean_hits_per_cup": float(cup_counts.mean()),
        "std_hits_per_cup": float(cup_counts.std()),
        "min_hits_per_cup": int(cup_counts.min()),
        "max_hits_per_cup": int(cup_counts.max()),
    }

    # Duplicate & timestamp consistency
    exact_dups = int(hit.duplicated(subset=["t_ms", "lane", "cup_index"]).sum())
    same_ts_same_lane = int(hit.duplicated(subset=["t_ms", "lane"]).sum())
    same_ts_cross_lane = int(hit.duplicated(subset=["t_ms"]).sum())
    within_lane_mono = {
        int(ln): bool(grp["t_ms"].is_monotonic_increasing) for ln, grp in hit.groupby("lane", sort=True)
    }

    return {
        "total_hits": total_hits,
        "overall_hits_per_min": total_hits / duration_min,
        "overall_hits_per_sec": total_hits / duration_s,
        "first_hit_offset_s": (int(hit["t_ms"].min()) - run_start_ms) / 1000.0,
        "lane_df": lane_df,
        "hit_time_5m": hit_time_5m,
        "cup_stats": cup_stats,
        "exact_dups": exact_dups,
        "same_ts_same_lane": same_ts_same_lane,
        "same_ts_cross_lane": same_ts_cross_lane,
        "global_monotonic": bool(hit["t_ms"].is_monotonic_increasing),
        "within_lane_mono": within_lane_mono,
    }
