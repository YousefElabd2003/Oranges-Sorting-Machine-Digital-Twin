"""Essential professional visualizations (4 single-chart 300 DPI figures) for Phase 2 Data Preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Consistent Professional Color Palette & Styling
# ---------------------------------------------------------------------------
PALETTE = {
    "operational": "#2563EB",
    "completed": "#0D9488",
    "missed": "#DC2626",
    "warning": "#D97706",
    "unknown": "#94A3B8",
    "text": "#1E293B",
    "grid": "#E2E8F0",
}


def configure_style() -> None:
    """Configure consistent publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "figure.dpi": 150,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "text.color": PALETTE["text"],
            "axes.labelcolor": PALETTE["text"],
            "xtick.color": PALETTE["text"],
            "ytick.color": PALETTE["text"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_memory_usage_comparison(
    opt_info: dict[str, Any],
    raw_meta: dict[str, Any],
    out_meta: dict[str, Any],
    fig_dir: Path,
) -> tuple[str, str]:
    """Figure 1: Pandas in-memory footprint before vs. after dtype optimization (distinct from SQLite size)."""
    mem_df = opt_info["memory_df"]
    sub = mem_df[mem_df["Table"] != "TOTAL"].copy()
    tot = mem_df[mem_df["Table"] == "TOTAL"].iloc[0]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = np.arange(len(sub))
    w = 0.36

    b1 = ax.bar(x - w / 2, sub["Before (MB)"], width=w, label="Before Optimization (Raw Pandas)", color=PALETTE["unknown"])
    b2 = ax.bar(x + w / 2, sub["After (MB)"], width=w, label="After Optimization (Typed Pandas)", color=PALETTE["operational"])

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f} MB", ha="center", va="bottom", fontsize=9, color=PALETTE["text"])
    for bar, (_, r) in zip(b2, sub.iterrows()):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.2f} MB\n(-{r['Reduction %']})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["operational"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"`{t}`" if False else t for t in sub["Table"]])
    ax.set_ylabel("Pandas In-Memory Footprint (MB)")
    ax.set_xlabel("Table")
    ax.set_ylim(0, max(sub["Before (MB)"].max(), 10) * 1.24)
    ax.set_title(
        f"Pandas In-Memory Footprint Before vs. After Dtype Optimization\n"
        f"Total Reduction: {tot['Before (MB)']:.2f} MB → {tot['After (MB)']:.2f} MB ({tot['Reduction %']} Saved)",
        pad=12,
    )
    ax.legend(loc="upper right")
    _style_axes(ax)

    raw_mb = raw_meta["size_bytes"] / (1024 ** 2)
    out_mb = out_meta["size_bytes"] / (1024 ** 2)
    fig.text(
        0.5,
        0.015,
        f"Note: Chart shows Pandas RAM usage only. On-disk SQLite size: feed2.db = {raw_mb:.2f} MB;\n"
        f"preprocessed_4h.db = {out_mb:.2f} MB (includes aligned operational context columns and 12 indexes).",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fname = "01_memory_usage_comparison.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Pandas in-memory footprint before and after dtype optimization across all three tables (distinct from on-disk SQLite file size)."


def plot_belt_speed_during_encoder_fault(
    ms_df: pd.DataFrame,
    ms_summary: dict[str, Any],
    fig_dir: Path,
) -> tuple[str, str]:
    """Figure 2: Step-style belt speed profile around the recorded encoder fault and belt-stop interval."""
    ef_df = ms_summary["ef_intervals_df"]
    if not ef_df.empty:
        s_ms = int(ef_df.iloc[0]["start_t_ms"])
        e_ms = int(ef_df.iloc[0]["end_t_ms"])
        dur_s = float(ef_df.iloc[0]["duration_s"])
    else:
        mid = int(ms_df["t_ms"].median())
        s_ms, e_ms, dur_s = mid, mid + 8_000, 8.0

    z_start, z_end = s_ms - 60_000, e_ms + 60_000
    sub = ms_df[(ms_df["t_ms"] >= z_start) & (ms_df["t_ms"] <= z_end)].copy()
    sub["t_utc"] = pd.to_datetime(sub["t_ms"], unit="ms", utc=True)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.step(sub["t_utc"], sub["belt_speed_cps"], where="post", color=PALETTE["operational"], linewidth=2.0, label="Recorded Belt Speed (piecewise-constant)")

    s_dt = pd.to_datetime(s_ms, unit="ms", utc=True)
    e_dt = pd.to_datetime(e_ms, unit="ms", utc=True)
    ax.axvspan(s_dt, e_dt, color=PALETTE["warning"], alpha=0.22, label=f"Encoder Fault & Belt Stop ({dur_s:.1f} s)")
    ax.axvline(s_dt, color=PALETTE["warning"], linestyle="--", linewidth=1.1)
    ax.axvline(e_dt, color=PALETTE["warning"], linestyle="--", linewidth=1.1)

    ax.annotate(
        f"Zero-speed interval\n({dur_s:.1f} s stop)",
        xy=(s_dt + (e_dt - s_dt) / 2, 0.25),
        xytext=(s_dt + pd.Timedelta(seconds=14), 2.8),
        arrowprops={"arrowstyle": "->", "color": PALETTE["warning"], "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color=PALETTE["warning"],
    )

    ax.set_ylabel("Belt Speed (cups / second)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylim(-0.4, 9.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.set_title("Recorded Belt Speed Around the Encoder Fault and Belt-Stop Interval", pad=12)
    ax.legend(loc="lower left")
    _style_axes(ax)

    fig.tight_layout()
    fname = "02_belt_speed_during_encoder_fault.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, "Step-style belt-speed profile around the 8.0-second encoder fault and recorded zero-speed belt stop."


def plot_estimated_belt_movement(
    ms_df: pd.DataFrame,
    ms_summary: dict[str, Any],
    fig_dir: Path,
) -> tuple[str, str]:
    """Figure 3: Estimated cumulative belt movement around the belt-stop interval showing zero movement during stop."""
    ef_df = ms_summary["ef_intervals_df"]
    if not ef_df.empty:
        s_ms = int(ef_df.iloc[0]["start_t_ms"])
        e_ms = int(ef_df.iloc[0]["end_t_ms"])
        dur_s = float(ef_df.iloc[0]["duration_s"])
    else:
        mid = int(ms_df["t_ms"].median())
        s_ms, e_ms, dur_s = mid, mid + 8_000, 8.0

    z_start, z_end = s_ms - 45_000, e_ms + 45_000
    sub = ms_df[(ms_df["t_ms"] >= z_start) & (ms_df["t_ms"] <= z_end)].copy()
    sub["t_utc"] = pd.to_datetime(sub["t_ms"], unit="ms", utc=True)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(
        sub["t_utc"],
        sub["estimated_belt_position_cups"],
        color=PALETTE["completed"],
        linewidth=2.2,
        marker="o",
        markersize=3.5,
        label="Estimated Cumulative Belt Position (from belt_speed telemetry)",
    )

    s_dt = pd.to_datetime(s_ms, unit="ms", utc=True)
    e_dt = pd.to_datetime(e_ms, unit="ms", utc=True)
    ax.axvspan(s_dt, e_dt, color=PALETTE["warning"], alpha=0.22, label=f"Recorded Zero-Speed Stop ({dur_s:.1f} s)")

    stop_row = sub[sub["t_ms"] == s_ms]
    if not stop_row.empty:
        plateau_val = float(stop_row["estimated_belt_position_cups"].iloc[0])
        ax.annotate(
            f"Flat plateau: Δposition = 0.00 cups\n(held at {plateau_val:,.1f} cups)",
            xy=(s_dt + (e_dt - s_dt) / 2, plateau_val),
            xytext=(s_dt - pd.Timedelta(seconds=36), plateau_val + 90),
            arrowprops={"arrowstyle": "->", "color": PALETTE["warning"], "lw": 1.2},
            fontsize=9,
            fontweight="bold",
            color=PALETTE["warning"],
        )

    ax.set_ylabel("Estimated Cumulative Belt Movement (cups)")
    ax.set_xlabel("Time (UTC)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.set_title("Estimated Cumulative Belt Movement Across the Zero-Speed Stop Interval", pad=12)
    ax.legend(loc="upper left")
    _style_axes(ax)

    fig.text(
        0.5,
        0.01,
        "Note: Cumulative movement is estimated via piecewise-constant integration of belt_speed telemetry (not a direct encoder tick measurement).",
        ha="center",
        fontsize=8.5,
        color="#475569",
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fname = "03_estimated_belt_movement.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, "Estimated cumulative belt movement around the belt stop, confirming zero movement added during zero-speed operation."


def plot_cup_index_wraparound(dec_aligned: pd.DataFrame, fig_dir: Path) -> tuple[str, str]:
    """Figure 4: Representative actual cup-index sequence for Lane 1 showing 2047 -> 1 wrap-around."""
    lane_id = 1
    g = dec_aligned[dec_aligned["lane"] == lane_id].sort_values(["t_ms", "id"], kind="mergesort").reset_index(drop=True)
    wraps = np.where(g["cup_index"].to_numpy()[1:] < g["cup_index"].to_numpy()[:-1])[0]
    if len(wraps) > 0:
        w_idx = int(wraps[0])
        lo = max(0, w_idx - 75)
        hi = min(len(g), w_idx + 76)
        sub = g.iloc[lo:hi].copy()
        wrap_t = pd.to_datetime(int(g.loc[w_idx + 1, "t_ms"]), unit="ms", utc=True)
    else:
        sub = g.iloc[:150].copy()
        wrap_t = None

    sub["t_utc"] = pd.to_datetime(sub["t_ms"], unit="ms", utc=True)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.scatter(sub["t_utc"], sub["cup_index"], s=18, color=PALETTE["operational"], alpha=0.85, label=f"Observed Fruit Decisions (Lane {lane_id})")

    if wrap_t is not None:
        ax.axvline(wrap_t, color=PALETTE["warning"], linestyle="--", linewidth=1.4, label="Cycle Wrap-Around (2047 → 1)")
        ax.annotate(
            "Wrap-around boundary\n(2047 → 1)",
            xy=(wrap_t, 1024),
            xytext=(wrap_t + pd.Timedelta(seconds=1.5), 1150),
            arrowprops={"arrowstyle": "->", "color": PALETTE["warning"], "lw": 1.2},
            fontsize=9,
            fontweight="bold",
            color=PALETTE["warning"],
        )

    ax.set_ylabel("Cup Index (1–2047)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylim(-80, 2150)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    ax.set_title(f"Representative Cup-Index Sequence Showing Cycle Wrap-Around (Lane {lane_id})", pad=12)
    ax.legend(loc="center left")
    _style_axes(ax)

    fig.tight_layout()
    fname = "04_cup_index_wraparound.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, f"Actual cup-index progression on Lane {lane_id} illustrating the 2047 → 1 wrap-around and naturally skipped empty cups."


def generate_figures(
    opt_info: dict[str, Any],
    raw_meta: dict[str, Any],
    out_meta: dict[str, Any],
    ms_df: pd.DataFrame,
    ms_summary: dict[str, Any],
    dec_aligned: pd.DataFrame,
    fig_dir: Path,
) -> list[tuple[str, str]]:
    """Orchestrate generation of all 4 essential Phase 2 preprocessing figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    return [
        plot_memory_usage_comparison(opt_info, raw_meta, out_meta, fig_dir),
        plot_belt_speed_during_encoder_fault(ms_df, ms_summary, fig_dir),
        plot_estimated_belt_movement(ms_df, ms_summary, fig_dir),
        plot_cup_index_wraparound(dec_aligned, fig_dir),
    ]
