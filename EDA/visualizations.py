"""Essential professional visualizations (8 single-chart 300 DPI figures) for Phase 1 EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import EXPECTED_LANES, EXPECTED_OUTLETS, NOMINAL_BELT_SPEED_CPS


# ---------------------------------------------------------------------------
# Unified Semantic Color Palette & Consistent 6-Lane Style Map
# ---------------------------------------------------------------------------
PALETTE = {
    "operational": "#2563EB",
    "normal": "#0D9488",
    "error": "#DC2626",
    "warning": "#D97706",
    "unknown": "#94A3B8",
    "text": "#1E293B",
    "grid": "#E2E8F0",
    "background": "#FFFFFF",
}

LANE_STYLES: dict[int, tuple[str, str]] = {
    1: ("#2563EB", "-"),
    2: ("#0D9488", "--"),
    3: ("#DC2626", "-"),
    4: ("#7C3AED", "-."),
    5: ("#D97706", ":"),
    6: ("#475569", "-"),
}


def configure_plot_style() -> None:
    """Configure consistent publication-grade Matplotlib styling matching Phases 2 and 3."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["background"],
            "axes.facecolor": PALETTE["background"],
            "savefig.facecolor": PALETTE["background"],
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
            "legend.fontsize": 9.2,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["background"],
            "legend.edgecolor": PALETTE["grid"],
        }
    )


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_decision_status_distribution(
    status_res: dict[str, Any], fig_dir: Path
) -> tuple[str, str]:
    """Figure 1: All four decision status categories on an explicit log10 scale with counts and %."""
    st_df = status_res["status_df"]
    rates = status_res["rates"]
    total = rates["total_decisions"]

    color_map = {
        0: PALETTE["normal"],
        1: PALETTE["warning"],
        2: PALETTE["error"],
        3: PALETTE["unknown"],
    }
    labels = [f"{r.Label}\n(status {int(r.Status)})" for r in st_df.itertuples(index=False)]
    counts = [int(r.Count) for r in st_df.itertuples(index=False)]
    pcts = [str(r.Percentage) for r in st_df.itertuples(index=False)]
    colors = [color_map[int(r.Status)] for r in st_df.itertuples(index=False)]

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    y = np.arange(len(labels))
    bars = ax.barh(y, counts, color=colors, height=0.55)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(100, max(counts) * 9.5)

    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            cnt * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,}  ({pct})",
            va="center",
            ha="left",
            fontsize=9.3,
            fontweight="bold",
        )

    ax.set_xlabel("Decision Count (log10 scale — preserves readability of minority categories)")
    ax.set_title(
        f"Decision Status Distribution ({total:,} Total Decisions)\n"
        f"Grading Completion Rate = {rates['grading_completion_rate'] * 100:.2f}% (Not Classification Accuracy)",
        pad=12,
    )
    _style_axes(ax)

    fig.tight_layout()
    fname = "01_decision_status_distribution.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Distribution of all four decision status categories with counts and percentages (grading completion rate is distinct from classification accuracy)."


def plot_grade_family_distribution(
    dec: pd.DataFrame, fig_dir: Path
) -> tuple[str, str]:
    """Figure 2: Distribution of successfully graded fruits across Export, Local, and Reject."""
    graded = dec[dec["status"] == 0]
    n_graded = len(graded)
    families = np.where(
        graded["grade"].str.startswith("Export"),
        "Export",
        np.where(graded["grade"].str.startswith("Local"), "Local", "Reject"),
    )
    vc = pd.Series(families).value_counts().reindex(["Export", "Local", "Reject"], fill_value=0)
    counts = [int(vc[k]) for k in ["Export", "Local", "Reject"]]
    colors = [PALETTE["operational"], PALETTE["normal"], PALETTE["error"]]

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    bars = ax.bar(["Export", "Local", "Reject"], counts, color=colors, width=0.52)
    ymax = max(counts) if counts else 1

    for bar, cnt in zip(bars, counts):
        pct = cnt / n_graded * 100.0 if n_graded else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + ymax * 0.02,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_ylim(0, ymax * 1.22)
    ax.set_ylabel("Graded Fruit Count")
    ax.set_xlabel("Grade Family (Denominator = Successfully Graded Decisions)")
    ax.set_title(f"Grade Family Distribution Across {n_graded:,} Graded Decisions (status = 0)", pad=12)
    _style_axes(ax)

    fig.tight_layout()
    fname = "02_grade_family_distribution.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Distribution of successfully graded fruits across Export, Local, and Reject families (denominator = graded decisions)."


def plot_fruit_diameter_distribution(
    dec: pd.DataFrame, fig_dir: Path
) -> tuple[str, str]:
    """Figure 3: Histogram of measured fruit diameters (mm), excluding structurally missing status=3 rows."""
    measured = dec["diameter_mm"].dropna()
    n_missing = int(dec["diameter_mm"].isna().sum())
    mean_v = float(measured.mean())
    med_v = float(measured.median())
    std_v = float(measured.std())

    fig, ax = plt.subplots(figsize=(9.4, 5.0))
    ax.hist(
        measured,
        bins=52,
        color=PALETTE["operational"],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
        label=f"Measured Fruits (n = {len(measured):,})",
    )
    ax.axvline(mean_v, color=PALETTE["text"], linestyle="--", linewidth=1.6, label=f"Mean = {mean_v:.2f} mm")
    ax.axvline(med_v, color=PALETTE["error"], linestyle=":", linewidth=1.8, label=f"Median = {med_v:.2f} mm")

    ax.set_xlabel("Measured Fruit Diameter (mm)")
    ax.set_ylabel("Fruit Count")
    ax.set_title(
        f"Measured Fruit Diameter Distribution (SD = {std_v:.2f} mm; Range = [{measured.min():.1f}, {measured.max():.1f}] mm)\n"
        f"Excludes {n_missing:,} Structurally Missing Lost-Fruit Records (status = 3); All Valid Extremes Retained",
        pad=12,
    )
    ax.legend(loc="upper right")
    _style_axes(ax)

    fig.tight_layout()
    fname = "03_fruit_diameter_distribution.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Histogram of measured fruit diameters in millimeters with mean and median (excluding structurally missing status = 3 rows)."


def plot_lane_throughput_over_time(
    lane_res: dict[str, Any], event_res: dict[str, Any], fig_dir: Path
) -> tuple[str, str]:
    """Figure 4: Per-lane throughput (fruits/s) in 60-second windows, accounting for partial window duration."""
    w60 = lane_res["win_60s"].copy()
    run_start_ms = int(w60["t_start_ms"].min())
    run_stop_ms = run_start_ms + int(round(lane_res["duration_s"] * 1000.0))

    # Account for actual duration of partial boundary windows
    win_end_ms = np.minimum(w60["t_start_ms"].to_numpy(dtype=np.int64) + 60_000, run_stop_ms)
    actual_dur_s = np.maximum((win_end_ms - w60["t_start_ms"].to_numpy(dtype=np.int64)) / 1000.0, 1e-6)
    w60["actual_fps"] = w60["count"].to_numpy(dtype=np.float64) / actual_dur_s
    # Mask ultra-short boundary sliver (< 15s) to avoid noisy endpoint spike, or keep exact actual_fps if >= 5s
    w60.loc[actual_dur_s < 10.0, "actual_fps"] = np.nan

    low_tp_lanes = set(lane_res["low_tp_intervals"]["Lane"].astype(int).tolist()) if not lane_res["low_tp_intervals"].empty else set()

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    for ln in EXPECTED_LANES:
        sub = w60[w60["lane"] == ln]
        color, ls = LANE_STYLES[ln]
        is_flagged = ln in low_tp_lanes
        ax.plot(
            sub["t_utc"],
            sub["actual_fps"],
            label=f"Lane {ln}" + (" (sustained low-throughput period)" if is_flagged else ""),
            color=color,
            linestyle=ls,
            linewidth=2.0 if is_flagged else 1.25,
            alpha=0.95 if is_flagged else 0.78,
        )

    # Annotate recorded belt-stop interval dynamically from event_res
    ef_df = event_res["ef_intervals_df"]
    if not ef_df.empty:
        s_dt = pd.to_datetime(int(ef_df.iloc[0]["Start t_ms"]), unit="ms", utc=True)
        e_dt = pd.to_datetime(int(ef_df.iloc[0]["End t_ms"]), unit="ms", utc=True)
        dur_s = float(ef_df.iloc[0]["Duration (s)"])
        ax.axvspan(s_dt, e_dt, color=PALETTE["warning"], alpha=0.35)
        ax.axvline(s_dt, color=PALETTE["warning"], linestyle="--", linewidth=1.2, label=f"Recorded Belt Stop ({dur_s:.1f} s)")

    # Dynamically annotate sustained low-throughput intervals if detected
    if not lane_res["low_tp_intervals"].empty:
        seg = lane_res["low_tp_intervals"].iloc[0]
        ax.text(
            0.015,
            0.06,
            f"Observed sustained reduction: Lane {int(seg['Lane'])} averaged {seg['Mean throughput_fps']:.2f} fruits/s "
            f"for {seg['Duration (min)']:.0f} min (cause unconfirmed from telemetry alone).",
            transform=ax.transAxes,
            fontsize=8.6,
            color=PALETTE["text"],
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8FAFC", "edgecolor": PALETTE["grid"]},
        )

    ax.set_ylabel("Throughput (fruits / second)")
    ax.set_xlabel("Time (UTC, 60-Second Windows)")
    ax.set_ylim(2.2, 7.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title("Per-Lane Throughput Over Time (60-Second Windows)", pad=12)
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 0.16))
    _style_axes(ax)

    fig.tight_layout()
    fname = "04_lane_throughput_over_time.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Per-lane throughput (fruits/s) in 60-second windows, accounting for actual window durations and highlighting the recorded belt stop."


def plot_lane_tracking_error_rate_over_time(
    lane_res: dict[str, Any], event_res: dict[str, Any], fig_dir: Path
) -> tuple[str, str]:
    """Figure 5: Per-lane tracking error rate (%) in 60-second windows with consistent lane colors."""
    w60 = lane_res["win_60s"].copy()
    # Exclude partial boundary window (< 10s) and keep zero-decision windows as NaN (undefined)
    run_start_ms = int(w60["t_start_ms"].min())
    run_stop_ms = run_start_ms + int(round(lane_res["duration_s"] * 1000.0))
    win_end_ms = np.minimum(w60["t_start_ms"].to_numpy(dtype=np.int64) + 60_000, run_stop_ms)
    actual_dur_s = (win_end_ms - w60["t_start_ms"].to_numpy(dtype=np.int64)) / 1000.0
    w60.loc[(w60["count"] == 0) | (actual_dur_s < 10.0), "track_err_pct"] = np.nan

    high_te_lanes = set(lane_res["high_te_intervals"]["Lane"].astype(int).tolist()) if not lane_res["high_te_intervals"].empty else set()

    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    for ln in EXPECTED_LANES:
        sub = w60[w60["lane"] == ln]
        color, ls = LANE_STYLES[ln]
        is_flagged = ln in high_te_lanes
        ax.plot(
            sub["t_utc"],
            sub["track_err_pct"],
            label=f"Lane {ln}" + (" (elevated tracking error)" if is_flagged else ""),
            color=color,
            linestyle=ls,
            linewidth=2.0 if is_flagged else 1.15,
            alpha=0.95 if is_flagged else 0.72,
        )

    ef_df = event_res["ef_intervals_df"]
    if not ef_df.empty:
        s_dt = pd.to_datetime(int(ef_df.iloc[0]["Start t_ms"]), unit="ms", utc=True)
        dur_s = float(ef_df.iloc[0]["Duration (s)"])
        ax.axvline(s_dt, color=PALETTE["warning"], linestyle="--", linewidth=1.2, label=f"Recorded Belt Stop ({dur_s:.1f} s)")

    if not lane_res["high_te_intervals"].empty:
        seg = lane_res["high_te_intervals"].iloc[0]
        ax.text(
            0.015,
            0.88,
            f"Observed tracking elevation: Lane {int(seg['Lane'])} averaged {seg['Mean track_err_pct']:.2f}% "
            f"for {seg['Duration (min)']:.0f} min (observable anomaly, not confirmed camera hardware fault).",
            transform=ax.transAxes,
            fontsize=8.6,
            color=PALETTE["text"],
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": "#FECACA"},
        )

    ax.set_ylabel("Tracking Error Rate: (status 2 + status 3) / total (%)")
    ax.set_xlabel("Time (UTC, 60-Second Windows)")
    ax.set_ylim(-0.3, 11.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title("Per-Lane Tracking Error Rate Over Time (60-Second Windows)", pad=12)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.85))
    _style_axes(ax)

    fig.tight_layout()
    fname = "05_lane_tracking_error_rate_over_time.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Per-lane tracking error rate (%) in 60-second windows with zero-decision windows treated as undefined."


def plot_belt_speed_timeline(event_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    """Figure 6: Full 4-hour step-style belt-speed timeline with nominal reference and encoder fault highlight."""
    bs = event_res["bs"].sort_values(["t_ms", "id"]).copy()
    bs["t_utc"] = pd.to_datetime(bs["t_ms"], unit="ms", utc=True)

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    ax.step(
        bs["t_utc"],
        bs["value"],
        where="post",
        color=PALETTE["operational"],
        linewidth=1.35,
        label="Recorded Belt Speed (step-style, piecewise-constant)",
    )
    ax.axhline(
        NOMINAL_BELT_SPEED_CPS,
        color=PALETTE["normal"],
        linestyle="--",
        linewidth=1.3,
        label=f"Nominal Belt Speed ({NOMINAL_BELT_SPEED_CPS:.1f} cups/s)",
    )

    ef_df = event_res["ef_intervals_df"]
    if not ef_df.empty:
        s_dt = pd.to_datetime(int(ef_df.iloc[0]["Start t_ms"]), unit="ms", utc=True)
        e_dt = pd.to_datetime(int(ef_df.iloc[0]["End t_ms"]), unit="ms", utc=True)
        dur_s = float(ef_df.iloc[0]["Duration (s)"])
        ax.axvspan(s_dt, e_dt, color=PALETTE["warning"], alpha=0.35)
        ax.axvline(s_dt, color=PALETTE["warning"], linestyle=":", linewidth=1.4, label=f"Encoder Fault & Stop Interval ({dur_s:.1f} s)")
        ax.annotate(
            f"Coincident encoder_fault & 0.0 cups/s\n({dur_s:.1f} s; temporal association only)",
            xy=(s_dt, 0.2),
            xytext=(s_dt - pd.Timedelta(minutes=85), 2.5),
            arrowprops={"arrowstyle": "->", "color": PALETTE["warning"], "lw": 1.3},
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["warning"],
        )

    ax.set_ylabel("Recorded Belt Speed (cups / second)")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylim(-0.5, 9.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title("Recorded Belt Speed Across the Full 4-Hour Run", pad=12)
    ax.legend(loc="lower left")
    _style_axes(ax)

    fig.tight_layout()
    fname = "06_belt_speed_timeline.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Full 4-hour step-style belt-speed timeline with nominal 8.0 cups/s reference and highlighted encoder fault/stop interval."


def plot_solenoid_utilization_heatmap(sol_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    """Figure 7: Clean 6 x 24 sequential heatmap of requested solenoid ejections (unobserved masked)."""
    grid = sol_res["grid"].astype(float).copy()
    unobs_mask = grid == 0.0
    grid_masked = grid.mask(unobs_mask)

    fig, ax = plt.subplots(figsize=(14.2, 5.0))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#E2E8F0")

    sns.heatmap(
        grid_masked,
        ax=ax,
        cmap=cmap,
        mask=unobs_mask,
        linewidths=0.5,
        linecolor="#CBD5E1",
        cbar_kws={"label": "Requested Ejections (count)", "pad": 0.02},
    )

    for r_i, ln in enumerate(EXPECTED_LANES):
        for c_i, out in enumerate(EXPECTED_OUTLETS):
            if unobs_mask.loc[ln, out]:
                ax.add_patch(plt.Rectangle((c_i, r_i), 1, 1, fill=True, facecolor="#E2E8F0", edgecolor="#CBD5E1", linewidth=0.5))
                ax.text(c_i + 0.5, r_i + 0.5, "N/A", ha="center", va="center", fontsize=7.5, color="#64748B", fontweight="bold")

    ax.set_xlabel("Outlet Number (1–24)   [Gray 'N/A' = Unobserved Solenoids (0 Requested Ejections)]")
    ax.set_ylabel("Lane Number (1–6)")
    ax.set_title(
        "Requested Ejection Counts Across All 144 Configured Solenoids  [solenoid = (lane − 1) × 24 + outlet]\n"
        "Represents Requested Commands Only — Not Confirmed Firings, Failure Rates, or Solenoid Health",
        pad=12,
    )

    fig.tight_layout()
    fname = "07_solenoid_utilization_heatmap.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "6 × 24 heatmap of requested solenoid ejection counts across all 144 configured solenoids, distinguishing unobserved solenoids."


def plot_raw_sensor_hits_by_lane(hit_res: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    """Figure 8: Bar chart of raw lane-end sensor hits per lane with counts and percentages."""
    hl = hit_res["lane_df"]
    total = hit_res["total_hits"]
    med = float(hl["Sensor Hits"].median())
    colors = [PALETTE["warning"] if v > med * 1.5 else PALETTE["operational"] for v in hl["Sensor Hits"]]

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bars = ax.bar(hl["Lane"], hl["Sensor Hits"], color=colors, width=0.58)
    ymax = int(hl["Sensor Hits"].max())

    for bar, r in zip(bars, hl.itertuples(index=False)):
        cnt = int(r._1)  # "Sensor Hits"
        pct = float(r._2)  # "% of Total Hits"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + ymax * 0.02,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

    ax.set_xticks(EXPECTED_LANES)
    ax.set_xticklabels([f"Lane {l}" for l in EXPECTED_LANES])
    ax.set_ylim(0, ymax * 1.22)
    ax.set_ylabel("Raw Lane-End Sensor Hit Count")
    ax.set_xlabel("Lane")
    ax.set_title(
        f"Raw Lane-End Sensor Hits by Lane (Total = {total:,} Unmatched Hits)\n"
        "Includes Expected Retained Fruits (outlet = 0) and Potential Missed Ejections — No Failure Classification Applied",
        pad=12,
    )
    _style_axes(ax)

    fig.tight_layout()
    fname = "08_raw_sensor_hits_by_lane.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Raw lane-end sensor-hit counts and percentages across all six lanes (includes expected retained fruits and potential missed ejections)."


def generate_figures(
    tables: dict[str, pd.DataFrame],
    status_res: dict[str, Any],
    grading_res: dict[str, Any],
    feat_res: dict[str, Any],
    lane_res: dict[str, Any],
    event_res: dict[str, Any],
    sol_res: dict[str, Any],
    hit_res: dict[str, Any],
    fig_dir: Path,
) -> list[tuple[str, str]]:
    """Orchestrate generation of all 8 essential Phase 1 EDA figures."""
    _ = (grading_res, feat_res)  # Detailed grading & feature tables remain in eda_report.md
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    dec = tables["decision"]
    return [
        plot_decision_status_distribution(status_res, fig_dir),
        plot_grade_family_distribution(dec, fig_dir),
        plot_fruit_diameter_distribution(dec, fig_dir),
        plot_lane_throughput_over_time(lane_res, event_res, fig_dir),
        plot_lane_tracking_error_rate_over_time(lane_res, event_res, fig_dir),
        plot_belt_speed_timeline(event_res, fig_dir),
        plot_solenoid_utilization_heatmap(sol_res, fig_dir),
        plot_raw_sensor_hits_by_lane(hit_res, fig_dir),
    ]
