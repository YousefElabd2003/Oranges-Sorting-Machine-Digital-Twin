"""Essential professional visualizations (7 single-chart 300 DPI figures) for Phase 3 Fault Labeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import FaultLabelingConfig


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


def _wilson_ci_95(k: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 95% Wilson score confidence interval bounds (in percentage points) for binomial proportions."""
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n)) / denom
    low = np.clip((center - half) * 100.0, 0.0, 100.0)
    high = np.clip((center + half) * 100.0, 0.0, 100.0)
    return low, high


def plot_sensor_hit_classification(matches_df: pd.DataFrame, fig_dir: Path) -> tuple[str, str]:
    """Figure 1: Sensor-hit classification counts and percentages across all 4 categories."""
    total = len(matches_df)
    vc = matches_df["match_status"].value_counts()
    categories = [
        ("Expected Sensor Hit\n(outlet = 0)", int(vc.get("expected_sensor_hit", 0)), PALETTE["operational"]),
        ("Observed Missed Ejection\n(outlet > 0)", int(vc.get("observed_missed_ejection", 0)), PALETTE["missed"]),
        ("Unmatched Sensor Hit", int(vc.get("unmatched_sensor_hit", 0)), PALETTE["unknown"]),
        ("Ambiguous Sensor Hit", int(vc.get("ambiguous_sensor_hit", 0)), PALETTE["warning"]),
    ]

    labels = [c[0] for c in categories]
    counts = [c[1] for c in categories]
    colors = [c[2] for c in categories]

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    bars = ax.bar(labels, counts, color=colors, width=0.55)
    ymax = max(counts) if counts else 1
    for bar, cnt in zip(bars, counts):
        pct = (cnt / total * 100.0) if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + ymax * 0.02,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )

    ax.set_ylim(0, ymax * 1.22)
    ax.set_ylabel("Lane-End Sensor Hit Count")
    ax.set_title(f"Lane-End Sensor-Hit Classification (Total Hits = {total:,})", pad=12)
    _style_axes(ax)

    fig.tight_layout()
    fname = "01_sensor_hit_classification.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, "Classification of all 24,449 lane-end sensor hits into expected hits, observed missed ejections, unmatched, and ambiguous categories."


def plot_travel_distance_distribution(
    matches_df: pd.DataFrame, cfg: FaultLabelingConfig, fig_dir: Path
) -> tuple[str, str]:
    """Figure 2: Distribution of valid decision-to-sensor travel distances with expected distance and tolerance."""
    matched = matches_df[matches_df["match_status"].isin(["expected_sensor_hit", "observed_missed_ejection"])]
    dist = matched["travel_distance_cups"]
    exp_d = cfg.expected_decision_to_sensor_cups
    lo = cfg.min_plausible_distance_cups
    hi = cfg.max_plausible_distance_cups

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.axvspan(lo, hi, color=PALETTE["completed"], alpha=0.10, label=f"Plausible Window [{lo:.1f}, {hi:.1f}] cups (±{cfg.distance_tolerance_cups:.1f})")
    ax.hist(dist, bins=55, color=PALETTE["operational"], alpha=0.88, edgecolor="white", linewidth=0.4, label=f"Matched Sensor Hits (n = {len(dist):,})")
    ax.axvline(exp_d, color=PALETTE["text"], linestyle="--", linewidth=1.6, label=f"Documented Expected Distance ({exp_d:.1f} cups)")
    ax.axvline(lo, color=PALETTE["warning"], linestyle=":", linewidth=1.5)
    ax.axvline(hi, color=PALETTE["warning"], linestyle=":", linewidth=1.5)

    ax.set_xlim(lo - 0.6, hi + 0.6)
    ax.set_xlabel("Estimated Decision-to-Sensor Travel Distance (cups)")
    ax.set_ylabel("Matched Sensor Hit Count")
    ax.set_title(
        f"Valid Decision-to-Sensor Travel Distance Distribution\n"
        f"Observed Range: [{dist.min():.2f}, {dist.max():.2f}] cups  |  Median: {dist.median():.2f} cups",
        pad=12,
    )
    ax.legend(loc="upper left")
    _style_axes(ax)

    fig.tight_layout()
    fname = "02_travel_distance_distribution.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, "Distribution of estimated decision-to-sensor travel distances for all valid matched hits relative to the 106-cup expectation and ±4.0-cup tolerance."


def plot_ejection_outcome_distribution(stats: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    """Figure 3: Positive, negative, and unknown ejection outcomes on an honest log scale with direct annotations."""
    ov = stats["overall"]
    tot = ov["total_ejection_requests"]
    items = [
        ("No Observed Miss\n(Label 0)", ov["no_observed_misses"], PALETTE["completed"]),
        ("Observed Missed Ejection\n(Label 1)", ov["observed_missed_ejections"], PALETTE["missed"]),
        ("Unknown / Right-Censored\n(Label NULL)", ov["unknown_outcomes"], PALETTE["unknown"]),
    ]

    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    colors = [x[2] for x in items]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y = np.arange(len(items))
    bars = ax.barh(y, vals, color=colors, height=0.52)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(100, max(vals) * 9.0)

    for bar, v in zip(bars, vals):
        pct = v / tot * 100.0
        ax.text(
            v * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{v:,}  ({pct:.3f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_xlabel("Ejection Request Count (log10 scale — used to display all classes clearly)")
    ax.set_title(
        f"Ejection Outcome Label Distribution ({tot:,} Requests, outlet > 0)\n"
        f"Observed Missed-Ejection Rate (Completed Only) = {ov['overall_missed_ejection_rate'] * 100:.4f}%",
        pad=12,
    )
    _style_axes(ax)

    fig.tight_layout()
    fname = "03_ejection_outcome_distribution.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Distribution of positive (1), negative (0), and unknown/right-censored (NULL) ejection outcomes on a clearly labeled log10 scale."


def plot_outcome_availability_delay(labels_df: pd.DataFrame, fig_dir: Path) -> tuple[str, str]:
    """Figure 4: Distribution of observation availability delays distinguishing label 1 vs. label 0."""
    comp = labels_df[labels_df["observation_complete"] == 1]
    pos_d = comp.loc[comp["ejection_failure_label"] == 1, "observation_delay_s"]
    neg_d = comp.loc[comp["ejection_failure_label"] == 0, "observation_delay_s"]

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    bins = np.linspace(float(comp["observation_delay_s"].min()) - 0.1, float(comp["observation_delay_s"].max()) + 0.1, 60)
    ax.hist(neg_d, bins=bins, color=PALETTE["completed"], alpha=0.65, label=f"No Observed Miss — Label 0 (median = {neg_d.median():.2f} s)")
    ax.hist(pos_d, bins=bins, color=PALETTE["missed"], alpha=0.78, label=f"Observed Missed Ejection — Label 1 (median = {pos_d.median():.2f} s)")
    ax.set_yscale("log")

    ax.set_xlabel("Outcome Availability Delay: observable_t_ms − decision_t_ms (seconds)")
    ax.set_ylabel("Completed Outcomes (log10 scale)")
    ax.set_title(
        "Outcome Availability Delay Distribution\n"
        "(Normal Operation ~13–14 s; Belt-Stop Cluster ~21–22 s)",
        pad=12,
    )
    ax.legend(loc="upper right")
    _style_axes(ax)

    fig.tight_layout()
    fname = "04_outcome_availability_delay.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, "Outcome availability delay distribution distinguishing observed misses (label 1) and completed negative outcomes (label 0), including the belt-stop delay cluster."


def plot_solenoid_failure_heatmap(
    stats: dict[str, Any], cfg: FaultLabelingConfig, fig_dir: Path
) -> tuple[str, str]:
    """Figure 5: Professional 6 x 24 heatmap of observed missed-ejection rates distinguishing unobserved vs. 0%."""
    grid = stats["sol_rate_grid"]
    fig, ax = plt.subplots(figsize=(14.5, 5.2))
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#E2E8F0")

    annot = grid.map(lambda v: "" if pd.isna(v) else (f"{v:.1f}" if v >= 1.0 else ("0" if v == 0.0 else "<1")))
    sns.heatmap(
        grid,
        ax=ax,
        cmap=cmap,
        mask=grid.isna(),
        vmin=0.0,
        vmax=100.0,
        annot=annot,
        fmt="",
        annot_kws={"fontsize": 7.8},
        linewidths=0.5,
        linecolor="#CBD5E1",
        cbar_kws={"label": "Observed Missed-Ejection Rate (%)", "pad": 0.02},
    )

    for r_i, ln in enumerate(cfg.machine.lanes):
        for c_i, out in enumerate(cfg.machine.outlets):
            if pd.isna(grid.loc[ln, out]):
                ax.add_patch(plt.Rectangle((c_i, r_i), 1, 1, fill=True, facecolor="#E2E8F0", edgecolor="#CBD5E1", linewidth=0.5))
                ax.text(c_i + 0.5, r_i + 0.5, "N/A", ha="center", va="center", fontsize=7.0, color="#64748B", fontweight="bold")

    ax.set_xlabel("Outlet Number (1–24)   [Gray 'N/A' = Unobserved Solenoids; '0' = Active with 0 Observed Misses]")
    ax.set_ylabel("Lane Number (1–6)")
    ax.set_title("Observed Missed-Ejection Rate (%) Across All 144 Configured Solenoids", pad=12)

    fig.tight_layout()
    fname = "05_solenoid_failure_heatmap.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, "6 × 24 solenoid observed missed-ejection rate heatmap clearly distinguishing unobserved solenoids (outlets 21–22) from active zero-miss solenoids."


def plot_solenoid_failure_rate_ranking(stats: dict[str, Any], fig_dir: Path) -> tuple[str, str]:
    """Figure 6: Top solenoids ranked by observed missed-ejection rate with minimum n >= 100 and 95% Wilson CIs."""
    min_completed = 100
    top_k = 12
    sol_df = stats["sol_stats_df"]
    eligible = (
        sol_df[(sol_df["Completed"] >= min_completed) & (sol_df["Observed Misses (1)"] > 0)]
        .sort_values(["Observed Miss Rate %", "Observed Misses (1)"], ascending=[False, False])
        .head(top_k)
        .copy()
    )

    k_arr = eligible["Observed Misses (1)"].to_numpy(dtype=float)
    n_arr = eligible["Completed"].to_numpy(dtype=float)
    rate_arr = k_arr / n_arr * 100.0
    ci_low, ci_high = _wilson_ci_95(k_arr, n_arr)
    xerr = np.vstack([rate_arr - ci_low, ci_high - rate_arr])

    y_labels = [
        f"S{int(r.Solenoid)} (L{int(r.Lane)}-O{int(r.Outlet)})"
        for r in eligible.itertuples(index=False)
    ]
    bar_colors = [PALETTE["missed"] if r >= 5.0 else PALETTE["operational"] for r in rate_arr]

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    y = np.arange(len(eligible))
    ax.barh(y, rate_arr, xerr=xerr, color=bar_colors, height=0.62, capsize=3, error_kw={"elinewidth": 1.2, "ecolor": PALETTE["text"]})
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)

    for i, (rate, misses, comp, hi) in enumerate(zip(rate_arr, k_arr, n_arr, ci_high)):
        ax.text(
            hi + 1.2,
            i,
            f"{rate:.2f}%  ({int(misses):,} / {int(comp):,})",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold" if rate >= 5.0 else "normal",
        )

    ax.set_xlabel("Observed Missed-Ejection Rate (%) with 95% Wilson Score CI")
    ax.set_title(
        f"Top {len(eligible)} Solenoids by Observed Missed-Ejection Rate\n"
        f"Selection Rule: Active Solenoids with Completed Observations ≥ {min_completed:,} and ≥ 1 Observed Miss",
        pad=12,
    )
    _style_axes(ax)

    fig.tight_layout()
    fname = "06_solenoid_failure_rate_ranking.png"
    fig.savefig(fig_dir / fname, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fname, f"Ranking of top {len(eligible)} solenoids (completed observations ≥ {min_completed}) by observed missed-ejection rate with 95% Wilson confidence intervals."


def plot_temporal_failure_patterns(
    labels_df: pd.DataFrame,
    stats: dict[str, Any],
    events: pd.DataFrame,
    machine_state: pd.DataFrame,
    cfg: FaultLabelingConfig,
    fig_dir: Path,
) -> tuple[str, str]:
    """Figure 7: Evolution of observed missed-ejection rates over 10-min `observable_t_ms` windows.

    - Components selected dynamically: solenoids with overall rate >= 1.0% and completed >= 100
      (plus one highest-volume baseline solenoid for reference).
    - Uses `observable_t_ms` (outcome availability timestamps).
    - Windows with completed observations < 30 are masked as NaN (never plotted as 0%).
    """
    win_min = 10
    min_win_obs = 30
    sol_df = stats["sol_stats_df"]

    elevated_ids = (
        sol_df[(sol_df["Completed"] >= 100) & (sol_df["Observed Miss Rate %"] >= 1.0)]
        .sort_values("Observed Miss Rate %", ascending=False)["Solenoid"]
        .astype(int)
        .tolist()
    )
    # Include the highest-volume baseline solenoid (<1%) dynamically as a baseline reference
    baseline_cands = (
        sol_df[(sol_df["Completed"] >= 100) & (sol_df["Observed Miss Rate %"] < 1.0)]
        .sort_values("Completed", ascending=False)["Solenoid"]
        .astype(int)
        .tolist()
    )
    selected_ids = elevated_ids + (baseline_cands[:1] if baseline_cands else [])

    comp = labels_df[(labels_df["observation_complete"] == 1) & (labels_df["solenoid"].isin(selected_ids))].copy()
    run_start_ms = int(machine_state["t_ms"].min())
    comp["win_min"] = ((comp["observable_t_ms"] - run_start_ms) // (win_min * 60 * 1000)) * win_min
    comp["is_miss"] = (comp["ejection_failure_label"] == 1).astype(int)

    agg = (
        comp.groupby(["win_min", "solenoid"])
        .agg(completed=("is_miss", "size"), misses=("is_miss", "sum"))
        .reset_index()
    )
    # Mask windows with insufficient observations as NaN (never treat as 0% failure)
    agg["rate_pct"] = np.where(agg["completed"] >= min_win_obs, agg["misses"] / agg["completed"] * 100.0, np.nan)
    piv = agg.pivot(index="win_min", columns="solenoid", values="rate_pct")

    # Exclude final partial boundary bin (at 240 min, only 8s long)
    if not piv.empty and piv.index.max() >= 240:
        piv = piv[piv.index < 240]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    color_cycle = [PALETTE["missed"], PALETTE["warning"], PALETTE["operational"], PALETTE["completed"]]
    for i, sid in enumerate(selected_ids):
        if sid not in piv.columns:
            continue
        ln = (sid - 1) // cfg.machine.outlets_per_lane + 1
        out = (sid - 1) % cfg.machine.outlets_per_lane + 1
        is_baseline = sid not in elevated_ids
        c = PALETTE["completed"] if is_baseline else color_cycle[i % len(color_cycle)]
        ls = "--" if is_baseline else "-"
        tag = " [baseline ref]" if is_baseline else ""
        ax.plot(
            piv.index + win_min / 2.0,
            piv[sid],
            label=f"Solenoid {sid} (Lane {ln}, Outlet {out}){tag}",
            color=c,
            linestyle=ls,
            linewidth=2.0 if not is_baseline else 1.6,
            marker="o" if not is_baseline else None,
            markersize=3.8,
        )

    ef_evts = events[events["kind"] == "encoder_fault"].sort_values("t_ms")
    if len(ef_evts) >= 2:
        ef_min = (int(ef_evts["t_ms"].iloc[0]) - run_start_ms) / 60000.0
        ax.axvline(ef_min, color=PALETTE["text"], linestyle=":", linewidth=1.3, label=f"Encoder Fault Stop ({ef_min:.0f} min)")

    ax.set_xlabel(f"Outcome Availability Time Since Run Start ({win_min}-Minute Windows, based on observable_t_ms)")
    ax.set_ylabel("Observed Missed-Ejection Rate (%)")
    ax.set_ylim(-3, 106)
    ax.set_xlim(0, 240)
    ax.set_title(
        f"Temporal Evolution of Observed Missed-Ejection Rates (Dynamically Selected Solenoids)\n"
        f"Window Minimum Requirement: Completed Observations ≥ {min_win_obs} per {win_min}-min Bin",
        pad=12,
    )
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.52))
    _style_axes(ax)

    fig.tight_layout()
    fname = "07_temporal_failure_patterns.png"
    fig.savefig(fig_dir / fname, dpi=300)
    plt.close(fig)
    return fname, f"Temporal evolution of observed missed-ejection rates in {win_min}-minute `observable_t_ms` windows (minimum {min_win_obs} completed observations/window) for dynamically selected solenoids."


def generate_figures(
    matches_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    stats: dict[str, Any],
    events: pd.DataFrame,
    machine_state: pd.DataFrame,
    cfg: FaultLabelingConfig,
    fig_dir: Path,
) -> list[tuple[str, str]]:
    """Orchestrate generation of all 7 essential Phase 3 fault-labeling figures."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    return [
        plot_sensor_hit_classification(matches_df, fig_dir),
        plot_travel_distance_distribution(matches_df, cfg, fig_dir),
        plot_ejection_outcome_distribution(stats, fig_dir),
        plot_outcome_availability_delay(labels_df, fig_dir),
        plot_solenoid_failure_heatmap(stats, cfg, fig_dir),
        plot_solenoid_failure_rate_ranking(stats, fig_dir),
        plot_temporal_failure_patterns(labels_df, stats, events, machine_state, cfg, fig_dir),
    ]
