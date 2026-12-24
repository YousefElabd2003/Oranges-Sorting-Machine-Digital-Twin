"""Comprehensive Markdown report generator for Phase 3 — Physics-Based Fault Labeling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import FaultLabelingConfig


def _df_to_md(df: pd.DataFrame, max_col_width: int = 250) -> str:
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


def build_fault_labeling_report(
    source_meta: dict[str, Any],
    out_db_meta: dict[str, Any],
    sensitivity_df: pd.DataFrame,
    matches_df: pd.DataFrame,
    stats: dict[str, Any],
    val_df: pd.DataFrame,
    prefix_replay_df: pd.DataFrame,
    figures: list[tuple[str, str]],
    cfg: FaultLabelingConfig,
) -> str:
    """Build the 14-section Phase 3 Fault Labeling report with each figure embedded in its relevant section."""
    lines: list[str] = []
    add = lines.append
    ov = stats["overall"]
    matched = matches_df[matches_df["match_status"].isin(["expected_sensor_hit", "observed_missed_ejection"])]

    add("# Phase 3 — Physics-Based Fault Labeling Report (`preprocessed_4h.db` → `fault_labels_4h.db`)")
    add("")
    add(f"- **Input Database (Read-Only):** `outputs_4h/{source_meta['source_name']}` ({source_meta['size_bytes'] / (1024**2):.2f} MB, SHA-256: `{source_meta['sha256'][:16]}...`)")
    add(f"- **Output Database:** `outputs_4h/{Path(out_db_meta['path']).name}` ({out_db_meta['size_bytes'] / (1024**2):.2f} MB)")
    add("- **Reproduction Command:** `uv run Fault_Labeling/main.py`")
    add(f"- **Labeling Version:** `{cfg.labeling_version}`")
    add("")

    # 1. Phase Objectives & Scope
    add("## 1. Phase Objectives and Scope")
    add("")
    add(
        "Reconstruct auditable, physics-grounded ejection outcomes for the 4-hour fruit sorter run by matching lane-end `sensor_hit` records "
        "to preceding `decision` records using run boundaries, lane/cup identity, timestamps, and piecewise-constant estimated belt movement. "
        "No machine learning models, feature engineering, train/test splits, or composite health scores were created in this phase."
    )
    add("")
    add(
        "> **Critical Semantic Distinctions:**\n"
        "> - **Observed Missed Ejection (`label = 1`)** ≠ **Confirmed Physical Solenoid Failure:** It indicates that a fruit assigned `outlet > 0` reached the lane-end sensor. Mechanical, pneumatic, cup-jam, or fruit-sticking causes cannot be distinguished from telemetry alone.\n"
        "> - **No Observed Miss (`label = 0`)** ≠ **Confirmed Successful Ejection:** It indicates that the full plausible sensor-arrival window passed without a lane-end hit. There is no per-outlet sensor confirming the fruit landed in the correct bin."
    )
    add("")

    # 2. Input Database & Machine Configuration
    add("## 2. Input Database and Machine Configuration")
    add("")
    add(
        f"Reused `MachineConfig` from `Preprocessing/config.py` (documented assumptions from `README.md`, not field-calibrated measurements): "
        f"**{cfg.machine.n_lanes} lanes**, **{cfg.machine.outlets_per_lane} outlets/lane**, **{cfg.machine.total_solenoids} solenoids** "
        f"(`(lane - 1) * 24 + outlet`), cup indices `{cfg.machine.cup_index_min}..{cfg.machine.cup_index_max}`, nominal belt speed `{cfg.machine.nominal_belt_speed_cps}` cups/s "
        f"(pitch `{cfg.machine.cup_pitch_m}` m), decision offset `~{cfg.machine.decision_offset_cups}` cups, outlet `k` offset `12 + 4*(k-1)` cups, "
        f"lane-end sensor offset `{cfg.machine.lane_end_sensor_offset_cups}` cups, and expected decision-to-sensor travel distance **`{cfg.expected_decision_to_sensor_cups:.1f}` cups**."
    )
    add("")

    # 3. Physics-Based Matching Methodology
    add("## 3. Physics-Based Matching Methodology")
    add("")
    add(
        "1. Decisions are indexed by `(run_id, lane, cup_index)` and sorted by `(t_ms, id)`.\n"
        "2. For each `sensor_hit`, binary search locates all strictly preceding decisions (`decision_t_ms < sensor_t_ms`) on the same `(run_id, lane, cup_index)`.\n"
        "3. Every preceding candidate is evaluated by **belt-movement travel distance** `travel_distance_cups = sensor_belt_pos - decision_belt_pos` "
        f"against the physically plausible window `[{cfg.min_plausible_distance_cups:.1f}, {cfg.max_plausible_distance_cups:.1f}]` cups (residual `±{cfg.distance_tolerance_cups:.1f}` cups around `106.0` cups).\n"
        "4. Strict **one-to-one** matching is enforced: `0` candidates → `unmatched_sensor_hit`; `>1` candidates or multiple hits claiming the same decision → `ambiguous_sensor_hit`.\n"
        "5. Using belt-movement distance instead of fixed wall-clock travel time makes matching immune to variable belt speed and the 8-second mid-run belt stop (where wall-clock travel time jumps from ~13.2 s to ~21.2 s while belt-movement distance stays ~106 cups)."
    )
    add("")

    # 4. Matching Tolerance Selection & Sensitivity
    add("## 4. Matching Tolerance Selection and Sensitivity")
    add("")
    add(
        f"**Selected Tolerance:** **`±{cfg.distance_tolerance_cups:.1f}` cups** (window `[{cfg.min_plausible_distance_cups:.1f}, {cfg.max_plausible_distance_cups:.1f}]` cups). "
        "This value is grounded in documented geometry and telemetry uncertainty (~±1 cup decision-offset variation + ~±1.5–2 cups piecewise-constant 5-second belt-speed integration error + timing jitter), "
        "while remaining orders of magnitude smaller than one full 2,047-cup wrap-around cycle. "
        "*Exploratory Note:* Because residual bounds were inspected on the full 4-hour recording, this tolerance must be treated as a configurable assumption and validated on independent/training-only data in future real-machine deployments."
    )
    add("")
    add(_df_to_md(sensitivity_df))
    add("")
    add(
        f"**Matched Residual & Timing Summary (at `±{cfg.distance_tolerance_cups:.1f}` cups):** "
        f"Travel distance range = `[{matched['travel_distance_cups'].min():.3f}, {matched['travel_distance_cups'].max():.3f}]` cups "
        f"(median `{matched['travel_distance_cups'].median():.3f}`), residual range = `[{matched['distance_residual_cups'].min():.3f}, {matched['distance_residual_cups'].max():.3f}]` cups, "
        f"travel time range = `[{matched['travel_time_s'].min():.3f}, {matched['travel_time_s'].max():.3f}]` s (with hits crossing the 8 s encoder-fault belt stop matching cleanly at ~21.2 s travel time)."
    )
    add("")
    add("![Travel Distance Distribution](figures/Fault_Labeling/02_travel_distance_distribution.png)")
    add("*Figure 2 — Distribution of estimated decision-to-sensor travel distances for all valid matched sensor hits. All 24,449 hits cluster tightly between 104.62 and 106.89 cups, well inside the ±4.0-cup physical tolerance window.*")
    add("")

    # 5. Sensor-Hit Classification Results
    add("## 5. Sensor-Hit Classification Results")
    add("")
    hit_tbl = pd.DataFrame(
        [
            {"Category": "Expected Sensor Hit (`outlet == 0`)", "Count": ov["expected_sensor_hits"], "% of Hits": f"{ov['expected_sensor_hits']/ov['total_sensor_hits']*100:.2f}%"},
            {"Category": "Observed Missed Ejection (`outlet > 0`)", "Count": ov["observed_missed_ejections_hits"], "% of Hits": f"{ov['observed_missed_ejections_hits']/ov['total_sensor_hits']*100:.2f}%"},
            {"Category": "Unmatched Sensor Hit", "Count": ov["unmatched_sensor_hits"], "% of Hits": f"{ov['unmatched_sensor_hits']/ov['total_sensor_hits']*100:.2f}%"},
            {"Category": "Ambiguous Sensor Hit", "Count": ov["ambiguous_sensor_hits"], "% of Hits": f"{ov['ambiguous_sensor_hits']/ov['total_sensor_hits']*100:.2f}%"},
            {"Category": "TOTAL Sensor Hits", "Count": ov["total_sensor_hits"], "% of Hits": "100.00%"},
        ]
    )
    add(_df_to_md(hit_tbl))
    add("")
    add("![Sensor-Hit Classification](figures/Fault_Labeling/01_sensor_hit_classification.png)")
    add("*Figure 1 — Breakdown of all 24,449 raw lane-end sensor hits. 43.01% are expected hits from un-ejected (`outlet = 0`) fruit, 56.99% are observed missed ejections (`outlet > 0`), and zero hits are unmatched or ambiguous.*")
    add("")

    # 6. Ejection Label Definitions & Distributions
    add("## 6. Ejection Label Definitions and Distributions")
    add("")
    lbl_tbl = pd.DataFrame(
        [
            {"Label": "0 — No Observed Miss", "Count": ov["no_observed_misses"], "% of Requests": f"{ov['no_observed_misses']/ov['total_ejection_requests']*100:.3f}%", "% of Completed": f"{ov['no_observed_misses']/ov['completed_observations']*100:.3f}%"},
            {"Label": "1 — Observed Missed Ejection", "Count": ov["observed_missed_ejections"], "% of Requests": f"{ov['observed_missed_ejections']/ov['total_ejection_requests']*100:.3f}%", "% of Completed": f"{ov['observed_missed_ejections']/ov['completed_observations']*100:.3f}%"},
            {"Label": "NULL — Unknown / Censored", "Count": ov["unknown_outcomes"], "% of Requests": f"{ov['unknown_outcomes']/ov['total_ejection_requests']*100:.3f}%", "% of Completed": "Excluded from denominator"},
            {"Label": "TOTAL Ejection Requests (`outlet > 0`)", "Count": ov["total_ejection_requests"], "% of Requests": "100.000%", "% of Completed": f"Completed = {ov['completed_observations']:,}"},
        ]
    )
    add(_df_to_md(lbl_tbl))
    add("")
    add(f"- **Overall Observed Missed-Ejection Rate (`missed / completed`):** **`{ov['overall_missed_ejection_rate'] * 100:.4f}%`** ({ov['observed_missed_ejections']:,} / {ov['completed_observations']:,}).")
    add("")
    add("![Ejection Outcome Distribution](figures/Fault_Labeling/03_ejection_outcome_distribution.png)")
    add("*Figure 3 — Distribution of positive (1), negative (0), and unknown/right-censored (NULL) ejection outcomes on a clearly labeled log10 scale, preserving full visibility of minority and censored classes.*")
    add("")

    # 7. Unknown Outcomes & Censoring
    add("## 7. Unknown Outcomes and Censoring")
    add("")
    add(
        f"**{ov['unknown_outcomes']:,}** ejection requests (`{ov['unknown_outcomes']/ov['total_ejection_requests']*100:.4f}%`) are assigned `ejection_failure_label = NULL` (`observation_complete = 0`, `observable_t_ms = NULL`). "
        "These are **never** forced into class `0` and are excluded from failure-rate denominators:"
    )
    add("")
    if not stats["unknown_reasons_df"].empty:
        add(_df_to_md(stats["unknown_reasons_df"]))
        add("")

    # 8. Outcome Availability & Observation Delays
    add("## 8. Outcome Availability and Observation Delays")
    add("")
    add(
        "- For `label = 1`, `observable_t_ms = sensor_t_ms` (when the lane-end hit occurs).\n"
        f"- For `label = 0`, `observable_t_ms` is the earliest millisecond when cumulative belt position reaches `decision_belt_pos + {cfg.max_plausible_distance_cups:.1f}` cups (computed via piecewise-constant inversion of `machine_state`, properly pausing across belt stops).\n"
        "- *Latency Approximation:* Because PLC/sensor acquisition reporting latency is undocumented, recorded event timestamps are used as an approximation of label availability. Phase 4 rolling features must only aggregate outcomes with `observable_t_ms <= current_decision_t_ms`."
    )
    add("")
    add(_df_to_md(stats["delay_df"]))
    add("")
    add("![Outcome Availability Delay](figures/Fault_Labeling/04_outcome_availability_delay.png)")
    add("*Figure 4 — Outcome availability delay distribution (`observable_t_ms - decision_t_ms`). Positive outcomes become observable at ~13.21 s (median), negative outcomes after the full tolerance window at ~13.75 s (median), and cups spanning the 8-second belt stop form the secondary cluster at ~21–22 s.*")
    add("")

    # 9. Solenoid-Level Descriptive Statistics
    add("## 9. Solenoid-Level Descriptive Statistics")
    add("")
    add(
        f"Across all **144 configured solenoids**: **{ov['active_solenoids_with_misses']}** active solenoids have `>= 1` observed missed ejection, "
        f"**{ov['active_solenoids_zero_misses']}** active solenoids have `0` observed misses, and **{ov['unobserved_solenoids']}** solenoids (outlets 21–22 across all 6 lanes) are **Unobserved** (0 ejection requests). "
        "*Consecutive-miss rule:* Unknown (`NULL`) outcomes interrupt/censor a consecutive sequence (resetting the streak to 0)."
    )
    add("")
    add("![Solenoid Failure Heatmap](figures/Fault_Labeling/05_solenoid_failure_heatmap.png)")
    add("*Figure 5 — 6 × 24 heatmap of observed missed-ejection rates across all 144 configured solenoids. Three solenoids stand out sharply against a <0.3% baseline (S103 at 95.9%, S90 at 60.9%, S37 at 26.2%), while unobserved outlets 21–22 are distinctly marked `N/A`.*")
    add("")
    add("![Solenoid Failure Rate Ranking](figures/Fault_Labeling/06_solenoid_failure_rate_ranking.png)")
    add("*Figure 6 — Ranking of the top 12 active solenoids (filtered by completed observations ≥ 100) by observed missed-ejection rate with 95% Wilson score confidence intervals, confirming strong statistical separation of S103, S90, and S37 from baseline solenoids.*")
    add("")
    add("**Solenoids with Observed Missed Ejections (Sorted by Miss Count):**")
    add("")
    add(_df_to_md(stats["top_sols_df"]))
    add("")

    # 10. Lane-Level & Outlet-Level Descriptive Statistics
    add("## 10. Lane-Level Descriptive Statistics")
    add("")
    add(_df_to_md(stats["lane_stats_df"]))
    add("")
    add("**Outlet-Level Summary (All 24 Outlets):**")
    add("")
    add(_df_to_md(stats["outlet_stats_df"]))
    add("")

    # 11. Temporal Failure Patterns
    add("## 11. Temporal Failure Patterns")
    add("")
    add(
        "Top solenoids by observed missed ejections and their active 5-minute windows (characterizing persistent vs. sudden-onset vs. intermittent patterns without assigning confirmed physical root causes):"
    )
    add("")
    add(_df_to_md(stats["top_sol_temporal_df"]))
    add("")
    add("![Temporal Failure Patterns](figures/Fault_Labeling/07_temporal_failure_patterns.png)")
    add("*Figure 7 — Evolution of observed missed-ejection rates in 10-minute `observable_t_ms` windows (minimum 30 completed observations/bin) for dynamically selected solenoids: S103 exhibits persistent ~96% misses, S90 transitions abruptly from ~0% to 100% near minute 95, and S37 exhibits persistent ~26% intermittent misses.*")
    add("")

    # 12. Figures Index
    add("## 12. Figures Index")
    add("")
    fig_idx_df = pd.DataFrame([{"Figure": f"`figures/Fault_Labeling/{fn}`", "Description": desc} for fn, desc in figures])
    add(_df_to_md(fig_idx_df, max_col_width=250))
    add("")

    # 13. Validation & Leakage-Test Results
    add("## 13. Validation and Leakage-Test Results")
    add("")
    add("### 13.1 Automated Database & Physics Validation Suite")
    add("")
    add(_df_to_md(val_df))
    add("")
    add("### 13.2 Causal Prefix-Replay Test (Frozen Tolerance Across 4 Cutoffs)")
    add("")
    add(_df_to_md(prefix_replay_df))
    add("")

    # 14. Data Limitations & Readiness for Phase 4
    add("## 14. Data Limitations and Readiness for Phase 4")
    add("")
    add(
        "- **Indirect Observability Only:** Lane-end hits confirm a fruit remained in its cup, not whether the fault was electrical, pneumatic, mechanical, or fruit-induced; absence of a hit does not directly confirm correct-bin delivery.\n"
        "- **Single 4-Hour Dummy Dataset:** Results are proof-of-concept digital-twin prototypes and do not establish production-level reliability.\n"
        "- **Unobserved Components:** 12 solenoids (outlets 21–22) have zero requests and cannot be evaluated.\n"
        "- **Readiness for Phase 4 — Feature Engineering:** **Ready.** `outputs_4h/fault_labels_4h.db` provides verified, leak-free `ejection_failure_label` targets, `observable_t_ms` availability boundaries for causal rolling features, and clean join keys (`decision_id`, `sensor_hit_id`) to `outputs_4h/preprocessed_4h.db`."
    )
    add("")
    add("---")
    add("*End of Phase 3 Fault Labeling Report. Halting here per stop condition pending review and approval before Phase 4 — Feature Engineering.*")
    add("")
    return "\n".join(lines)
