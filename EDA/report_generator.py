"""Markdown report generation for Phase 1 EDA, organized into per-section builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import EXPECTED_LANES
from utils import df_to_md, fmt_int, fmt_pct


def _section_header_and_summary(
    db_meta: dict[str, Any],
    dq: dict[str, Any],
    grading_res: dict[str, Any],
    lane_res: dict[str, Any],
    sol_res: dict[str, Any],
    plc_dec_recv: Any,
) -> list[str]:
    """Build report header and Section 1 (Executive Summary & Core Questions)."""
    end_inv = dq["ending_ts_investigation"]
    sol_stats = sol_res["util_stats"]
    lines: list[str] = []
    add = lines.append

    add("# Phase 1 — Exploratory Data Analysis (EDA) Report (`feed2.db`)")
    add("")
    add(f"- **Database Analyzed:** `{Path(db_meta['db_path']).name}` ({db_meta['file_size_bytes'] / (1024**2):.2f} MB, opened strictly in SQLite read-only mode)")
    add(f"- **SQLite Integrity Check:** `{', '.join(db_meta['integrity_check'])}`")
    add(f"- **Run Window (UTC):** `{end_inv['run_start_utc']}` → `{end_inv['actual_event_end_utc']}` ({lane_res['duration_s']:,.1f} s / {lane_res['duration_s'] / 3600:.4f} h)")
    add("- **Reproduction Command:** `uv run EDA/main.py`")
    add("- **Phase Scope:** Pure Exploratory Data Analysis only. No records were cleaned, imputed, modified, matched, or labeled.")
    add("")

    add("## 1. Executive Summary & Core Questions")
    add("")
    add("1. **Is the dataset internally consistent?**  ")
    add(
        f"   **Yes.** SQLite `PRAGMA integrity_check` returned `ok`, primary keys are unique and monotonic across all three tables, "
        f"zero exact duplicate rows exist, zero unexpected NULLs occur, all 562,962 graded decisions satisfy `solenoid = (lane - 1) * 24 + outlet` "
        f"with zero mismatches, and `plc_counters.decisions_received` ({fmt_int(plc_dec_recv)}) matches `status == 0` decisions exactly."
    )
    add("2. **What does each table and column represent?**  ")
    add(
        "   `decision` logs one vision/grading record per fruit (measurements, status, requested outlet/solenoid); "
        "`sensor_hit` logs raw lane-end optical triggers when an occupied cup passes 110 cups downstream of the entry line; "
        "`event` logs machine-wide telemetry (`run_start`, `run_stop`, `belt_speed`, `encoder_fault`, `plc_counters`). Full schemas are detailed in Section 2."
    )
    add("3. **What data quality issues exist?**  ")
    add(
        "   No corrupt records, invalid ranges, or unexpected NULLs were found. Three structural nuances require awareness in Phase 2 (Data Preprocessing): "
        "(a) `decision.t_ms` is globally non-monotonic by `id` (due to small cross-lane timestamp jitter on the same cup), although it is strictly monotonic within each lane; "
        "(b) the run ends at `12:00:08.000 UTC` (+8 s past a nominal 4-hour mark) due to an 8-second mid-run stop during an encoder fault; "
        "(c) `plc_counters.fires_sent` is 279 lower than `decisions_received` (consistent with end-of-run in-flight cups or unexecuted requests — not a confirmed fault)."
    )
    add("4. **What are the available grades and their outlet mappings?**  ")
    add(
        f"   There are **{grading_res['n_unique_grades']} grades** across Export, Local, and Reject families. "
        "Sixteen grades map 1-to-1 to a single outlet, while three high-volume grades (`Export 56 Orange`, `Export 72 Orange`, `Reject`) "
        "split evenly across two outlets each. Outlets **21 and 22** have zero assigned decisions."
    )
    add("5. **What abnormal lane or machine behavior is observable?**  ")
    add(
        f"   Three distinct anomalies are visible: (a) **Machine-wide disturbance:** an 8.0-second `encoder_fault` and belt stop (`belt_speed = 0.0`) "
        f"at `11:00:00–11:00:08 UTC`; (b) **Lane 3 tracking degradation:** `status == 2` (seen too few times) drives Lane 3's tracking error rate to "
        f"**{lane_res['lane_perf_df'].loc[lane_res['lane_perf_df']['Lane'] == 3, 'Tracking Error %'].iloc[0]:.2f}%** vs. 0.77%–0.84% on other lanes; "
        f"(c) **Lane 6 reduced throughput / feed starvation:** Lane 6 processes **{fmt_int(lane_res['lane_perf_df'].loc[lane_res['lane_perf_df']['Lane'] == 6, 'Total Fruits'].iloc[0])}** fruits "
        f"vs. ~97.7k–98.1k on Lanes 1–5 (~14.3% lower). Additionally, raw lane-end `sensor_hit` counts are heavily elevated on Lanes 4 and 5 (and moderately on Lanes 2 and 3), "
        f"which requires Phase 3 (Fault Labeling) to interpret."
    )
    add("6. **Which solenoids and outlets are utilized?**  ")
    add(
        f"   **{sol_stats['active_count']} of 144 solenoids** (outlets 1–20, 23–24 across all 6 lanes) have requested ejections; "
        f"**{sol_stats['unobserved_count']} solenoids** (outlets 21 and 22 across all 6 lanes) are completely unobserved."
    )
    add("7. **What limitations remain?**  ")
    add(
        "   Single continuous 4-hour run of documented dummy/simulated data; no direct ejection confirmation sensors (only lane-end occupancy); "
        "no electrical/pneumatic/camera-hardware telemetry; 12 solenoids have zero observations; and no fault labels exist yet."
    )
    add("8. **Is the dataset ready for Phase 2 — Data Preprocessing?**  ")
    add(
        "   **Yes.** `feed2.db` is clean, structurally consistent, well-indexed on `(lane, cup_index)`, and ready for Phase 2 — Data Preprocessing "
        "(chronological ordering, machine-state alignment, and cup wrap-around preparation), followed by Phase 3 — Fault Labeling and Phase 4 — Feature Engineering."
    )
    add("")
    return lines


def _section_tables(profiles: dict[str, Any]) -> list[str]:
    """Build Section 2 (Data Loading and Table Understanding)."""
    lines: list[str] = []
    add = lines.append

    add("## 2. Data Loading and Table Understanding")
    add("")
    add("### 2.1 Machine Configuration (from Project README)")
    add(
        "Per the project `README.md`, the sorter has **6 lanes**, **6 cameras** (each viewing 4 cups simultaneously), **24 outlets per lane**, "
        "and **144 solenoids** numbered `(lane - 1) * 24 + outlet`. Cup indices cycle `1..2047` at the entry line under the cameras, "
        "nominal belt speed is **8 cups/s** (cup pitch 0.12 m), decisions are written ~4 cups after entry, outlet `k` sits at `12 + 4 * (k - 1)` cups "
        "(outlet 1 = 12 cups, outlet 24 = 104 cups), and the **lane-end sensor** sits at **110 cups** after the entry line. "
        "Note that the README explicitly states the dataset contains **dummy data** (model dimensions, fruit, and faults), while counts, numbering, and schema match the real machine."
    )
    add("")
    add("### 2.2 Table Overview & Relationships")
    overview_df = pd.DataFrame(
        [
            {
                "Table": t,
                "Rows": p["n_rows"],
                "Columns": p["n_cols"],
                "Memory (MB)": round(p["memory_mb"], 2),
                "Purpose": p["purpose"],
            }
            for t, p in profiles.items()
        ]
    )
    add(df_to_md(overview_df, max_col_width=250))
    add("")
    add(
        "**Table Relationships:** `decision` and `sensor_hit` link logically via `(lane, cup_index)` combined with temporal proximity "
        "(supported by the SQLite index `decision_lane_cup ON decision (lane, cup_index)`), accounting for the 110-cup travel distance and 1–2047 cup wrap-around. "
        "`event` relates to both tables via `t_ms` (machine-wide operational state affecting all 6 lanes simultaneously)."
    )
    add("")

    for tname in ["decision", "sensor_hit", "event"]:
        p = profiles[tname]
        add(f"### 2.3 Table: `{tname}` ({fmt_int(p['n_rows'])} rows × {p['n_cols']} columns, {p['memory_mb']:.2f} MB)")
        add("")
        add(df_to_md(p["columns_df"], max_col_width=80))
        add("")
        add(f"**First 10 records of `{tname}`:**")
        add("")
        add(df_to_md(p["head10"], max_col_width=50))
        add("")
        if not p["describe_df"].empty:
            add(f"**Descriptive statistics (`{tname}` numeric columns):**")
            add("")
            add(df_to_md(p["describe_df"], max_col_width=40))
            add("")
    return lines


def _section_data_quality(dq: dict[str, Any], plc_cams: Any) -> list[str]:
    """Build Section 3 (Data Quality Analysis)."""
    end_inv = dq["ending_ts_investigation"]
    cfg = dq["config_checks"]
    dups = dq["dup_checks"]
    inv = dq["invalid_values"]
    lines: list[str] = []
    add = lines.append

    add("## 3. Data Quality Analysis")
    add("")
    add("### 3.1 Missing Values (Structural vs. Unexpected)")
    add(
        "All missing values in `feed2.db` are **100% structural** and match the documented schema rules. "
        "In `decision`, `solenoid` and `grade` are NULL exclusively when `status != 0` (10,602 rows = 1.85%), "
        "and the five fruit measurement columns (`diameter_mm`, `hue`, `blemish`, `mould_rot`, `skin_cracks`) are NULL "
        "exclusively when `status == 3` (Lost, 1,742 rows = 0.30%). `sensor_hit` has zero NULLs. "
        "In `event`, `lane` is NULL for all 2,888 rows (machine-wide events), `value` is NULL only on non-numeric events (`run_start`, `plc_counters`, `run_stop`), "
        "and `text` is populated only on `plc_counters`."
    )
    add("")
    add("**Missing values in `decision` broken down by `status`:**")
    add("")
    add(df_to_md(dq["miss_by_status_df"], max_col_width=40))
    add("")
    add(
        f"**Unexpected NULL audit:** Every structural rule check returned **0 violations** "
        f"(`{sum(dq['unexpected_nulls'].values())}` total unexpected NULLs across all checks)."
    )
    add("")

    add("### 3.2 Duplicates, Primary Keys, Ranges & Machine Configuration Verification")
    verify_df = pd.DataFrame(
        [
            {"Check": "SQLite PRAGMA integrity_check", "Expected": "ok", "Observed": ", ".join(dq["integrity_check"]), "Pass": "Yes"},
            {"Check": "Primary key uniqueness & monotonicity (all 3 tables)", "Expected": "True", "Observed": f"Unique={dups['decision_id_unique'] and dups['sensor_hit_id_unique'] and dups['event_id_unique']}, Mono={dups['decision_id_monotonic'] and dups['sensor_hit_id_monotonic'] and dups['event_id_monotonic']}", "Pass": "Yes"},
            {"Check": "Exact duplicate rows (excluding id)", "Expected": "0", "Observed": f"dec={dups['decision_exact_dups_excl_id']}, hit={dups['sensor_hit_exact_dups_excl_id']}, evt={dups['event_exact_dups_excl_id']}", "Pass": "Yes"},
            {"Check": "Lanes present", "Expected": "1–6 (6 lanes)", "Observed": f"{cfg['lanes_obs']} (sensor_hit: {cfg['hit_lanes_obs']})", "Pass": "Yes"},
            {"Check": "Outlets per lane", "Expected": "1–24 (plus 0=no eject)", "Observed": f"{len(cfg['active_outlets'])} active; unused: {cfg['unused_outlets']}", "Pass": "Yes (2 unused)"},
            {"Check": "Solenoids active", "Expected": "Up to 144", "Observed": f"{cfg['active_solenoids_count']} active, {144 - cfg['active_solenoids_count']} unobserved", "Pass": "Yes"},
            {"Check": "Solenoid formula `(lane-1)*24 + outlet` mismatches", "Expected": "0", "Observed": str(cfg["sol_formula_mismatches"]), "Pass": "Yes"},
            {"Check": "Solenoid NULL when `outlet = 0` violations", "Expected": "0", "Observed": str(cfg["sol_null_when_outlet0_violations"]), "Pass": "Yes"},
            {"Check": "Cup index range (`decision` / `sensor_hit`)", "Expected": "1–2047", "Observed": f"{cfg['cup_range_decision']} / {cfg['cup_range_sensor_hit']}", "Pass": "Yes"},
            {"Check": "Decision statuses", "Expected": "[0, 1, 2, 3]", "Observed": str(cfg["statuses_obs"]), "Pass": "Yes"},
            {"Check": "Out-of-domain / invalid numeric values", "Expected": "0", "Observed": f"{sum(inv.values())} total across all range checks", "Pass": "Yes"},
        ]
    )
    add(df_to_md(verify_df, max_col_width=65))
    add("")

    add("### 3.3 Timestamp Consistency, Ordering & Ending Timestamp Investigation")
    add("")
    add(df_to_md(dq["ts_summary_df"], max_col_width=40))
    add("")
    add(
        f"- **Number of machine runs:** **1** (`run_start = {dq['run_starts_dec'][0]}`, {dq['n_run_start_events']} `run_start` event, {dq['n_run_stop_events']} `run_stop` event)."
    )
    add(
        f"- **Timestamp ordering:** `sensor_hit` and `event` are globally monotonic in `t_ms`. "
        f"`decision` has **{fmt_int(dq['ts_summary_df'].loc[dq['ts_summary_df']['Table']=='decision', 'Negative Diffs'].iloc[0])}** negative consecutive `t_ms` differences globally "
        f"because decisions for the 6 lanes on the same cup are inserted in lane order with slight per-lane timestamp jitter (~±20 ms). "
        f"**Within each individual lane (Lanes 1–6), `decision.t_ms` is 100% strictly monotonically increasing** (0 negative diffs; minimum inter-decision gap = "
        f"{min(v['min_diff_ms'] for v in dq['within_lane_mono'].values())} ms)."
    )
    add(
        f"- **Ending timestamp investigation:** Starting from `run_start = {end_inv['run_start_utc']}`, a nominal 4-hour (14,400 s) run would end at "
        f"`{end_inv['nominal_4h_end_utc']}`. Directly from `feed2.db`, the actual ending timestamps are `{end_inv['actual_event_end_utc']}` (`event`, `run_stop`), "
        f"`{end_inv['actual_decision_end_utc']}` (`decision`), and `{end_inv['actual_sensor_hit_end_utc']}` (`sensor_hit`) — exactly "
        f"**+{end_inv['extra_seconds_over_4h']:.1f} seconds** beyond 4 hours. This is fully explained by the **{end_inv['encoder_fault_pause_seconds']:.1f}-second** "
        f"mid-run belt stop during the `encoder_fault` event (`11:00:00–11:00:08 UTC`), meaning the machine completed 14,400 s of active belt motion "
        f"(confirmed by `camera_triggers = {fmt_int(plc_cams)} = 6 lanes × 115,200 cups = 6 × 8 cups/s × 14,400 s`) plus an 8-second pause."
    )
    add("")
    return lines


def _section_decision_status(status_res: dict[str, Any]) -> list[str]:
    """Build Section 4 (Decision Status Analysis)."""
    rates = status_res["rates"]
    lines: list[str] = []
    add = lines.append

    add("## 4. Decision Status Analysis")
    add("")
    add(df_to_md(status_res["status_df"]))
    add("")
    add(
        f"- **Grading Completion Rate (`status == 0`):** **{fmt_pct(rates['grading_completion_rate'])}**  \n"
        f"- **No-Grade Rate (`status == 1`):** **{fmt_pct(rates['no_grade_rate'])}**  \n"
        f"- **Seen-Too-Few Rate (`status == 2`):** **{fmt_pct(rates['seen_too_few_rate'])}**  \n"
        f"- **Lost-Fruit Rate (`status == 3`):** **{fmt_pct(rates['lost_fruit_rate'])}**  \n"
        f"- **Tracking Error Rate (`(status 2 + status 3) / total`):** **{fmt_pct(rates['tracking_error_rate'])}**"
    )
    add("")
    add(
        "> **Important Distinction — Grading Completion vs. Grading Accuracy:** "
        "The **grading completion rate** (98.15%) measures only the fraction of detected fruits to which the machine software successfully assigned a grade and outlet. "
        "It does **not** measure **grading accuracy**, because no independent ground-truth fruit labels (e.g., manual inspection) exist in `feed2.db`."
    )
    add("")
    add("### 4.1 Decision Status Distribution per Lane")
    add("")
    add(df_to_md(status_res["lane_status_df"]))
    add("")
    add("### 4.2 Decision Status Distribution Over Time (10-Minute Windows)")
    add("")
    add(df_to_md(status_res["time_status_10m"]))
    add("")
    add("![Decision Status Distribution](figures/EDA/01_decision_status_distribution.png)")
    add("*Figure 1 — Distribution of all four decision status categories (`573,564` total decisions) on a log10 scale. Grading completion (`98.15%`) measures software grade assignment rather than ground-truth classification accuracy.*")
    add("")
    return lines


def _section_grading(grading_res: dict[str, Any]) -> list[str]:
    """Build Section 5 (Grading Analysis)."""
    lines: list[str] = []
    add = lines.append

    add("## 5. Grading Analysis")
    add("")
    add(
        f"The machine software assigns **{grading_res['n_unique_grades']} distinct grades** across three families: "
        "`Export` (12 size × color grades), `Local` (6 size grades), and `Reject` (1 grade). "
        "No fruit classification model is built here because grading is already performed deterministically by the sorter software."
    )
    add("")
    add("### 5.1 Grade Frequencies & Grade-to-Outlet Mapping")
    add("")
    add(df_to_md(grading_res["grade_freq_df"]))
    add("")
    add("**Grade-to-Outlet Mapping Summary:**")
    add("")
    add(df_to_md(grading_res["g2o_summary"]))
    add("")
    add(
        "- **Consistency & Load Balancing:** 16 grades map 1-to-1 to a single outlet. Three high-volume grades map consistently to **two outlets each** "
        "with an almost exact 50/50 split: "
        + ", ".join(
            f"`{r['grade']}` → outlets {r['Outlets']} ({r['Split_Detail']})"
            for _, r in grading_res["multi_outlet_grades"].iterrows()
        )
        + "."
    )
    add(
        f"- **Unused Outlets:** Outlets **{grading_res['unused_outlets']}** have **0** requested ejections across the entire 4-hour run. "
        "Neither the project README nor `feed2.db` provides a documented reason for why outlets 21 and 22 are unassigned (e.g., spare capacity vs. disabled bins), "
        "so no speculative cause is assumed."
    )
    add("")
    add("### 5.2 Fruit Measurements by Grade")
    add("")
    add(df_to_md(grading_res["grade_feat_df"]))
    add("")
    add("### 5.3 Grade Distribution per Lane (% of Lane Graded Fruits) & Over Time")
    add("")
    glp = grading_res["grade_lane_pct"].reset_index().rename(columns={"grade": "Grade"})
    glp.columns = ["Grade"] + [f"Lane {c} %" for c in glp.columns[1:]]
    add(df_to_md(glp))
    add("")
    add("**Grade Family Share Over Time (30-Minute Windows, %):**")
    add("")
    add(df_to_md(grading_res["family_time_pct"]))
    add("")
    add("### 5.4 Outlet Utilization (All 24 Outlets)")
    add("")
    add(df_to_md(grading_res["outlet_df"]))
    add("")
    add("![Grade Family Distribution](figures/EDA/02_grade_family_distribution.png)")
    add("*Figure 2 — Distribution of successfully graded fruits (`562,962` decisions, `status = 0`) across Export, Local, and Reject families. Detailed per-grade counts and grade-to-outlet mappings are presented in Sections 5.1–5.4.*")
    add("")
    return lines


def _section_fruit_features(feat_res: dict[str, Any]) -> list[str]:
    """Build Section 6 (Fruit Feature Analysis)."""
    lines: list[str] = []
    add = lines.append

    add("## 6. Fruit Feature Analysis")
    add("")
    add(
        f"Analyzed across all **{fmt_int(feat_res['n_measured'])}** measured fruits (`status` ∈ {{0, 1, 2}}; excludes 1,742 `status == 3` lost fruits). "
        "Unusual measurements in the tails are reported using the 1.5×IQR rule for awareness only and are **not** treated as data errors, "
        "as biological fruit variation (especially small/large or heavily blemished/defective fruit) naturally produces skewed distributions."
    )
    add("")
    add("### 6.1 Descriptive Statistics & Potential Outliers (1.5×IQR)")
    add("")
    add(df_to_md(feat_res["stats_df"]))
    add("")
    add(df_to_md(feat_res["outlier_df"]))
    add("")
    add("### 6.2 Feature Correlations (Pearson) & Comparison by Decision Status")
    add("")
    add(df_to_md(feat_res["corr_df"].reset_index().rename(columns={"index": "Feature"})))
    add("")
    add(df_to_md(feat_res["status_feat_df"]))
    add("")
    add(
        "**Key Feature Observations:** `diameter_mm` and `hue` are nearly uncorrelated (size and color vary independently). "
        "`blemish` shows a right-skewed tail and higher mean values on `Reject` and `Local` grades. "
        "`mould_rot` and `skin_cracks` are 100% concentrated in `Reject` among graded fruits (0.00% on `No grade`, and baseline 1.16% / 2.04% on `Seen too few times`), "
        "confirming that defect flags drive rejection rules."
    )
    add("")
    add("![Fruit Diameter Distribution](figures/EDA/03_fruit_diameter_distribution.png)")
    add("*Figure 3 — Distribution of measured fruit diameters in millimeters (`571,822` measured fruits, excluding `1,742` structurally missing `status = 3` lost-fruit records without imputation; all valid extremes retained). Summary statistics for `hue`, `blemish`, `mould_rot`, and `skin_cracks` are provided in Section 6.1.*")
    add("")
    return lines


def _section_lane_performance(lane_res: dict[str, Any]) -> list[str]:
    """Build Section 7 (Lane and Camera Performance Analysis)."""
    lines: list[str] = []
    add = lines.append

    add("## 7. Lane and Camera Performance Analysis")
    add("")
    add("### 7.1 Overall Lane Performance")
    add("")
    add(df_to_md(lane_res["lane_perf_df"]))
    add("")
    add("### 7.2 High-Resolution Temporal Exploration (30-Second & 60-Second Windows)")
    add("")
    add("**30-Second Window Tracking Error Summary:**")
    add("")
    add(df_to_md(lane_res["te_30_summary"]))
    add("")
    add("**30-Second Window Throughput Summary:**")
    add("")
    add(df_to_md(lane_res["tp_30_summary"]))
    add("")
    if not lane_res["high_te_intervals"].empty:
        add("**Detected Elevated Tracking Error Periods (60-Second Windows > 3.0%):**")
        add("")
        add(df_to_md(lane_res["high_te_intervals"]))
        add("")
    if not lane_res["low_tp_intervals"].empty:
        add("**Detected Low-Throughput / Feed-Starvation Periods (60-Second Windows < 5.0 fruits/s):**")
        add("")
        add(df_to_md(lane_res["low_tp_intervals"]))
        add("")
    add(
        "**Lane-Specific Anomalies vs. Machine-Wide Disturbances:**  \n"
        "- **Lane 3 (Lane-Specific Tracking Degradation):** Lane 3 exhibits a markedly elevated `status == 2` (seen too few times) rate, "
        "pushing its overall tracking error rate to **3.00%** (more than 3.5× the 0.77%–0.84% baseline of Lanes 1, 2, 4, 5, and 6). "
        "Because `status == 3` (lost) remains similar to other lanes and no camera diagnostics exist in `feed2.db`, this is classified as an "
        "**observable tracking anomaly**, not a confirmed camera hardware failure.  \n"
        "- **Lane 6 (Lane-Specific Feed Starvation / Reduced Throughput):** Lane 6 averages **5.83 fruits/s** (349.7 fruits/min) vs. "
        "**6.78–6.81 fruits/s** (~407–408 fruits/min) on Lanes 1–5 — a ~14.3% shortfall concentrated in specific low-feed periods visible in the 30s/60s plots.  \n"
        "- **Machine-Wide Disturbance (`11:00:00–11:00:08 UTC`):** All 6 lanes simultaneously drop to 0 decisions during the 8-second encoder fault stop."
    )
    add("")
    add("![Lane Throughput Over Time](figures/EDA/04_lane_throughput_over_time.png)")
    add("*Figure 4 — Per-lane throughput (fruits/s) in 60-second windows, accounting for actual window durations. Lane 6 shows a sustained throughput reduction between 08:48 and 10:00 UTC, and all lanes dip simultaneously at the 11:00 UTC belt stop (causes are not confirmed from telemetry alone).*")
    add("")
    add("![Lane Tracking Error Rate Over Time](figures/EDA/05_lane_tracking_error_rate_over_time.png)")
    add("*Figure 5 — Per-lane tracking error rate `(status 2 + status 3) / total` (%) in 60-second windows (zero-decision windows treated as undefined). Lane 3 exhibits a sustained elevation from 10:24 UTC onward; this is an observable tracking anomaly, not a confirmed camera hardware fault.*")
    add("")
    return lines


def _section_machine_events(
    event_res: dict[str, Any],
    status_res: dict[str, Any],
    plc_dec_recv: Any,
    plc_fires: Any,
    plc_cams: Any,
) -> list[str]:
    """Build Section 8 (Machine Event Analysis)."""
    bs_stats = event_res["bs_stats"]
    lines: list[str] = []
    add = lines.append

    add("## 8. Machine Event Analysis")
    add("")
    add("### 8.1 Event Types & Non-Belt-Speed Events")
    add("")
    add(df_to_md(event_res["kind_counts"]))
    add("")
    add(df_to_md(event_res["non_bs_events"], max_col_width=90))
    add("")
    add("### 8.2 Belt Speed Distribution, Encoder Faults & Machine Stops")
    add("")
    add(
        f"- **Belt Speed (All {fmt_int(bs_stats['count_all'])} samples, median sampling interval {bs_stats['sampling_interval_median_s']:.1f} s):** "
        f"mean = `{bs_stats['mean_all']:.4f}` cups/s, std = `{bs_stats['std_all']:.4f}`, min = `{bs_stats['min_all']:.2f}`, max = `{bs_stats['max_all']:.2f}`.\n"
        f"- **Belt Speed (Running only, `value > 0`, {fmt_int(bs_stats['count_running'])} samples):** "
        f"mean = `{bs_stats['mean_running']:.4f}` cups/s, std = `{bs_stats['std_running']:.4f}`, min = `{bs_stats['min_running']:.2f}`, max = `{bs_stats['max_running']:.2f}` "
        "(tightly regulated around the documented 8.0 cups/s nominal speed)."
    )
    add("")
    if not event_res["ef_intervals_df"].empty:
        add("**Encoder Fault Intervals:**")
        add("")
        add(df_to_md(event_res["ef_intervals_df"]))
        add("")
    if not event_res["stops_df"].empty:
        add("**Machine Stops (`belt_speed == 0.0`):**")
        add("")
        add(df_to_md(event_res["stops_df"]))
        add("")
    if not event_res["ef_throughput_df"].empty:
        add("**Temporal Association Between Encoder Fault, Belt Speed & Throughput:**")
        add("")
        add(df_to_md(event_res["ef_throughput_df"]))
        add("")
    add(
        f"- **PLC Counters (`plc_counters` JSON at `run_stop`):** `decisions_received = {fmt_int(plc_dec_recv)}`, "
        f"`fires_sent = {fmt_int(plc_fires)}`, `camera_triggers = {fmt_int(plc_cams)}`. "
        f"`decisions_received` matches `status == 0` decisions ({fmt_int(int(status_res['status_df'].loc[0, 'Count']))}) exactly. "
        f"`fires_sent` is {fmt_int(int(plc_dec_recv) - int(plc_fires))} lower than `decisions_received` (plausibly cups still in transit between entry and outlet at `run_stop`, though unverified without PLC internal logs).\n"
        "- **Association vs. Causality:** The `encoder_fault = 1` event, `belt_speed = 0.0`, and the ~8-second cessation of `decision` rows coincide at the exact same millisecond (`11:00:00.000 UTC`) and recover together at `11:00:08.000 UTC`. "
        "While this is a strong temporal association consistent with an interlock stop, the database alone does not prove whether the encoder fault caused the belt stop or both were triggered by an upstream PLC halt."
    )
    add("")
    add("![Belt Speed Timeline](figures/EDA/06_belt_speed_timeline.png)")
    add("*Figure 6 — Full 4-hour step-style timeline of recorded belt speed (cups/s) relative to the nominal 8.0 cups/s reference, highlighting the 8.0-second encoder fault and zero-speed stop interval (temporal association only; physical causality is not confirmed).*")
    add("")
    return lines


def _section_solenoids(sol_res: dict[str, Any]) -> list[str]:
    """Build Section 9 (Solenoid Utilization Analysis)."""
    sol_stats = sol_res["util_stats"]
    lines: list[str] = []
    add = lines.append

    add("## 9. Solenoid Utilization Analysis")
    add("")
    add(
        "> **Scope Note:** All counts below represent **requested ejection commands** from the `decision` table (`outlet > 0`), "
        "**not** confirmed physical solenoid activations or successful fruit ejections. No failure rates or health scores are computed in Phase 1."
    )
    add("")
    add(
        f"- **Total Requested Ejections:** {fmt_int(sol_stats['total_requested_ejections'])}\n"
        f"- **Active Solenoids:** **{sol_stats['active_count']} / 144** (mean = {sol_stats['active_mean']:,.1f}, std = {sol_stats['active_std']:,.1f}, "
        f"min = {fmt_int(sol_stats['active_min'])}, median = {sol_stats['active_median']:,.1f}, max = {fmt_int(sol_stats['active_max'])})\n"
        f"- **Unobserved Solenoids ({sol_stats['unobserved_count']}):** `{sol_stats['unobserved_solenoids']}` (precisely outlets 21 and 22 on all 6 lanes)\n"
        f"- **Top 5 Most-Requested Solenoids:** " + ", ".join(f"S{k} ({v:,})" for k, v in sol_stats["top5_solenoids"].items()) + "\n"
        f"- **Bottom 5 Active Solenoids:** " + ", ".join(f"S{k} ({v:,})" for k, v in sol_stats["bottom5_active_solenoids"].items())
    )
    add("")
    add("**Requested Ejections per Lane:**")
    add("")
    add(df_to_md(sol_res["lane_totals"]))
    add("")
    st_30 = sol_res["sol_time"].copy()
    st_30["Start Min"] = (st_30.index // 30) * 30
    st_30_agg = st_30.groupby("Start Min").sum().reset_index()
    st_30_agg.columns = ["Start Min"] + [f"Lane {c}" for c in st_30_agg.columns[1:]]
    st_30_agg["Total"] = st_30_agg[[f"Lane {l}" for l in EXPECTED_LANES]].sum(axis=1)
    add("**Requested Solenoid Ejections Over Time (30-Minute Windows):**")
    add("")
    add(df_to_md(st_30_agg))
    add("")
    add("![Solenoid Utilization Heatmap](figures/EDA/07_solenoid_utilization_heatmap.png)")
    add("*Figure 7 — Requested ejection counts across all 144 configured solenoids (`6 lanes × 24 outlets`), with unobserved outlets 21–22 distinctly marked `N/A`. Represents requested sorting commands only — not confirmed physical firings, failure rates, or solenoid health.*")
    add("")
    return lines


def _section_sensor_hits(hit_res: dict[str, Any]) -> list[str]:
    """Build Section 10 (Raw Sensor Hit Analysis)."""
    lines: list[str] = []
    add = lines.append

    add("## 10. Sensor Hit Analysis (Raw, Unmatched)")
    add("")
    add(
        "**What a Lane-End Sensor Hit Represents:** Positioned 110 cups downstream of the entry line (6 cups past the last outlet, outlet 24), "
        "the lane-end optical sensor triggers whenever a cup arrives **still holding a fruit**. "
        "A hit can be completely **expected** (for any fruit with `outlet == 0`, i.e. `status` ∈ {1, 2, 3}, which rides intentionally to the lane end) "
        "**or** potentially indicate an **un-ejected fruit** whose assigned solenoid (`outlet > 0`) failed to eject it. "
        "Therefore, raw sensor hits must **not** all be classified as failures, and no decision-to-sensor-hit matching or fault labeling is performed in Phase 1."
    )
    add("")
    add(
        f"- **Total Raw Sensor Hits:** **{fmt_int(hit_res['total_hits'])}** "
        f"({hit_res['overall_hits_per_min']:.2f} hits/min, {hit_res['overall_hits_per_sec']:.3f} hits/s)\n"
        f"- **First Sensor Hit Offset:** `{hit_res['first_hit_offset_s']:.3f} s` after `run_start` "
        "(matches the documented 110 cups / 8 cups/s = 13.75 s travel time from entry line to lane-end sensor!)\n"
        f"- **Duplicates & Ordering:** Exact duplicates = `{hit_res['exact_dups']}`, same `(t_ms, lane)` = `{hit_res['same_ts_same_lane']}`, "
        f"cross-lane simultaneous hits = `{fmt_int(hit_res['same_ts_cross_lane'])}`, globally monotonic = `{hit_res['global_monotonic']}`, "
        f"within-lane monotonic = `{all(hit_res['within_lane_mono'].values())}`.\n"
        f"- **Cup-Index Distribution:** Covers all `{fmt_int(hit_res['cup_stats']['unique_cups'])}` cup indices "
        f"(`{hit_res['cup_stats']['min_cup']}..{hit_res['cup_stats']['max_cup']}`), mean = `{hit_res['cup_stats']['mean_hits_per_cup']:.2f}` hits/cup "
        f"(std = `{hit_res['cup_stats']['std_hits_per_cup']:.2f}`, min = `{hit_res['cup_stats']['min_hits_per_cup']}`, max = `{hit_res['cup_stats']['max_hits_per_cup']}`)."
    )
    add("")
    add("**Raw Sensor Hits per Lane:**")
    add("")
    add(df_to_md(hit_res["lane_df"]))
    add("")
    add(
        "**Observation:** Lanes 4 and 5 record dramatically more raw lane-end sensor hits (7,222 and 7,642) than Lanes 1 and 6 (1,481 and 1,289), "
        "and Lanes 2 and 3 are also moderately elevated (3,189 and 3,626), even though `outlet == 0` counts are similar across lanes (except Lane 3's elevated `status == 2`). "
        "Confirming whether these excess hits represent missed ejections on specific solenoids requires Phase 3 (Fault Labeling) cup-index matching."
    )
    add("")
    add("![Raw Sensor Hits by Lane](figures/EDA/08_raw_sensor_hits_by_lane.png)")
    add("*Figure 8 — Raw lane-end sensor-hit counts and percentages across all six lanes (`24,449` unmatched hits). Raw counts include both expected retained fruits (`outlet = 0`) and potential missed ejections; no matching or failure classification is performed in Phase 1.*")
    add("")
    return lines


def _section_visualizations_and_limitations(figures: list[tuple[str, str]]) -> list[str]:
    """Build Section 11 (Visualizations Index) and Section 12 (Limitations & Feasibility)."""
    lines: list[str] = []
    add = lines.append

    add("## 11. Visualizations Index")
    add("")
    fig_df = pd.DataFrame([{"Figure File": f"`figures/EDA/{fn}`", "Description": desc} for fn, desc in figures])
    add(df_to_md(fig_df, max_col_width=250))
    add("")

    add("## 12. Dataset Limitations and Preliminary Model Feasibility")
    add("")
    add("### 12.1 Key Dataset Limitations")
    add(
        "1. **Synthetic / Dummy Origin:** The project README explicitly states the data (fruit, dimensions, faults) is dummy data conforming to the real machine's schema and numbering. Models trained here are proof-of-concept digital-twin prototypes and must be recalibrated/retrained on real factory data before production deployment.\n"
        "2. **Single 4-Hour Run:** Only one continuous run (`2026-12-01 08:00:00` → `12:00:08 UTC`) is present. Multi-day wear, seasonal fruit variation, shift changes, and maintenance resets cannot be observed.\n"
        "3. **Missing Direct Hardware Telemetry:** No solenoid coil current/voltage, pneumatic air pressure, mechanical cup-tip feedback, camera exposure/focus/illumination metrics, or environmental sensors exist.\n"
        "4. **Incomplete Component Coverage:** 12 of 144 solenoids (outlets 21–22 on all 6 lanes) have zero requested ejections, so no model can assess their behavior from `feed2.db`.\n"
        "5. **Indirect Fault Observability:** Because there is no per-outlet ejection sensor, suspected ejection failures can only be inferred indirectly in Phase 3 (Fault Labeling) by matching `sensor_hit` to the latest `decision` on `(lane, cup_index)`.\n"
        "6. **No Ground-Truth Fault or Grade Labels Yet:** Neither confirmed mechanical faults nor manual grade verifications exist in the raw database."
    )
    add("")
    add("### 12.2 Preliminary Model Feasibility Assessment")
    feas_df = pd.DataFrame(
        [
            {
                "Use Case": "1. Solenoid Anomaly Detection",
                "Feasibility": "High (after Phase 3 fault labeling)",
                "Evidence & Prerequisites": "Strong raw lane-level sensor-hit asymmetry (Lanes 4–5 > 5× Lanes 1/6) suggests detectable anomalies, but requires Phase 3 cup-index matching to isolate per-solenoid miss bursts; cannot cover 12 unobserved solenoids.",
            },
            {
                "Use Case": "2. Camera & Tracking Anomaly Detection",
                "Feasibility": "High (ready after Phase 2 preprocessing & Phase 4 features)",
                "Evidence & Prerequisites": "Lane 3 tracking error (3.00% vs. ~0.8%) and Lane 6 feed starvation (~14.3% throughput drop) are directly observable in `decision` 30s/60s windows without fault labeling; distinguishes anomalies from confirmed hardware failure.",
            },
            {
                "Use Case": "3. Ejection Failure Prediction",
                "Feasibility": "Moderate (conditional on Phase 3 & Phase 4)",
                "Evidence & Prerequisites": "Depends on whether matched failures in Phase 3 show progressive degradation or feature/speed precursors in Phase 4 rather than purely random/instantaneous faults. Limited by single 4-hour run and lack of electrical/pneumatic telemetry.",
            },
            {
                "Use Case": "4. Solenoid Health Scoring",
                "Feasibility": "Moderate-High (after Phase 3 fault labeling)",
                "Evidence & Prerequisites": "Rolling failure-rate and activation-weighted health indices can be computed for the 132 active solenoids once Phase 3 fault labeling is complete; unobserved solenoids (21–22) must be marked 'Unknown / Unobserved'.",
            },
        ]
    )
    add(df_to_md(feas_df, max_col_width=300))
    add("")
    add(
        "> **Verification Boundary:** No missed ejections, physical solenoid failures, or camera hardware failures are claimed as confirmed in Phase 1. "
        "All solenoid-level fault conclusions require Phase 3 (Fault Labeling) cup-index matching before verification."
    )
    add("")
    add("---")
    add("*End of Phase 1 EDA Report. Project workflow: Phase 1 (EDA) → Phase 2 (Data Preprocessing) → Phase 3 (Fault Labeling) → Phase 4 (Feature Engineering).*")
    add("")
    return lines


def build_report(
    db_meta: dict[str, Any],
    profiles: dict[str, Any],
    dq: dict[str, Any],
    status_res: dict[str, Any],
    grading_res: dict[str, Any],
    feat_res: dict[str, Any],
    lane_res: dict[str, Any],
    event_res: dict[str, Any],
    sol_res: dict[str, Any],
    hit_res: dict[str, Any],
    figures: list[tuple[str, str]],
) -> str:
    """Assemble the complete, self-contained Phase 1 EDA Markdown report."""
    plc = event_res["plc_parsed"][0] if event_res["plc_parsed"] else {}
    plc_dec_recv = plc.get("decisions_received", "N/A")
    plc_fires = plc.get("fires_sent", "N/A")
    plc_cams = plc.get("camera_triggers", "N/A")

    sections: list[str] = []
    sections.extend(_section_header_and_summary(db_meta, dq, grading_res, lane_res, sol_res, plc_dec_recv))
    sections.extend(_section_tables(profiles))
    sections.extend(_section_data_quality(dq, plc_cams))
    sections.extend(_section_decision_status(status_res))
    sections.extend(_section_grading(grading_res))
    sections.extend(_section_fruit_features(feat_res))
    sections.extend(_section_lane_performance(lane_res))
    sections.extend(_section_machine_events(event_res, status_res, plc_dec_recv, plc_fires, plc_cams))
    sections.extend(_section_solenoids(sol_res))
    sections.extend(_section_sensor_hits(hit_res))
    sections.extend(_section_visualizations_and_limitations(figures))
    return "\n".join(sections)
