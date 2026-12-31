"""Decision status, grading system, and fruit measurement feature analyses for Phase 1 EDA."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import EXPECTED_LANES, EXPECTED_OUTLETS, EXPECTED_STATUSES


def analyze_decision_status(dec: pd.DataFrame) -> dict[str, Any]:
    """Compute overall, per-lane, and temporal decision status distributions."""
    total = len(dec)
    counts = dec["status"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
    status_rows = []
    for st in [0, 1, 2, 3]:
        cnt = int(counts[st])
        status_rows.append(
            {
                "Status": st,
                "Label": EXPECTED_STATUSES[st],
                "Count": cnt,
                "Percentage": f"{cnt / total * 100:.4f}%",
            }
        )
    status_df = pd.DataFrame(status_rows)

    rates = {
        "total_decisions": total,
        "grading_completion_rate": float(counts[0] / total),
        "no_grade_rate": float(counts[1] / total),
        "seen_too_few_rate": float(counts[2] / total),
        "lost_fruit_rate": float(counts[3] / total),
        "tracking_error_rate": float((counts[2] + counts[3]) / total),
    }

    # Per-lane breakdown
    lane_ct = pd.crosstab(dec["lane"], dec["status"]).reindex(columns=[0, 1, 2, 3], fill_value=0)
    lane_rows = []
    for ln in EXPECTED_LANES:
        c0, c1, c2, c3 = (int(lane_ct.loc[ln, s]) for s in [0, 1, 2, 3])
        tot = c0 + c1 + c2 + c3
        lane_rows.append(
            {
                "Lane": ln,
                "Total": tot,
                "Graded (0)": c0,
                "No Grade (1)": c1,
                "Seen Too Few (2)": c2,
                "Lost (3)": c3,
                "Grading Completion %": round(c0 / tot * 100, 3),
                "No-Grade %": round(c1 / tot * 100, 3),
                "Seen-Too-Few %": round(c2 / tot * 100, 3),
                "Lost %": round(c3 / tot * 100, 3),
                "Tracking Error %": round((c2 + c3) / tot * 100, 3),
            }
        )
    lane_status_df = pd.DataFrame(lane_rows)

    # Temporal distribution (10-minute bins for clean tabular summary + 60s for plotting)
    t0 = int(dec["t_ms"].min())
    tmp = dec[["t_ms", "status"]].copy()
    tmp["min_bin_10"] = ((tmp["t_ms"] - t0) // (10 * 60 * 1000)) * 10
    time_ct = pd.crosstab(tmp["min_bin_10"], tmp["status"]).reindex(columns=[0, 1, 2, 3], fill_value=0)
    time_ct["Total"] = time_ct.sum(axis=1)
    time_ct["Grading Completion %"] = (time_ct[0] / time_ct["Total"] * 100).round(3)
    time_ct["Tracking Error %"] = ((time_ct[2] + time_ct[3]) / time_ct["Total"] * 100).round(3)
    time_status_10m = time_ct.reset_index().rename(
        columns={
            "min_bin_10": "Start Min",
            0: "Graded (0)",
            1: "No Grade (1)",
            2: "Seen Too Few (2)",
            3: "Lost (3)",
        }
    )

    return {
        "status_df": status_df,
        "rates": rates,
        "lane_status_df": lane_status_df,
        "time_status_10m": time_status_10m,
    }


def analyze_grading(dec: pd.DataFrame) -> dict[str, Any]:
    """Analyze grade frequencies, per-lane/time distribution, feature profiles, and outlet mapping."""
    graded = dec[dec["status"] == 0].copy()
    n_graded = len(graded)
    n_total = len(dec)

    # Frequencies & percentages
    g_counts = graded["grade"].value_counts()
    grade_freq_df = pd.DataFrame(
        {
            "Grade": g_counts.index,
            "Count": g_counts.values,
            "% of Graded": (g_counts.values / n_graded * 100).round(3),
            "% of All Decisions": (g_counts.values / n_total * 100).round(3),
        }
    )

    # Grade-to-outlet mapping
    g2o = graded.groupby(["grade", "outlet"]).size().reset_index(name="Count")
    g2o_summary = (
        g2o.groupby("grade")
        .agg(
            Outlets=("outlet", lambda s: ", ".join(str(x) for x in sorted(s))),
            Num_Outlets=("outlet", "nunique"),
            Total_Count=("Count", "sum"),
            Split_Detail=("Count", lambda s: " / ".join(f"{x:,}" for x in s)),
        )
        .reset_index()
        .sort_values("Total_Count", ascending=False)
    )
    multi_outlet_grades = g2o_summary[g2o_summary["Num_Outlets"] > 1].copy()

    # Grade feature summary
    grade_feat_df = (
        graded.groupby("grade")
        .agg(
            Count=("diameter_mm", "size"),
            Diam_Mean=("diameter_mm", "mean"),
            Diam_Std=("diameter_mm", "std"),
            Diam_Min=("diameter_mm", "min"),
            Diam_Max=("diameter_mm", "max"),
            Hue_Mean=("hue", "mean"),
            Hue_Std=("hue", "std"),
            Blemish_Mean=("blemish", "mean"),
            Blemish_Max=("blemish", "max"),
            Mould_Rot_Pct=("mould_rot", lambda s: s.mean() * 100),
            Skin_Cracks_Pct=("skin_cracks", lambda s: s.mean() * 100),
        )
        .reset_index()
        .sort_values("Count", ascending=False)
    )

    # Grade distribution per lane (percentage of lane graded fruits)
    grade_lane_ct = pd.crosstab(graded["grade"], graded["lane"])
    grade_lane_pct = (grade_lane_ct.div(grade_lane_ct.sum(axis=0), axis=1) * 100).round(2)

    # Grade category (Export / Local / Reject) over time (30-min bins)
    graded["grade_family"] = np.where(
        graded["grade"].str.startswith("Export"),
        "Export",
        np.where(graded["grade"].str.startswith("Local"), "Local", "Reject"),
    )
    t0 = int(dec["t_ms"].min())
    graded["bin_30m"] = ((graded["t_ms"] - t0) // (30 * 60 * 1000)) * 30
    family_time_ct = pd.crosstab(graded["bin_30m"], graded["grade_family"])
    family_time_pct = (family_time_ct.div(family_time_ct.sum(axis=1), axis=0) * 100).round(2).reset_index().rename(columns={"bin_30m": "Start Min"})

    # Outlet utilization across all 24 outlets
    outlet_counts = graded["outlet"].value_counts().reindex(EXPECTED_OUTLETS, fill_value=0)
    outlet_grades = graded.groupby("outlet")["grade"].apply(lambda s: ", ".join(sorted(s.unique()))).to_dict()
    outlet_rows = []
    for o in EXPECTED_OUTLETS:
        cnt = int(outlet_counts[o])
        outlet_rows.append(
            {
                "Outlet": o,
                "Mapped Grade(s)": outlet_grades.get(o, "UNUSED"),
                "Requested Ejections": cnt,
                "% of Graded": round(cnt / n_graded * 100, 3),
            }
        )
    outlet_df = pd.DataFrame(outlet_rows)
    unused_outlets = [o for o in EXPECTED_OUTLETS if int(outlet_counts[o]) == 0]

    return {
        "n_unique_grades": int(graded["grade"].nunique()),
        "grade_freq_df": grade_freq_df,
        "g2o": g2o,
        "g2o_summary": g2o_summary,
        "multi_outlet_grades": multi_outlet_grades,
        "grade_feat_df": grade_feat_df,
        "grade_lane_ct": grade_lane_ct,
        "grade_lane_pct": grade_lane_pct,
        "family_time_pct": family_time_pct,
        "outlet_df": outlet_df,
        "unused_outlets": unused_outlets,
    }


def analyze_fruit_features(dec: pd.DataFrame) -> dict[str, Any]:
    """Analyze continuous and binary fruit features, IQR outliers, and correlations."""
    measured = dec[dec["diameter_mm"].notna()].copy()
    cont_cols = ["diameter_mm", "hue", "blemish"]
    bin_cols = ["mould_rot", "skin_cracks"]
    all_cols = cont_cols + bin_cols

    stats_rows = []
    outlier_rows = []
    for col in all_cols:
        s = measured[col]
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        low_fence = q1 - 1.5 * iqr
        high_fence = q3 + 1.5 * iqr
        n_low = int((s < low_fence).sum())
        n_high = int((s > high_fence).sum())
        stats_rows.append(
            {
                "Feature": col,
                "Count": len(s),
                "Mean": round(float(s.mean()), 4),
                "Std": round(float(s.std()), 4),
                "Min": round(float(s.min()), 4),
                "P01": round(float(s.quantile(0.01)), 4),
                "Q1 (25%)": round(q1, 4),
                "Median": round(float(s.median()), 4),
                "Q3 (75%)": round(q3, 4),
                "P99": round(float(s.quantile(0.99)), 4),
                "Max": round(float(s.max()), 4),
                "Skew": round(float(s.skew()), 3),
            }
        )
        if col in cont_cols:
            outlier_rows.append(
                {
                    "Feature": col,
                    "Q1": round(q1, 3),
                    "Q3": round(q3, 3),
                    "IQR": round(iqr, 3),
                    "Lower Fence": round(low_fence, 3),
                    "Upper Fence": round(high_fence, 3),
                    "Below Lower": n_low,
                    "Above Upper": n_high,
                    "Total IQR Outliers": n_low + n_high,
                    "Outlier %": f"{(n_low + n_high) / len(s) * 100:.2f}%",
                }
            )

    corr_df = measured[all_cols].corr(method="pearson").round(4)

    # Compare measured features across status 0, 1, 2 (status 3 has NULLs)
    status_feat_df = (
        measured.groupby("status")[all_cols]
        .agg(["count", "mean", "std"])
    )
    status_feat_flat = pd.DataFrame(
        {
            "Status": [f"{st} ({EXPECTED_STATUSES[st]})" for st in sorted(measured["status"].unique())],
            "Count": [int(status_feat_df.loc[st, ("diameter_mm", "count")]) for st in sorted(measured["status"].unique())],
            "Diam Mean (mm)": [round(float(status_feat_df.loc[st, ("diameter_mm", "mean")]), 2) for st in sorted(measured["status"].unique())],
            "Hue Mean (deg)": [round(float(status_feat_df.loc[st, ("hue", "mean")]), 2) for st in sorted(measured["status"].unique())],
            "Blemish Mean": [round(float(status_feat_df.loc[st, ("blemish", "mean")]), 4) for st in sorted(measured["status"].unique())],
            "Mould/Rot %": [round(float(status_feat_df.loc[st, ("mould_rot", "mean")]) * 100, 2) for st in sorted(measured["status"].unique())],
            "Skin Cracks %": [round(float(status_feat_df.loc[st, ("skin_cracks", "mean")]) * 100, 2) for st in sorted(measured["status"].unique())],
        }
    )

    return {
        "n_measured": len(measured),
        "stats_df": pd.DataFrame(stats_rows),
        "outlier_df": pd.DataFrame(outlier_rows),
        "corr_df": corr_df,
        "status_feat_df": status_feat_flat,
    }
