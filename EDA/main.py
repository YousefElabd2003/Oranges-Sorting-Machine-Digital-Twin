# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib>=3.10",
#     "numpy>=2.0",
#     "pandas>=2.2",
#     "seaborn>=0.13",
# ]
# ///
"""Entry point for Phase 1 — Exploratory Data Analysis (EDA) on `feed2.db`.

Reads `feed2.db` strictly in SQLite read-only mode, runs all EDA analyses in the
established order, generates 8 multi-panel figures under `outputs_4h/figures/`,
and writes `outputs_4h/eda_report.md`.

Reproduce from the project root with:
    uv run EDA/main.py
"""

from __future__ import annotations

from pathlib import Path

from config import DB_PATH, FIGURES_DIR, OUTPUT_DIR, REPORT_PATH
from data_loader import analyze_tables, load_database_readonly
from data_quality import analyze_data_quality
from fruit_analysis import analyze_decision_status, analyze_fruit_features, analyze_grading
from machine_analysis import (
    analyze_events,
    analyze_lane_performance,
    analyze_sensor_hits,
    analyze_solenoids,
)
from report_generator import build_report
from visualizations import generate_figures


def run_eda(
    db_path: Path = DB_PATH,
    output_dir: Path = OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    report_path: Path = REPORT_PATH,
) -> None:
    """Execute the full Phase 1 EDA pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {db_path} in read-only mode...")
    tables, db_meta = load_database_readonly(db_path)

    print("Running Phase 1 EDA analyses...")
    profiles = analyze_tables(tables)
    dq = analyze_data_quality(tables, db_meta)
    status_res = analyze_decision_status(tables["decision"])
    grading_res = analyze_grading(tables["decision"])
    feat_res = analyze_fruit_features(tables["decision"])
    lane_res = analyze_lane_performance(tables["decision"], tables["event"])
    event_res = analyze_events(tables["event"], tables["decision"])
    sol_res = analyze_solenoids(tables["decision"], tables["event"])
    hit_res = analyze_sensor_hits(tables["sensor_hit"], tables["event"])

    print(f"Generating figures in {figures_dir}...")
    figures = generate_figures(
        tables, status_res, grading_res, feat_res, lane_res, event_res, sol_res, hit_res, figures_dir
    )

    print(f"Writing comprehensive report to {report_path}...")
    report_md = build_report(
        db_meta, profiles, dq, status_res, grading_res, feat_res, lane_res, event_res, sol_res, hit_res, figures
    )
    report_path.write_text(report_md, encoding="utf-8")

    print("\nPhase 1 EDA complete.")
    print(f"  Report : {report_path}")
    print(f"  Figures: {len(figures)} files in {figures_dir}")


def main() -> None:
    """Run Phase 1 EDA using the configured project paths."""
    run_eda()


if __name__ == "__main__":
    main()
