# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib>=3.10",
#     "numpy>=2.0",
#     "pandas>=2.2",
#     "seaborn>=0.13",
# ]
# ///
"""Entry point for Phase 3 — Physics-Based Fault Labeling on `outputs_4h/preprocessed_4h.db`.

Reads `preprocessed_4h.db` strictly in SQLite read-only mode, matches lane-end sensor
hits to preceding decisions using belt-movement physics, assigns leak-free ejection
outcome labels (`1`, `0`, or `NULL` when censored/ambiguous) with exact delayed
`observable_t_ms` timestamps, writes to a temporary SQLite database first, validates all
invariants + causal prefix-replay tests, atomically publishes `outputs_4h/fault_labels_4h.db`,
generates 5 diagnostic figures, and writes `outputs_4h/fault_labeling_report.md`.

Reproduce from the project root with:
    uv run Fault_Labeling/main.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from config import (
    FAULT_LABELS_DB_PATH,
    FIGURES_DIR,
    FaultLabelingConfig,
    OUTPUT_DIR,
    PREPROCESSED_DB_PATH,
    REPORT_PATH,
)
from labeling import (
    build_ejection_labels,
    build_labeling_metadata,
    compute_descriptive_fault_stats,
    write_fault_labels_database,
)
from matching import (
    evaluate_tolerance_sensitivity,
    load_preprocessed_database_readonly,
    match_sensor_hits_to_decisions,
)
from report_generator import build_fault_labeling_report
from validation import run_prefix_replay_test, validate_fault_labels_database
from visualizations import generate_figures


def run_fault_labeling(
    source_db_path: Path = PREPROCESSED_DB_PATH,
    out_db_path: Path = FAULT_LABELS_DB_PATH,
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
    cfg: FaultLabelingConfig | None = None,
) -> None:
    """Execute the complete Phase 3 Physics-Based Fault Labeling pipeline."""
    cfg = cfg or FaultLabelingConfig()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading preprocessed database (read-only): {source_db_path}")
    tables, source_meta = load_preprocessed_database_readonly(source_db_path)
    decisions = tables["decision"]
    sensor_hits = tables["sensor_hit"]
    events = tables["event"]
    machine_state = tables["machine_state"]

    print(f"2. Physics-based sensor-hit matching (tolerance = ±{cfg.distance_tolerance_cups:.1f} cups)...")
    matches_df, ambiguous_dec_ids = match_sensor_hits_to_decisions(decisions, sensor_hits, cfg)

    print("3. Evaluating matching tolerance sensitivity...")
    sensitivity_df = evaluate_tolerance_sensitivity(decisions, sensor_hits, cfg)

    print("4. Building delayed ejection outcome labels (1 / 0 / NULL)...")
    labels_df = build_ejection_labels(decisions, matches_df, ambiguous_dec_ids, machine_state, cfg)
    metadata_rows = build_labeling_metadata(source_meta, cfg)

    print("5. Writing temporary database & running validation + prefix-replay leakage tests...")
    out_db_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_db_path.parent) as tmp:
        temp_db = Path(tmp) / "fault_labels_temp.db"
        write_fault_labels_database(temp_db, matches_df, labels_df, metadata_rows)

        prefix_replay_df = run_prefix_replay_test(
            decisions, sensor_hits, machine_state, events, labels_df, cfg
        )
        val_df = validate_fault_labels_database(
            source_db_path,
            source_meta["sha256"],
            temp_db,
            decisions,
            sensor_hits,
            machine_state,
            events,
            cfg,
            prefix_replay_df,
        )

        # Publish atomically only after ALL validation & prefix-replay checks pass
        out_db_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp_db, out_db_path)
        out_db_meta = {"path": str(out_db_path.resolve()), "size_bytes": out_db_path.stat().st_size}

    print("6. Computing descriptive fault statistics...")
    stats = compute_descriptive_fault_stats(matches_df, labels_df, machine_state, cfg)

    print(f"7. Generating 7 essential figures in {figures_dir}...")
    figures = generate_figures(matches_df, labels_df, stats, events, machine_state, cfg, figures_dir)

    print(f"8. Writing Phase 3 report to {report_path}...")
    report_md = build_fault_labeling_report(
        source_meta, out_db_meta, sensitivity_df, matches_df, stats, val_df, prefix_replay_df, figures, cfg
    )
    report_path.write_text(report_md, encoding="utf-8")

    ov = stats["overall"]
    print("\nPhase 3 Fault Labeling complete. All validation & prefix-replay checks PASSED.")
    print(f"  Database : {out_db_path} ({out_db_meta['size_bytes'] / (1024**2):.2f} MB)")
    print(f"  Report   : {report_path}")
    print(f"  Figures  : {len(figures)} files in {figures_dir}")
    print(
        f"  Summary  : hits={ov['total_sensor_hits']:,} (expected={ov['expected_sensor_hits']:,}, "
        f"missed={ov['observed_missed_ejections_hits']:,}, unmatched={ov['unmatched_sensor_hits']}, ambiguous={ov['ambiguous_sensor_hits']}) | "
        f"requests={ov['total_ejection_requests']:,} (completed={ov['completed_observations']:,}, "
        f"unknown={ov['unknown_outcomes']:,}, miss_rate={ov['overall_missed_ejection_rate'] * 100:.4f}%)"
    )


def main() -> None:
    """Run Phase 3 Physics-Based Fault Labeling using configured project paths."""
    run_fault_labeling()


if __name__ == "__main__":
    main()
