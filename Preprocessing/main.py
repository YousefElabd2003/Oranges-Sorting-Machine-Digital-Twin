# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib>=3.10",
#     "numpy>=2.0",
#     "pandas>=2.2",
# ]
# ///
"""Entry point for Phase 2 — Data Preprocessing on `feed2.db`.

Reads `feed2.db` strictly in SQLite read-only mode, optimizes data types while
preserving all original records, structural NULLs, and numerical precision,
reconstructs a leak-free machine operational state timeline, performs backward-only
temporal alignment (`direction="backward"`), writes `outputs_4h/preprocessed_4h.db`
with explicit SQLite schemas and indexes, runs automated validation including a
future-event perturbation test, and generates `outputs_4h/preprocessing_report.md`.

Reproduce from the project root with:
    uv run Preprocessing/main.py
"""

from __future__ import annotations

from pathlib import Path

from config import (
    FIGURES_DIR,
    MachineConfig,
    OUTPUT_DIR,
    PREPROCESSED_DB_PATH,
    RAW_DB_PATH,
    REPORT_PATH,
)
from data_loader import load_raw_database_readonly, validate_raw_inputs
from data_preparation import (
    analyze_cup_wraparound,
    assign_timestamps_and_runs,
    extract_run_boundaries,
    optimize_dtypes,
)
from database_writer import write_preprocessed_database
from machine_state import (
    align_machine_state_backward,
    build_machine_state_timeline,
    parse_plc_counters,
)
from report_generator import build_preprocessing_report
from validation import run_future_event_perturbation_test, validate_preprocessed_database
from visualizations import generate_figures


def run_preprocessing(
    raw_db_path: Path = RAW_DB_PATH,
    output_dir: Path = OUTPUT_DIR,
    out_db_path: Path = PREPROCESSED_DB_PATH,
    report_path: Path = REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
    cfg: MachineConfig | None = None,
) -> None:
    """Execute the complete Phase 2 Data Preprocessing pipeline."""
    cfg = cfg or MachineConfig()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading raw database (read-only): {raw_db_path}")
    raw_tables, raw_meta = load_raw_database_readonly(raw_db_path)
    raw_val = validate_raw_inputs(raw_tables, cfg)
    if raw_val["total_unexpected_nulls"] > 0 or raw_val["total_range_violations"] > 0:
        raise RuntimeError(f"Unexpected raw data violations detected: {raw_val}")

    print("2. Optimizing data types...")
    opt_tables, opt_info = optimize_dtypes(raw_tables)

    print("3. Preprocessing timestamps & run boundaries...")
    runs_df = extract_run_boundaries(opt_tables["event"])
    dec_ts = assign_timestamps_and_runs(opt_tables["decision"], runs_df)
    hit_ts = assign_timestamps_and_runs(opt_tables["sensor_hit"], runs_df)
    evt_ts = assign_timestamps_and_runs(opt_tables["event"], runs_df)

    print("4. Reconstructing leak-free machine operational state timeline...")
    plc_parsed = parse_plc_counters(evt_ts)
    ms_df, ms_summary = build_machine_state_timeline(evt_ts, runs_df)

    print("5. Performing backward-only temporal alignment...")
    dec_aligned = align_machine_state_backward(dec_ts, ms_df)
    hit_aligned = align_machine_state_backward(hit_ts, ms_df)

    print("6. Analyzing cup-index wrap-around behavior...")
    cup_info = analyze_cup_wraparound(dec_aligned, hit_aligned, cfg)

    print(f"7. Writing preprocessed SQLite database: {out_db_path}")
    out_meta = write_preprocessed_database(out_db_path, dec_aligned, hit_aligned, evt_ts, ms_df)

    print("8. Running automated validation & future-event perturbation test...")
    pert_res = run_future_event_perturbation_test(dec_aligned, hit_aligned, evt_ts, runs_df)
    val_df = validate_preprocessed_database(raw_tables, out_db_path, cfg, runs_df, pert_res)

    print(f"9. Generating 4 essential figures in {figures_dir}...")
    figures = generate_figures(opt_info, raw_meta, out_meta, ms_df, ms_summary, dec_aligned, figures_dir)

    print(f"10. Writing preprocessing report: {report_path}")
    report_md = build_preprocessing_report(
        raw_meta, out_meta, raw_val, opt_info, runs_df, ms_summary, plc_parsed,
        cup_info, dec_aligned, hit_aligned, val_df, cfg, figures,
    )
    report_path.write_text(report_md, encoding="utf-8")

    print("\nPhase 2 Data Preprocessing complete. All validation checks PASSED.")
    print(f"  Database : {out_db_path} ({out_meta['size_bytes'] / (1024**2):.2f} MB)")
    print(f"  Figures  : {len(figures)} files in {figures_dir}")
    print(f"  Report   : {report_path}")


def main() -> None:
    """Run Phase 2 Data Preprocessing using the configured project paths."""
    run_preprocessing()


if __name__ == "__main__":
    main()
