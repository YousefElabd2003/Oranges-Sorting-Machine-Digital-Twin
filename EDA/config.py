"""Centralized configuration constants and documented machine metadata for Phase 1 EDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Project Paths (resolved relative to EDA/ subdirectory)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "feed2.db"
OUTPUT_DIR = BASE_DIR / "outputs_4h"
FIGURES_DIR = OUTPUT_DIR / "figures" / "EDA"
REPORT_PATH = OUTPUT_DIR / "eda_report.md"

# ---------------------------------------------------------------------------
# Documented Machine Configuration (from project README.md)
# ---------------------------------------------------------------------------
EXPECTED_LANES = list(range(1, 7))
EXPECTED_OUTLETS = list(range(1, 25))
EXPECTED_SOLENOIDS = list(range(1, 145))
EXPECTED_CUP_MIN = 1
EXPECTED_CUP_MAX = 2047
NOMINAL_BELT_SPEED_CPS = 8.0
EXPECTED_STATUSES = {
    0: "Graded",
    1: "No grade",
    2: "Seen too few times",
    3: "Lost",
}

TABLE_METADATA: dict[str, dict[str, Any]] = {
    "decision": {
        "purpose": "One row per fruit tracked by the vision system, recording measurements, grading outcome, and requested outlet/solenoid.",
        "columns": {
            "id": ("Monotonically increasing primary key (poll cursor)", "index"),
            "t_ms": ("Decision timestamp (Unix epoch milliseconds, UTC)", "ms"),
            "run_start": ("ISO-8601 UTC start timestamp of the machine run", "ISO-8601 UTC"),
            "lane": ("Sorter lane number (1–6)", "lane ID"),
            "cup_index": ("Cup index at entry line (1–2047, wrapping)", "cup index"),
            "status": ("Decision status: 0=Graded, 1=No grade, 2=Seen too few times, 3=Lost", "code"),
            "outlet": ("Assigned outlet (1–24); 0 = not ejected (rides to lane end)", "outlet ID"),
            "solenoid": ("Assigned solenoid (lane-1)*24 + outlet (1–144); NULL if outlet=0", "solenoid ID"),
            "grade": ("Assigned fruit grade name; NULL when status != 0", "category"),
            "diameter_mm": ("Estimated fruit diameter; NULL when lost (status=3)", "mm"),
            "hue": ("Fruit surface color hue (0=red ... 120=green); NULL when lost", "degrees"),
            "blemish": ("Fraction of fruit surface with blemish (0–1); NULL when lost", "fraction (0–1)"),
            "mould_rot": ("Binary indicator of mould/rot (0/1); NULL when lost", "binary (0/1)"),
            "skin_cracks": ("Binary indicator of skin cracks (0/1); NULL when lost", "binary (0/1)"),
        },
    },
    "sensor_hit": {
        "purpose": "Raw lane-end optical sensor triggers recorded whenever a cup reaches the end of a lane (110 cups past entry) still holding a fruit.",
        "columns": {
            "id": ("Monotonically increasing primary key", "index"),
            "t_ms": ("Sensor trigger timestamp (Unix epoch milliseconds, UTC)", "ms"),
            "lane": ("Lane where the lane-end sensor triggered (1–6)", "lane ID"),
            "cup_index": ("Cup index detected as occupied at the lane end (1–2047)", "cup index"),
        },
    },
    "event": {
        "purpose": "Machine-level operational telemetry and lifecycle events (run start/stop, belt speed, encoder faults, and PLC counters).",
        "columns": {
            "id": ("Monotonically increasing primary key", "index"),
            "t_ms": ("Event timestamp (Unix epoch milliseconds, UTC)", "ms"),
            "kind": ("Event category: run_start, run_stop, belt_speed, encoder_fault, plc_counters", "category"),
            "lane": ("Optional lane identifier (NULL for machine-wide events)", "lane ID"),
            "value": ("Numeric payload (cups/s for belt_speed; 1/0 for encoder_fault)", "cups/s or flag"),
            "text": ("Text/JSON payload (PLC run totals for plc_counters)", "JSON string"),
        },
    },
}
