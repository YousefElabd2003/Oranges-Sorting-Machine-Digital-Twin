"""Centralized machine geometry, operating parameters, and paths for Phase 2 Data Preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MachineConfig:
    """Configurable sorter geometry and operating parameters (no hardcoded logic)."""

    n_lanes: int = 6
    n_cameras: int = 6
    outlets_per_lane: int = 24
    cup_index_min: int = 1
    cup_index_max: int = 2047
    nominal_belt_speed_cps: float = 8.0
    cup_pitch_m: float = 0.12
    decision_offset_cups: int = 4
    outlet1_offset_cups: int = 12
    outlet_step_cups: int = 4
    lane_end_sensor_offset_cups: int = 110
    valid_statuses: tuple[int, ...] = (0, 1, 2, 3)

    @property
    def total_solenoids(self) -> int:
        return self.n_lanes * self.outlets_per_lane

    @property
    def lanes(self) -> list[int]:
        return list(range(1, self.n_lanes + 1))

    @property
    def outlets(self) -> list[int]:
        return list(range(1, self.outlets_per_lane + 1))


# ---------------------------------------------------------------------------
# Project Paths (resolved relative to Preprocessing/ subdirectory)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DB_PATH = BASE_DIR / "feed2.db"
OUTPUT_DIR = BASE_DIR / "outputs_4h"
FIGURES_DIR = OUTPUT_DIR / "figures" / "Preprocessing"
PREPROCESSED_DB_PATH = OUTPUT_DIR / "preprocessed_4h.db"
REPORT_PATH = OUTPUT_DIR / "preprocessing_report.md"
