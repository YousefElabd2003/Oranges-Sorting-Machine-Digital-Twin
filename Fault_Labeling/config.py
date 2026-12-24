"""Configuration and reusable machine geometry for Phase 3 — Physics-Based Fault Labeling."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from Preprocessing.config import MachineConfig  # noqa: E402


# ---------------------------------------------------------------------------
# Paths (resolved independently of current working directory)
# ---------------------------------------------------------------------------
OUTPUT_DIR = BASE_DIR / "outputs_4h"
PREPROCESSED_DB_PATH = OUTPUT_DIR / "preprocessed_4h.db"
FAULT_LABELS_DB_PATH = OUTPUT_DIR / "fault_labels_4h.db"
REPORT_PATH = OUTPUT_DIR / "fault_labeling_report.md"
FIGURES_DIR = OUTPUT_DIR / "figures" / "Fault_Labeling"


@dataclass(frozen=True)
class FaultLabelingConfig:
    """Configurable physics-based matching and observation-window parameters.

    All machine geometry values are reused from `Preprocessing.config.MachineConfig`
    and treated as documented assumptions rather than verified physical measurements.
    """

    machine: MachineConfig = field(default_factory=MachineConfig)
    # Principled physical tolerance combining ~1 cup decision-offset uncertainty,
    # ~1.5-2 cups piecewise-constant 5s belt-speed telemetry integration uncertainty,
    # and timing jitter, while remaining << 2047 cups (one full wrap-around cycle).
    distance_tolerance_cups: float = 4.0
    sensitivity_tolerances_cups: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0)
    labeling_version: str = "phase3_v1.0"

    @property
    def expected_decision_to_sensor_cups(self) -> float:
        """Expected travel distance in cups from decision point to lane-end sensor (110 - 4 = 106)."""
        return float(self.machine.lane_end_sensor_offset_cups - self.machine.decision_offset_cups)

    @property
    def min_plausible_distance_cups(self) -> float:
        return self.expected_decision_to_sensor_cups - self.distance_tolerance_cups

    @property
    def max_plausible_distance_cups(self) -> float:
        return self.expected_decision_to_sensor_cups + self.distance_tolerance_cups

    def expected_decision_to_outlet_cups(self, outlet: int) -> float:
        """Expected travel distance in cups from decision point to outlet k."""
        return float(
            self.machine.outlet1_offset_cups
            + self.machine.outlet_step_cups * (outlet - 1)
            - self.machine.decision_offset_cups
        )
