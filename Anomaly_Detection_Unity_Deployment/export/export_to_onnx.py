# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "joblib>=1.4",
#     "numpy>=2.0",
#     "onnx>=1.16",
#     "packaging>=24.0",
#     "scikit-learn==1.10.0",
#     "skl2onnx>=1.17",
# ]
# ///
"""Export ONLY the trained Rev. 3 IsolationForest to ONNX (zero retraining, zero scaler/imputer ops)
and emit `config/deployment_config.json` with exact preprocessing, geometry, and detector parameters.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import onnx
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

DEPLOY_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = DEPLOY_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(PROJECT_DIR / "Anomaly_Detection") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "Anomaly_Detection"))

from Anomaly_Detection.config import PEER_DETECTOR_FEATURES, SolenoidAnomalyConfig  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main() -> None:
    models_src = PROJECT_DIR / "outputs_4h" / "models"
    if_path = models_src / "if_solenoid.joblib"
    scaler_path = models_src / "scaler_solenoid.joblib"
    manifest_path = models_src / "detector_manifest.json"

    out_models_dir = DEPLOY_DIR / "models"
    out_config_dir = DEPLOY_DIR / "config"
    out_models_dir.mkdir(parents=True, exist_ok=True)
    out_config_dir.mkdir(parents=True, exist_ok=True)

    print("Loading frozen Rev. 3 artifacts (read-only, zero retraining)...")
    if_sha_before = _sha256(if_path)
    sc_sha_before = _sha256(scaler_path)

    if_model = joblib.load(if_path)
    scaler_art = joblib.load(scaler_path)
    det_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = SolenoidAnomalyConfig()

    features = list(scaler_art["features"])
    assert tuple(features) == PEER_DETECTOR_FEATURES, f"Feature mismatch: {features} vs {PEER_DETECTOR_FEATURES}"
    n_features = len(features)

    # Export ONLY IsolationForest (no RobustScaler / Imputer ops inside ONNX graph!)
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        if_model,
        initial_types=initial_type,
        target_opset={"": 15, "ai.onnx.ml": 3},
        options={id(if_model): {"score_samples": False}},
    )
    onnx.checker.check_model(onnx_model)

    # Verify zero Scaler or Imputer ops inside ONNX graph
    op_types = sorted({n.op_type for n in onnx_model.graph.node})
    forbidden = [op for op in op_types if op in ("Scaler", "Imputer")]
    if forbidden:
        raise RuntimeError(f"Unexpected preprocessing ops inside IF-only ONNX graph: {forbidden}")

    onnx_out_path = out_models_dir / "if_solenoid.onnx"
    onnx_out_path.write_bytes(onnx_model.SerializeToString())

    # Verify source joblib hashes unchanged
    assert _sha256(if_path) == if_sha_before
    assert _sha256(scaler_path) == sc_sha_before

    # Build unified deployment_config.json matching Python Rev. 3 exactly
    scaler_obj = scaler_art["scaler"]
    medians = [float(scaler_art["medians"][f]) for f in features]
    center = [float(v) for v in scaler_obj.center_.tolist()]
    scale = [float(v) for v in scaler_obj.scale_.tolist()]

    deployment_config = {
        "pipeline_version": cfg.pipeline_version,
        "random_state": cfg.random_state,
        "machine": {
            "n_lanes": cfg.machine.n_lanes,
            "outlets_per_lane": cfg.machine.outlets_per_lane,
            "total_solenoids": cfg.machine.total_solenoids,
            "cup_index_min": cfg.machine.cup_index_min,
            "cup_index_max": cfg.machine.cup_index_max,
            "nominal_belt_speed_cps": cfg.machine.nominal_belt_speed_cps,
            "decision_offset_cups": cfg.machine.decision_offset_cups,
            "lane_end_sensor_offset_cups": cfg.machine.lane_end_sensor_offset_cups,
            "expected_decision_to_sensor_cups": float(
                cfg.machine.lane_end_sensor_offset_cups - cfg.machine.decision_offset_cups
            ),
            "distance_tolerance_cups": 4.0,
            "pruning_safety_margin_cups": 10.0,
        },
        "streaming": {
            "default_max_lateness_ms": 2000,
            "update_step_s": cfg.update_step_s,
            "window_short_s": cfg.window_short_s,
            "window_primary_s": cfg.window_primary_s,
            "window_long_s": cfg.window_long_s,
            "reference_period_s": cfg.reference_period_s,
        },
        "gating": {
            "min_obs_1m": cfg.min_obs_1m,
            "min_obs_5m": cfg.min_obs_5m,
            "min_obs_15m": cfg.min_obs_15m,
            "min_total_obs": cfg.min_total_obs,
            "min_history_bins": cfg.min_history_bins,
            "min_mad_floor": cfg.min_mad_floor,
            "mad_p_floor": cfg.mad_p_floor,
            "operational_freq_z_thresh": cfg.operational_freq_z_thresh,
        },
        "preprocessing": {
            "peer_features": features,
            "medians": medians,
            "scaler_center": center,
            "scaler_scale": scale,
            "single_pass_in_csharp": True,
        },
        "rule_based": {
            "warn_rate": cfg.rule_warn_rate,
            "warn_wilson_lb": cfg.rule_warn_wilson_lb,
            "crit_rate": cfg.rule_crit_rate,
            "crit_wilson_lb": cfg.rule_crit_wilson_lb,
        },
        "cusum": {
            "fleet_mu_prior": float(det_manifest["fleet_mu_prior"]),
            "mu_floor": cfg.cusum_mu_floor,
            "self_baseline_max_mu": cfg.self_baseline_max_mu,
            "slack_k": cfg.cusum_slack_k,
            "warn_h": cfg.cusum_warn_h,
            "crit_h": cfg.cusum_crit_h,
            "cap": cfg.cusum_cap,
        },
        "isolation_forest": {
            "onnx_model_file": "if_solenoid.onnx",
            "onnx_input_name": onnx_model.graph.input[0].name,
            "onnx_output_names": [o.name for o in onnx_model.graph.output],
            "sklearn_offset": float(if_model.offset_),
            "score_transform": "negate_decision_function",
            "thresholds": det_manifest["if_thresholds"],
        },
        "fusion_and_persistence": {
            "weight_rule": cfg.weight_rule,
            "weight_cusum": cfg.weight_cusum,
            "weight_if": cfg.weight_if,
            "persist_duration_s": cfg.persist_duration_s,
            "persist_min_distinct_obs": cfg.persist_min_distinct_obs,
            "persist_min_distinct_misses_warn": cfg.persist_min_distinct_misses_warn,
            "persist_min_distinct_misses_crit": cfg.persist_min_distinct_misses_crit,
            "fusion_crit_min_rate_5m": cfg.fusion_crit_min_rate_5m,
            "initiating_bin_included_once": True,
            "reset_pending_on_clear": True,
        },
        "recovery": {
            "duration_s": cfg.recovery_duration_s,
            "min_distinct_obs": cfg.recovery_min_distinct_obs,
            "rate_thresh": cfg.recovery_rate_thresh,
            "stale_evidence_s": cfg.stale_evidence_s,
            "inactivity_advances_recovery": False,
        },
        "source_artifacts_sha256": {
            "if_solenoid.joblib": if_sha_before,
            "scaler_solenoid.joblib": sc_sha_before,
            "if_solenoid.onnx": _sha256(onnx_out_path),
        },
    }

    cfg_out_path = out_config_dir / "deployment_config.json"
    cfg_out_path.write_text(json.dumps(deployment_config, indent=2), encoding="utf-8")

    print(f"Exported standalone IF-only ONNX: {onnx_out_path} ({onnx_out_path.stat().st_size:,} bytes)")
    print(f"ONNX operators: {op_types}")
    print(f"ONNX inputs:  {[i.name for i in onnx_model.graph.input]}")
    print(f"ONNX outputs: {[o.name for o in onnx_model.graph.output]}")
    print(f"Wrote config: {cfg_out_path}")


if __name__ == "__main__":
    main()
