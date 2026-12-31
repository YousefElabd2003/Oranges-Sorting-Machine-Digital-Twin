# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "joblib>=1.4",
#     "numpy>=2.0",
#     "onnx>=1.16",
#     "onnxruntime>=1.18",
#     "pandas>=2.2",
#     "scikit-learn==1.10.0",
# ]
# ///
"""Audit Unity Sentis operator compatibility and verify numerical parity between
Python `if_solenoid.joblib` and `models/if_solenoid.onnx` via ONNX Runtime.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd

DEPLOY_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = DEPLOY_DIR.parent


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _status(score: np.ndarray, warn: float, crit: float) -> np.ndarray:
    out = np.full(len(score), "NORMAL", dtype=object)
    out[score >= warn] = "WARNING"
    out[score >= crit] = "CRITICAL"
    return out


def main() -> None:
    onnx_path = DEPLOY_DIR / "models" / "if_solenoid.onnx"
    cfg_path = DEPLOY_DIR / "config" / "deployment_config.json"
    if_path = PROJECT_DIR / "outputs_4h" / "models" / "if_solenoid.joblib"
    scaler_path = PROJECT_DIR / "outputs_4h" / "models" / "scaler_solenoid.joblib"
    sol_db_path = PROJECT_DIR / "outputs_4h" / "solenoid_anomalies_4h.db"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # 1. Programmatic Unity Sentis operator compatibility audit
    opsets = {op.domain or "ai.onnx": int(op.version) for op in onnx_model.opset_import}
    nodes_info: list[dict[str, str]] = []
    domains_used: set[str] = set()
    ops_used: set[str] = set()
    sentis_unsupported: list[str] = []

    for node in onnx_model.graph.node:
        dom = node.domain or "ai.onnx"
        domains_used.add(dom)
        ops_used.add(f"{dom}:{node.op_type}")
        nodes_info.append({"domain": dom, "op_type": node.op_type, "name": node.name})
        if dom == "ai.onnx.ml" or node.op_type in ("TreeEnsembleRegressor", "TreeEnsembleClassifier", "TreeEnsemble"):
            sentis_unsupported.append(f"{dom}:{node.op_type}")

    has_scaler_or_imputer = any(n["op_type"] in ("Scaler", "Imputer") for n in nodes_info)
    sentis_compatible = len(sentis_unsupported) == 0

    # 2. Load Python reference & ONNX Runtime session
    if_model = joblib.load(if_path)
    scaler_art = joblib.load(scaler_path)
    features = list(cfg["preprocessing"]["peer_features"])
    medians = np.array(cfg["preprocessing"]["medians"], dtype=np.float64)
    center = np.array(cfg["preprocessing"]["scaler_center"], dtype=np.float64)
    scale = np.array(cfg["preprocessing"]["scaler_scale"], dtype=np.float64)
    warn_t = float(cfg["isolation_forest"]["thresholds"]["warn"])
    crit_t = float(cfg["isolation_forest"]["thresholds"]["crit"])

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    score_out_name = "scores" if "scores" in out_names else out_names[-1]

    def _preprocess(mat_raw: np.ndarray) -> np.ndarray:
        imp = np.where(np.isfinite(mat_raw), mat_raw, medians[None, :])
        return (imp - center[None, :]) / scale[None, :]

    # Synthetic edge cases + all valid rows from solenoid_anomalies_4h.db
    synth = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, 0.0, np.nan, 0.0, np.nan, 0.0],
            [0.05, 0.05, 0.05, 2.0, 0.0, 5.0],
            [0.25, 0.26, 0.25, 4.0, 0.01, 45.0],
            [1.0, 0.96, 0.95, 168.0, 0.05, 190.0],
        ],
        dtype=np.float64,
    )
    X_synth = _preprocess(synth)
    py_synth_df = if_model.decision_function(X_synth)
    py_synth_anom = -py_synth_df
    ort_synth_raw = np.asarray(sess.run([score_out_name], {in_name: X_synth.astype(np.float32)})[0], dtype=np.float64).ravel()

    # Detect exact sign/offset relation between ONNX `scores` and Python `-decision_function(X)`
    err_neg_df = float(np.max(np.abs((-ort_synth_raw) - py_synth_anom)))
    err_neg_ss = float(np.max(np.abs((-(ort_synth_raw - float(if_model.offset_))) - py_synth_anom)))
    if err_neg_df <= err_neg_ss:
        transform_mode = "negate_scores"
        def _to_anom(raw: np.ndarray) -> np.ndarray:
            return -raw
    else:
        transform_mode = "negate_scores_plus_offset"
        off = float(if_model.offset_)
        def _to_anom(raw: np.ndarray) -> np.ndarray:
            return -(raw - off)

    # Full dataset parity on all valid rows in solenoid_anomalies_4h.db
    con = sqlite3.connect(f"file:{sol_db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        cols_sql = ", ".join(features)
        df = pd.read_sql_query(
            f"SELECT solenoid_id, update_t_ms, {cols_sql}, if_score, if_raw_status "
            f"FROM solenoid_update_scores WHERE is_valid_5m = 1",
            con,
        )
    finally:
        con.close()

    X_raw = df[features].to_numpy(dtype=np.float64)
    X_scaled = _preprocess(X_raw)
    py_scores_db = df["if_score"].to_numpy(dtype=np.float64)
    py_scores_fresh = -if_model.decision_function(X_scaled)
    ort_raw = np.asarray(sess.run([score_out_name], {in_name: X_scaled.astype(np.float32)})[0], dtype=np.float64).ravel()
    ort_scores = _to_anom(ort_raw)

    diff_vs_db = np.abs(ort_scores - py_scores_db)
    diff_vs_fresh = np.abs(ort_scores - py_scores_fresh)
    py_st = _status(py_scores_db, warn_t, crit_t)
    ort_st = _status(ort_scores, warn_t, crit_t)
    n_flips = int(np.sum(py_st != ort_st))

    flip_examples: list[dict[str, Any]] = []
    if n_flips > 0:
        f_idx = np.flatnonzero(py_st != ort_st)[:10]
        for idx in f_idx:
            flip_examples.append(
                {
                    "solenoid_id": int(df["solenoid_id"].iat[idx]),
                    "update_t_ms": int(df["update_t_ms"].iat[idx]),
                    "py_score": float(py_scores_db[idx]),
                    "ort_score": float(ort_scores[idx]),
                    "abs_diff": float(diff_vs_db[idx]),
                    "py_status": str(py_st[idx]),
                    "ort_status": str(ort_st[idx]),
                }
            )

    # Update deployment_config.json with verified output name and exact transform mode
    cfg["isolation_forest"]["onnx_score_output_name"] = score_out_name
    cfg["isolation_forest"]["score_transform"] = transform_mode
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    manifest = {
        "onnx_file": "if_solenoid.onnx",
        "onnx_sha256": _sha256(onnx_path),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "opset_imports": opsets,
        "operators": sorted(ops_used),
        "has_scaler_or_imputer_inside_onnx": has_scaler_or_imputer,
        "unity_sentis_compatible": sentis_compatible,
        "unity_sentis_unsupported_ops": sorted(set(sentis_unsupported)),
        "selected_runtime": "Microsoft.ML.OnnxRuntime (C# offline)" if not sentis_compatible else "Unity Sentis",
        "onnx_input_name": in_name,
        "onnx_score_output_name": score_out_name,
        "score_transform": transform_mode,
        "parity_check": {
            "n_valid_rows_tested": int(len(df)),
            "max_abs_diff_vs_db": float(np.max(diff_vs_db)),
            "p99_abs_diff_vs_db": float(np.quantile(diff_vs_db, 0.99)),
            "mean_abs_diff_vs_db": float(np.mean(diff_vs_db)),
            "max_abs_diff_vs_fresh_py": float(np.max(diff_vs_fresh)),
            "raw_status_flips": n_flips,
            "raw_status_agreement_pct": round(100.0 * (1.0 - n_flips / len(df)), 6),
            "flip_examples": flip_examples,
        },
    }
    manifest_out = DEPLOY_DIR / "models" / "onnx_export_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== ONNX Compatibility & Parity Audit ===")
    print(f"Operators: {manifest['operators']}")
    print(f"Scaler/Imputer inside ONNX: {has_scaler_or_imputer}")
    print(f"Unity Sentis compatible: {sentis_compatible} (unsupported: {manifest['unity_sentis_unsupported_ops']})")
    print(f"Selected runtime: {manifest['selected_runtime']}")
    print(f"Score output: '{score_out_name}' | transform: '{transform_mode}'")
    print(f"Tested {len(df):,} valid rows from solenoid_anomalies_4h.db:")
    print(f"  max_abs_diff = {manifest['parity_check']['max_abs_diff_vs_db']:.3e}")
    print(f"  p99_abs_diff = {manifest['parity_check']['p99_abs_diff_vs_db']:.3e}")
    print(f"  raw_status_flips = {n_flips} ({manifest['parity_check']['raw_status_agreement_pct']:.6f}% agreement)")
    if flip_examples:
        print(f"  Sample flips: {flip_examples[:3]}")


if __name__ == "__main__":
    main()
