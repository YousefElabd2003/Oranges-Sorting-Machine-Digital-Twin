# Solenoid-Level Anomaly Detection — Standalone Offline Unity Deployment

Standalone, offline C# + ONNX Runtime deployment of the validated **Rev. 3 Solenoid-Level Anomaly Detection** system for the industrial orange sorting Digital Twin.

- **No running Python server** at runtime.
- **No manually generated intermediate databases** (`preprocessed_4h.db` or `fault_labels_4h.db`) required during deployed operation.
- Accepts raw sorting-line streams (`event`, `decision`, `sensor_hit`) directly and continuously outputs ranked anomaly statuses (`CRITICAL`, `WARNING`, `NORMAL`, `INSUFFICIENT_DATA`) and explanations for all **144 configured solenoids**.

---

## 1. Quick Start — Unity Integration (Drop-In Package)

Copy the contents of `unity_package/` directly into your Unity project's `Assets/` folder:

```text
Assets/
├── Plugins/
│   ├── Managed/          # SolenoidAnomalyCore.dll, Microsoft.ML.OnnxRuntime.dll, System.Text.Json.dll, ...
│   └── x86_64/
│       ├── Windows/onnxruntime.dll       # Set platform = Standalone Windows x86_64 (Editor + Player)
│       └── Linux/libonnxruntime.so       # Set platform = Standalone Linux x86_64 (Editor + Player)
├── Scripts/SolenoidAD/   # SolenoidAnomalyService.cs, SolenoidVisualBinding.cs, SolenoidDebugPanel.cs, link.xml
└── StreamingAssets/SolenoidAD/
    ├── if_solenoid.onnx                  # Exported Isolation Forest ONLY (zero Scaler/Imputer ops)
    └── deployment_config.json            # Machine geometry, RobustScaler params, thresholds, persistence rules
```

### Unity Project Setup Checklist
1. **Player Settings:** Set **API Compatibility Level** to **`.NET Standard 2.1`** (Unity `2022.3 LTS` or `6000.x`).
2. **Native Plugin Inspector Settings:**
   - Select `Assets/Plugins/x86_64/Windows/onnxruntime.dll` → enable **Editor** + **Standalone** → OS: **Windows**, CPU: **x86_64**.
   - Select `Assets/Plugins/x86_64/Linux/libonnxruntime.so` → enable **Editor** + **Standalone** → OS: **Linux**, CPU: **x86_64**.
3. **BCL Shim Note (if Unity reports duplicate assembly errors):** Unity 2022.3+ may already include `System.Buffers.dll`, `System.Memory.dll`, `System.Numerics.Vectors.dll`, or `System.Runtime.CompilerServices.Unsafe.dll`. If Unity flags duplicates on import, remove only those four duplicate files from `Assets/Plugins/Managed/` while keeping `SolenoidAnomalyCore.dll`, `Microsoft.ML.OnnxRuntime.dll`, `System.Text.Json.dll`, `System.Text.Encodings.Web.dll`, `Microsoft.Bcl.AsyncInterfaces.dll`, and `System.Threading.Tasks.Extensions.dll`.
4. **Scene Wiring:**
   - Create an empty GameObject (e.g., `SolenoidAnomalyManager`) and attach `SolenoidAnomalyService` (and optionally `SolenoidDebugPanel` — toggle with `F8`).
   - Attach `SolenoidVisualBinding` to each 3D solenoid mesh and assign its `solenoidId` (`1..144`) or `(lane, outlet)`.
5. **Feed Live Data from Any Thread:**
   ```csharp
   SolenoidAnomalyService.Instance.SubmitEvent(new RawEvent(id, tMs, kind, lane, value, text));
   SolenoidAnomalyService.Instance.SubmitDecision(new RawDecision(id, tMs, runStartIso, lane, cupIndex, status, outlet, solenoid));
   SolenoidAnomalyService.Instance.SubmitSensorHit(new RawSensorHit(id, tMs, lane, cupIndex));
   ```
   During idle periods or simulated playback, call `AdvanceClock(currentEventTimeMs)` on the main thread; at production run end, call `FlushRunEnd(runEndTMs)`.

---

## 2. Local Build, Export & Validation Commands

Run all commands from the project root (`AI_Models1/`):

```powershell
# 1. (Optional) Re-export ONNX model & verify Sentis / ONNX Runtime compatibility
#    Uses isolated PEP 723 uv environment (root .venv is never modified)
uv run Anomaly_Detection_Unity_Deployment/export/export_to_onnx.py
uv run Anomaly_Detection_Unity_Deployment/export/verify_onnx_compatibility.py

# 2. Build pure netstandard2.1 C# core library
dotnet build Anomaly_Detection_Unity_Deployment/src/SolenoidAnomalyCore/SolenoidAnomalyCore.csproj -c Release

# 3. Run 8 streaming edge-case unit tests + full 4-hour feed2.db replay (Mode A & Mode B)
dotnet run --project Anomaly_Detection_Unity_Deployment/replay/SolenoidReplayValidator/SolenoidReplayValidator.csproj -c Release

# 4. Run stage-by-stage Python Rev. 3 vs. C# parity verification
.\.venv\Scripts\python.exe Anomaly_Detection_Unity_Deployment/validation/compare_with_python.py
```

---

## 3. Architecture & Runtime Decisions

- **Inference Runtime (`Microsoft.ML.OnnxRuntime` C# Offline):** Automated operator audit (`verify_onnx_compatibility.py`) confirmed that Unity Sentis does **not** support `ai.onnx.ml:TreeEnsembleRegressor` or `ai.onnx.ml:LabelEncoder` required by `sklearn.ensemble.IsolationForest`. Rather than retraining or replacing the validated model, the deployment uses offline **ONNX Runtime (`1.20.1`)** for C#.
- **Single-Pass Imputation & Scaling:** `if_solenoid.onnx` (`866 KB`) contains **only** the trained Isolation Forest (`opset 15`, `ai.onnx.ml 3`, zero Scaler/Imputer ops). Missing-value median imputation and `RobustScaler` `(x - center) / scale` are applied **exactly once** in `SolenoidFeatureEngine.BuildScaledBatchForOnnx()`, using the exact parameters exported to `config/deployment_config.json`.
- **Streaming Event-Time Policy:**
  - Deterministic ordering `(t_ms, kind_priority, id)` with `Event < Decision < SensorHit` and per-stream ID deduplication.
  - Configurable `max_lateness_ms` watermark (`W_event = max_seen_t_ms - max_lateness_ms`; default `2000 ms` live, `0 ms` exact offline replay) prevents premature `no_observed_miss` finalization when sensor feedback arrives late.
  - Pending ejection decisions are pruned strictly by **cumulative belt travel** (`> 110 + 50 = 160 cups`), never wall-clock time, so conveyor stops of arbitrary duration never corrupt labels.
  - Overlapping 10-second rolling updates (`1m / 5m / 15m` cohorts) use **disjoint 10-second incremental bins** for CUSUM and distinct-event persistence (initiating observation counted once; pending counters reset on clear; inactivity never advances recovery).

---

## 4. Measured Validation & Performance Results

All results below were **measured** on the full 4-hour `feed2.db` dataset (`600,901` raw records: `2,888` events, `573,564` decisions, `24,449` sensor hits):

### Python Rev. 3 vs. C# Streaming Parity (`validation/parity_summary.json`)
| Pipeline Stage | Verified Scope | Result |
|---|---|---|
| Stage 1: Machine State & Belt Position | 2,882 state points | **PASS** — `state_exact=True`, `max_pos_diff = 0.000e+00 cups` |
| Stage 2: Physics Sensor-Hit Matching | 24,449 sensor hits | **PASS** — `status_exact=True`, `decision_id_exact=True`, `0` mismatches |
| Stage 3: Ejection Outcomes & Delayed Labels | 562,962 ejection requests | **PASS** — `label_exact=True` (`0` diffs), `max_obs_t_diff = 0 ms` |
| Stage 4: Rolling Features, CUSUM & ONNX IF | 165,680 valid 10s updates | **PASS** — `miss_rate_5m`, `peer_mad_zscore_5m`, `cusum_fleet_s`, `cusum_self_s` max diff `0.00e+00`; ONNX IF max diff `2.09e-07`; **`0` update status mismatches** |
| Stage 5: Final 144-Solenoid Rankings | All 144 configured solenoids | **PASS** — **100% exact** `current_anomaly_status`, `historical_max_severity`, `operational_anomaly_flag`, and `first_flagged_t_ms` (`CRITICAL=3`, `WARNING=1`, `NORMAL=128`, `INSUFFICIENT_DATA=12`) |
| Live Lateness Buffer (`max_lateness_ms=2000`) | All 144 configured solenoids | **PASS** — **100% exact** status & count agreement with `max_lateness_ms=0` |
| Determinism (Pass 1 vs. Pass 2) | Full 4-hour replay | **PASS** — Bit-for-bit identical rankings |
| Streaming Edge-Case Unit Tests | 8 synthetic scenarios | **8/8 PASS** (30m stop survival, late hit within watermark, identical-timestamp ordering, ambiguity + run-end right-censoring, duplicate IDs, non-double-counting, pending reset on clear, inactivity recovery guard) |

### Actual Measured Performance (`validation/replay_metrics.json`)
| Metric | Measured Value |
|---|---|
| Full 4-hour `feed2.db` replay wall time (600,901 records) | **108.52 s** (`5,537 records/s`) |
| ONNX Runtime batch inference latency (up to 132 active solenoids / tick) | **mean 15.77 ms** \| p50 `15.25 ms` \| p95 `18.04 ms` \| p99 `27.44 ms` \| max `50.57 ms` |
| Full 10-second update tick latency (features + scaling + ONNX + CUSUM + fusion) | **mean 16.85 ms** \| p50 `16.28 ms` \| p95 `19.54 ms` \| p99 `29.21 ms` \| max `57.67 ms` |
| Process peak working set / managed heap (full 4h replay with history recording) | **451.5 MB** peak working set (`342 MB` managed) |

> **Latency note:** A 10-second update tick takes `~16.85 ms` on average (`0.17%` of the `10,000 ms` update budget). Because `p99` reaches `29.2 ms` (above a single `16.6 ms` 60 FPS frame), production Unity scenes with strict frame budgets may optionally offload `AdvanceTo()` to a dedicated worker thread if desired, while keeping `OnRankingsUpdated` marshaled back to the main thread.

---

## 5. Verification Scope & In-Unity Smoke-Test Checklist

> **Important Distinction:** The automated checks above verify `.NET Standard 2.1` compilation, native `onnxruntime.dll` P/Invoke execution on Windows x86_64, 8 streaming edge-case tests, and 100% parity with Python Rev. 3 via the standalone `.NET 8` CLI harness. **Actual execution inside the Unity Editor and compiled Unity Players (Mono and IL2CPP) cannot be executed in this headless CLI environment and must be smoke-tested in your target Unity project:**

- [ ] Import `unity_package/` into target Unity project (`2022.3 LTS` or `6000.x`, `.NET Standard 2.1`) with zero compiler errors.
- [ ] Verify `SolenoidAnomalyService` loads `StreamingAssets/SolenoidAD/if_solenoid.onnx` and `deployment_config.json` in Unity Editor Play Mode on Windows x86_64 (and Linux x86_64 if targeting Linux).
- [ ] Confirm `SolenoidVisualBinding` updates 3D solenoid colors (`#0D9488`, `#D97706`, `#DC2626`, `#94A3B8`) without per-frame material leaks.
- [ ] Build and smoke-test a standalone **IL2CPP** Player to verify `link.xml` preserves `SolenoidAnomalyCore`, `Microsoft.ML.OnnxRuntime`, and `System.Text.Json`.

---

## 6. Folder Structure

```text
Anomaly_Detection_Unity_Deployment/
├── README.md
├── config/deployment_config.json
├── export/
│   ├── export_to_onnx.py
│   └── verify_onnx_compatibility.py
├── models/
│   ├── if_solenoid.onnx
│   └── onnx_export_manifest.json
├── src/SolenoidAnomalyCore/          # Pure netstandard2.1 C# streaming library
├── unity/                            # Unity MonoBehaviours + link.xml
├── unity_package/                    # Complete drop-in Assets/ package (DLLs, native libs, model, config, scripts)
├── replay/SolenoidReplayValidator/   # Standalone .NET 8 feed2.db replay & unit-test CLI
└── validation/
    ├── compare_with_python.py
    ├── parity_summary.json
    └── replay_metrics.json
```

---

## 7. Scientific & Operational Limitations

- Detected anomalies reflect **abnormal observed missed-ejection behavior** at the lane-end sensor, not confirmed physical solenoid coil failure or verified wrong-outlet landing.
- A `NORMAL` status indicates no sustained missed-ejection anomaly was observed; it does not confirm that every orange reached its intended outlet.
- Thresholds and the exported Isolation Forest were calibrated on the single 4-hour `feed2.db` recording and should be validated on independent production runs before unattended operational alerting.
