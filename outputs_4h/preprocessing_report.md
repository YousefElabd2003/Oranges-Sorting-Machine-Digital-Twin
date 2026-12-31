# Phase 2 — Data Preprocessing Report (`feed2.db` → `preprocessed_4h.db`)

- **Input Database (Read-Only):** `feed2.db` (56.43 MB, `PRAGMA integrity_check = ok`)
- **Output Database:** `outputs_4h/preprocessed_4h.db` (150.04 MB)
- **Reproduction Command:** `uv run Preprocessing/main.py`
- **Phase Scope:** Data Preprocessing only (type optimization, chronological ordering, wrap-around preparation, machine-state reconstruction, backward-only temporal alignment, and validation). No sensor-hit matching, fault labeling, feature engineering, or modeling was performed.

## 1. Preprocessing Objectives & Workflow

Transform the raw 4-hour SQLite telemetry (`feed2.db`) into a clean, chronologically ordered, time-aligned, and indexed SQLite database (`outputs_4h/preprocessed_4h.db`) ready for Phase 3 (Fault Labeling) and compatible with future real-time Digital Twin ingestion.

1. **Read-Only Ingestion & Raw Audit:** Open `feed2.db` via `file:feed2.db?mode=ro`, verify SQLite integrity, primary keys, duplicates, structural NULLs, and machine configuration.
2. **Data Type Optimization:** Apply compact, semantically accurate Pandas dtypes (nullable integers for `solenoid`, `mould_rot`, `skin_cracks`, `event.lane`; `float64` for exact measurement precision; categorical/string for labels).
3. **Timestamp & Run-Boundary Preprocessing:** Preserve `t_ms` and `id`, derive `timestamp_utc`, `run_id`, and `elapsed_time_s`, and sort deterministically by `(t_ms, id)`.
4. **Machine-State Timeline Reconstruction:** Build a strictly causal `machine_state` table from `event` (`run_start`, `run_stop`, `belt_speed`, `encoder_fault`), resolving simultaneous events deterministically by ascending `id` and integrating piecewise-constant belt movement.
5. **Backward-Only Temporal Alignment:** Align `machine_state` to `decision` and `sensor_hit` via `pd.merge_asof(..., by='run_id', direction='backward')`, preserving source event timestamps for auditability.
6. **Explicit SQLite Persistence & Automated Validation:** Write explicit schemas + indexes, reload from disk, and verify all invariants including a future-event perturbation test.

## 2. Input & Output Database Summary

| Metric | Value |
| --- | --- |
| Input Database | feed2.db (56.43 MB) |
| Output Database | outputs_4h/preprocessed_4h.db (150.04 MB, larger due to aligned context columns & 12 query indexes) |
| decision Rows (In → Out) | 573,564 → 573,564 |
| sensor_hit Rows (In → Out) | 24,449 → 24,449 |
| event Rows (In → Out) | 2,888 → 2,888 |
| machine_state Rows (Derived) | 2,882 |
| Verified Machine Runs | 1 (`2026-12-01T08:00:00.000Z` → `2026-12-01T12:00:08.000Z`, 14,408.0 s) |

## 3. Data Type Optimization & Memory Usage

### 3.1 Memory Usage Before vs. After Optimization

| Table | Before (MB) | After (MB) | Saved (MB) | Reduction % |
| --- | --- | --- | --- | --- |
| decision | 123.69 | 66.73 | 56.96 | 46.0% |
| sensor_hit | 0.7460 | 0.4430 | 0.3030 | 40.6% |
| event | 0.3830 | 0.2290 | 0.1540 | 40.2% |
| TOTAL | 124.82 | 67.41 | 57.41 | 46.0% |

### 3.2 Column Dtype Mapping

| Table | Column | Raw Dtype | Optimized Dtype |
| --- | --- | --- | --- |
| decision | id | int64 | int64 |
| decision | t_ms | int64 | int64 |
| decision | run_start | str | string |
| decision | lane | int64 | int8 |
| decision | cup_index | int64 | int16 |
| decision | status | int64 | int8 |
| decision | outlet | int64 | int8 |
| decision | solenoid | float64 | Int16 |
| decision | grade | str | category |
| decision | diameter_mm | float64 | float64 |
| decision | hue | float64 | float64 |
| decision | blemish | float64 | float64 |
| decision | mould_rot | float64 | Int8 |
| decision | skin_cracks | float64 | Int8 |
| sensor_hit | id | int64 | int64 |
| sensor_hit | t_ms | int64 | int64 |
| sensor_hit | lane | int64 | int8 |
| sensor_hit | cup_index | int64 | int16 |
| event | id | int64 | int64 |
| event | t_ms | int64 | int64 |
| event | kind | str | category |
| event | lane | object | Int8 |
| event | value | float64 | float64 |
| event | text | str | string |

*Note on Precision:* `diameter_mm`, `hue`, `blemish`, and `event.value` are retained as `float64` (SQLite `REAL`) so that zero floating-point rounding error is introduced during Pandas-to-SQLite conversion, while nullable integers (`Int8`/`Int16`) preserve SQLite `INTEGER` semantics and `NULL` values cleanly.

![Memory Usage Comparison](figures/Preprocessing/01_memory_usage_comparison.png)
*Figure 1 — Pandas in-memory footprint before and after dtype optimization (distinct from on-disk SQLite file size). Optimizing `decision` categorical/nullable-integer columns accounts for nearly all of the RAM savings while preserving full float64 measurement precision.*

## 4. Missing Values, Duplicates, Outliers & Configuration Validation

- **Structural Missing Values Preserved (0 unexpected NULLs):** All `0` unexpected-NULL checks passed. No `dropna()`, zero-filling, or mean/median/mode imputation was applied. `solenoid` and `grade` remain `NULL` exclusively when `status != 0` (10,602 rows), fruit measurements remain `NULL` exclusively when `status == 3` (1,742 rows), and `event.lane`/`event.value`/`event.text` retain their event-type-dependent NULLs.
- **Duplicates & Primary Keys:** All primary keys are unique (`decision`, `sensor_hit`, `event`). Exact duplicate rows (excluding `id`) = `0` across all three tables; logical duplicate `(t_ms, lane)` sensor hits = `0`.
- **Outliers & Abnormal Operating Conditions:** All `0` physical/domain range checks passed. Biological tail measurements and abnormal operating periods (Lane 3 tracking degradation, Lane 6 reduced feed, 11:00:00–11:00:08 UTC encoder fault stop, elevated raw sensor hits on Lanes 4–5) are **100% preserved** without smoothing or filtering.
- **Machine Configuration Verified:** 6 lanes, 24 outlets/lane (22 active; unused: `[21, 22]`), 132 active solenoids of 144, cup indices `(1, 2047)`, statuses `[0, 1, 2, 3]`, `solenoid = (lane - 1) * 24 + outlet` mismatches = `0`, `outlet == 0` non-NULL solenoid violations = `0`.

## 5. Timestamp Preprocessing & Run Boundaries

| run_id | run_start_t_ms | run_stop_t_ms | run_start_utc | run_stop_utc | duration_s |
| --- | --- | --- | --- | --- | --- |
| 1 | 1,796,112,000,000 | 1,796,126,408,000 | 2026-12-01T08:00:00.000Z | 2026-12-01T12:00:08.000Z | 14,408.00 |

- Original `t_ms` and `id` values were preserved without modification or renumbering.
- Added `timestamp_utc` (ISO-8601 UTC millisecond string), `run_id`, and `elapsed_time_s` (seconds since verified `run_start`) to all tables.
- Sorted all tables chronologically by `(t_ms, id)` and created composite `(t_ms, id)` indexes. Because SQLite does not guarantee physical storage order on unindexed reads, all downstream queries must explicitly use `ORDER BY t_ms, id`.

## 6. Cup-Index Wrap-Around Analysis & Proposed Phase 3 Tracking Method

### 6.1 Per-Lane Cup Progression (`decision`)

| Lane | Decision Rows | Wrap-Arounds (2047→1) | Same Consec. Cup | Max Step (cups) | Empty Cups Skipped | Total Cup Span | Est. Belt Span (cups) | Min Repeat Δt (s) | Median Repeat Δt (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 97,950 | 56 | 0 | 7 | 17,246 | 115,196 | 115,219.51 | 255.83 | 255.88 |
| 2 | 98,083 | 56 | 0 | 7 | 17,113 | 115,196 | 115,219.64 | 255.83 | 255.88 |
| 3 | 97,653 | 56 | 0 | 7 | 17,542 | 115,195 | 115,218.67 | 255.83 | 255.88 |
| 4 | 98,052 | 56 | 0 | 7 | 17,144 | 115,196 | 115,220.06 | 255.83 | 255.88 |
| 5 | 97,846 | 56 | 0 | 8 | 17,347 | 115,193 | 115,216.61 | 255.83 | 255.88 |
| 6 | 83,980 | 56 | 0 | 18 | 31,215 | 115,195 | 115,218.86 | 255.83 | 255.88 |

### 6.2 Per-Lane Cup Progression (`sensor_hit`)

| Lane | Sensor Hits | Unique Cups | Wrap-Arounds | Same Consec. Cup |
| --- | --- | --- | --- | --- |
| 1 | 1,481 | 1,050 | 56 | 0 |
| 2 | 3,189 | 1,661 | 56 | 0 |
| 3 | 3,626 | 1,720 | 56 | 0 |
| 4 | 7,222 | 2,011 | 56 | 0 |
| 5 | 7,642 | 2,000 | 56 | 0 |
| 6 | 1,289 | 971 | 56 | 0 |

- **Verified Observations:** Every lane completes **56 wrap-arounds** (`2047 → 1`) with **0** consecutive identical cup indices and spans ~115,195 cups (matching the estimated piecewise-constant belt movement of `115,224.80` cups within ~0.02%). Empty cups are naturally skipped (~17.1k–17.5k on Lanes 1–5; 31,215 on Lane 6 due to feed starvation, with a maximum gap of 17 empty cups / step of 18). Repeated observations of the same `(lane, cup_index)` are separated by ≥ `255.83 s` (expected full cycle `2047 / 8 = 255.875 s`), far longer than the nominal entry-to-lane-end transit time of `110 / 8 = 13.750 s`.
- **Proposed Wrap-Around-Safe Tracking Method for Phase 3 (Fault Labeling):**  
  For each `sensor_hit` row `(lane, cup_index, hit_t_ms, hit_belt_pos)` within a `run_id`, match to the **latest preceding** `decision` row with the same `(run_id, lane, cup_index)` where `decision.t_ms < hit_t_ms` (e.g., via `pd.merge_asof` on `t_ms` grouped by `(run_id, lane, cup_index)`, `direction='backward'`). Validate each candidate match using **belt-movement distance** `Δpos = hit_belt_pos - decision_belt_pos` (expected `≈ 110 - 4 = 106` cups, resilient to belt stops and speed fluctuations!) and verify `Δpos` lies within a tight physical tolerance around 106 cups (well below one full 2,047-cup wrap-around). No matching or fault labeling was performed in Phase 2.

![Cup-Index Wrap-Around](figures/Preprocessing/04_cup_index_wraparound.png)
*Figure 4 — Representative actual cup-index sequence on Lane 1 showing the clean wrap-around from 2047 back to 1 along with naturally skipped empty cups.*

## 7. Machine-State Reconstruction, Belt Movement & Temporal Alignment

### 7.1 Machine-State Timeline & Belt Movement Estimation
- Constructed `machine_state` (2,882 consolidated chronological state rows) from `run_start`, `run_stop`, `belt_speed`, and `encoder_fault`.
- **Simultaneous Events:** Resolved deterministically by applying events at identical `(run_id, t_ms)` in ascending `id` order (notably `id=2165` `belt_speed=8.00` followed by `id=2166` `belt_speed=7.97` at `1796122808000` ms).
- **Estimated Cumulative Belt Movement:** Piecewise-constant integration of `belt_speed_cps × Δt` yields **`115,224.80` cups** (vs. `115,200` theoretical cups at 8.0 cups/s × 14,400 active seconds — a +0.02% telemetry estimate difference). Strictly `0.0` cups added during `belt_speed == 0.0` stops. *This is a telemetry-derived estimate, not an exact encoder count.*
- **Encoder Fault Initialization:** Because the database contains no explicit `encoder_fault = 0` event at `run_start`, `encoder_fault_active` is preserved as **`NULL` (unknown)** prior to the first observed `encoder_fault` event (`2026-12-01T11:00:00.000Z`), avoiding unverified assumptions.
- **Machine Operating State (`machine_state`):** Kept separate from `encoder_fault_active` (`running`, `stopped`, `unknown`).

**Verified Encoder Fault Intervals:**

| run_id | start_t_ms | end_t_ms | start_utc | end_utc | duration_s |
| --- | --- | --- | --- | --- | --- |
| 1 | 1,796,122,800,000 | 1,796,122,808,000 | 2026-12-01T11:00:00.000Z | 2026-12-01T11:00:08.000Z | 8.0000 |

**Verified Belt Stop Intervals:**

| run_id | start_t_ms | end_t_ms | start_utc | end_utc | duration_s | type |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,796,122,800,000 | 1,796,122,808,000 | 2026-12-01T11:00:00.000Z | 2026-12-01T11:00:08.000Z | 8.0000 | mid_run_stop |
| 1 | 1,796,126,408,000 | 1,796,126,408,000 | 2026-12-01T12:00:08.000Z | 2026-12-01T12:00:08.000Z | 0.0000 | end_of_run_stop |

**Parsed PLC Counters (Audit Summary Only — Never Attached to Earlier Rows):**

| Event ID | Timestamp (UTC) | decisions_received | fires_sent | camera_triggers |
| --- | --- | --- | --- | --- |
| 2,887 | 2026-12-01T12:00:08.000Z | 562,962 | 562,683 | 691,200 |

![Belt Speed During Encoder Fault](figures/Preprocessing/02_belt_speed_during_encoder_fault.png)
*Figure 2 — Step-style belt-speed profile around the 8.0-second encoder fault and zero-speed belt stop (`11:00:00–11:00:08 UTC`), showing immediate drop to 0.0 cups/s and recovery to ~7.97 cups/s.*

![Estimated Belt Movement](figures/Preprocessing/03_estimated_belt_movement.png)
*Figure 3 — Estimated cumulative belt movement (derived from piecewise-constant `belt_speed` telemetry) across the zero-speed interval, demonstrating a strictly flat plateau (`Δposition = 0.00` cups) during the stop.*

### 7.2 New Columns Added & Definitions
| Column | Tables | Type | Definition |
| --- | --- | --- | --- |
| timestamp_utc | decision, sensor_hit, event, machine_state | TEXT (ISO-8601 UTC) | Timezone-aware UTC timestamp converted from `t_ms`. |
| run_id | decision, sensor_hit, event, machine_state | INTEGER | Verified machine run identifier (1-indexed) from `run_start`/`run_stop`. |
| elapsed_time_s | decision, sensor_hit, event, machine_state | REAL (seconds) | Elapsed wall-clock seconds since verified `run_start`. |
| belt_speed_cps | decision, sensor_hit, machine_state | REAL (cups/s) | Latest prior belt speed (backward-aligned within `run_id`). |
| belt_speed_event_t_ms | decision, sensor_hit, machine_state | INTEGER (ms) | Audit timestamp of the aligned `belt_speed` event (`<= t_ms`). |
| encoder_fault_active | decision, sensor_hit, machine_state | INTEGER (nullable) | Latest prior encoder fault state (`1`=fault, `0`=cleared, `NULL`=unknown before first event). |
| encoder_fault_event_t_ms | decision, sensor_hit, machine_state | INTEGER (nullable ms) | Audit timestamp of the aligned `encoder_fault` event (`<= t_ms`). |
| belt_stopped | decision, sensor_hit, machine_state | INTEGER (nullable) | `1` when `belt_speed_cps == 0.0` or `run_stop`, `0` when moving, `NULL` if unknown. |
| machine_state | decision, sensor_hit, machine_state | TEXT | Operating state (`running`, `stopped`, `unknown`), kept separate from encoder fault. |
| state_event_t_ms | decision, sensor_hit | INTEGER (ms) | Audit timestamp of the matched `machine_state` row (`<= t_ms`). |
| estimated_belt_position_cups | decision, sensor_hit, machine_state | REAL (cups) | Estimated cumulative belt movement from piecewise-constant prior belt speed. |

### 7.3 Representative Aligned Records

**Sample `decision` rows (first 3 & 3 right after encoder fault clearance):**

| id | t_ms | timestamp_utc | lane | cup_index | status | belt_speed_cps | encoder_fault_active | machine_state | state_event_t_ms | estimated_belt_position_cups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 1,796,112,000,526 | 2026-12-01T08:00:00.526Z | 4 | 1 | 0 | 8.0000 | NULL | running | 1,796,112,000,000 | 4.2080 |
| 3 | 1,796,112,000,541 | 2026-12-01T08:00:00.541Z | 3 | 1 | 0 | 8.0000 | NULL | running | 1,796,112,000,000 | 4.3280 |
| 1 | 1,796,112,000,555 | 2026-12-01T08:00:00.555Z | 1 | 1 | 0 | 8.0000 | NULL | running | 1,796,112,000,000 | 4.4400 |
| 426,795 | 1,796,122,808,020 | 2026-12-01T11:00:08.020Z | 2 | 423 | 0 | 7.9700 | 0 | running | 1,796,122,808,000 | 86,420.61 |
| 426,798 | 1,796,122,808,023 | 2026-12-01T11:00:08.023Z | 5 | 423 | 0 | 7.9700 | 0 | running | 1,796,122,808,000 | 86,420.63 |
| 426,794 | 1,796,122,808,028 | 2026-12-01T11:00:08.028Z | 1 | 423 | 0 | 7.9700 | 0 | running | 1,796,122,808,000 | 86,420.67 |

**Sample `sensor_hit` rows (first 3 & 3 right after encoder fault clearance):**

| id | t_ms | timestamp_utc | lane | cup_index | belt_speed_cps | encoder_fault_active | machine_state | state_event_t_ms | estimated_belt_position_cups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,796,112,013,750 | 2026-12-01T08:00:13.750Z | 2 | 1 | 8.0700 | NULL | running | 1,796,112,010,000 | 110.51 |
| 2 | 1,796,112,014,875 | 2026-12-01T08:00:14.875Z | 5 | 10 | 8.0700 | NULL | running | 1,796,112,010,000 | 119.59 |
| 3 | 1,796,112,015,125 | 2026-12-01T08:00:15.125Z | 3 | 12 | 8.0700 | NULL | running | 1,796,112,015,000 | 121.61 |
| 16,616 | 1,796,122,808,500 | 2026-12-01T11:00:08.500Z | 3 | 321 | 7.9700 | 0 | running | 1,796,122,808,000 | 86,424.44 |
| 16,617 | 1,796,122,808,500 | 2026-12-01T11:00:08.500Z | 4 | 321 | 7.9700 | 0 | running | 1,796,122,808,000 | 86,424.44 |
| 16,618 | 1,796,122,808,625 | 2026-12-01T11:00:08.625Z | 5 | 322 | 7.9700 | 0 | running | 1,796,122,808,000 | 86,425.43 |

## 8. Before-and-After Quality Comparison & Automated Validation Results

| Dimension | Before (`feed2.db`) | After (`preprocessed_4h.db`) |
| --- | --- | --- |
| Global `decision.t_ms` ordering | Non-monotonic by `id` (224,385 negative diffs) | Strictly monotonic when queried `ORDER BY t_ms, id` (indexed) |
| Timestamps & Run Context | Raw `t_ms` only; `run_start` only in `decision` | Preserved `t_ms` + `timestamp_utc`, `run_id`, `elapsed_time_s` in all tables |
| Operational Context | Isolated in `event` table | Backward-aligned `belt_speed_cps`, `machine_state`, `encoder_fault_active`, `estimated_belt_position_cups` + audit timestamps |
| In-Memory Footprint (Pandas) | 124.82 MB | 67.41 MB (46.0% reduction) |
| Structural NULLs & Anomalies | 10,602 solenoid/grade NULLs; 1,742 lost NULLs; all anomalies | 100% preserved (0 rows dropped, 0 values imputed) |

### Automated Validation Suite (Read Back from Disk)

| Validation Check | Status | Details |
| --- | --- | --- |
| SQLite integrity_check | PASS | PRAGMA integrity_check = ['ok'] |
| Row counts preserved | PASS | decision=573,564, sensor_hit=24,449, event=2,888, machine_state=2,882 |
| Primary keys preserved | PASS | Exact PK equality across decision, sensor_hit, event |
| Original columns & timestamps preserved | PASS | All original columns retained; t_ms bit-for-bit identical |
| Measurement precision preserved | PASS | Max abs diff across float columns = 0.0 |
| Structural missing values preserved | PASS | solenoid NULL=10,602, grade NULL=10,602, diameter_mm NULL=1,742 |
| Chronological ordering (ORDER BY t_ms, id) | PASS | Monotonic non-decreasing t_ms in all 4 tables |
| Machine configuration & solenoid mapping | PASS | 0 formula mismatches; 0 non-null solenoids when outlet=0 |
| Backward-only alignment (`source_t_ms <= record_t_ms`) | PASS | 0 causal violations across decision and sensor_hit |
| Zero belt movement during stopped intervals | PASS | Max movement delta during belt_speed=0 intervals = 0.000000 cups |
| Encoder fault initialization (unknown before first event) | PASS | 426,793 rows before first encoder_fault event preserved as NULL (unknown) |
| Abnormal operating conditions preserved | PASS | Lane 3 status=2 (2,628), Lane 6 rows (83,980), Lanes 4-5 sensor_hits (14,864) intact |
| Run-boundary consistency | PASS | All records fall within [2026-12-01T08:00:00.000Z, 2026-12-01T12:00:08.000Z] |
| Future-event perturbation test (zero leakage) | PASS | Perturbed events >= 2026-12-01T11:00:00.000Z; 426,793 decision & 16,615 sensor_hit earlier rows bit-for-bit identical |

## 9. Verified Facts vs. Estimates, Remaining Limitations & Phase 3 Readiness

- **Verified Directly from Database:** All row counts, PKs, timestamps, structural NULLs, solenoid mappings, 56 wrap-arounds per lane, single run (`08:00:00` → `12:00:08 UTC`), 8.0-second encoder fault stop, zero causal violations, and zero future-event leakage.
- **Telemetry-Derived Estimates / Assumptions:** `estimated_belt_position_cups` is a piecewise-constant estimate from 5-second `belt_speed` samples (not an exact encoder tick count); `encoder_fault_active` is `NULL` (unknown) before `11:00:00.000Z` because no initial fault-clear event is logged at `run_start`.
- **Remaining Limitations:** Dummy/simulated single 4-hour run; 12 solenoids (outlets 21–22) remain unobserved; no direct ejection-confirmation or hardware-health sensors; no fault labels yet.
- **Readiness for Phase 3 — Fault Labeling:** **Ready.** `outputs_4h/preprocessed_4h.db` provides verified run boundaries, indexed `(lane, cup_index, t_ms)` lookup, wrap-around-safe `estimated_belt_position_cups`, and leak-free operational state alignment.

---
*End of Phase 2 Data Preprocessing Report. Halting here per stop condition pending review and approval before Phase 3 — Fault Labeling.*
