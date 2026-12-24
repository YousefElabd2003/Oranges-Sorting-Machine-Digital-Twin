# Phase 1 — Exploratory Data Analysis (EDA) Report (`feed2.db`)

- **Database Analyzed:** `feed2.db` (56.43 MB, opened strictly in SQLite read-only mode)
- **SQLite Integrity Check:** `ok`
- **Run Window (UTC):** `2026-12-01 08:00:00.000 UTC` → `2026-12-01 12:00:08.000 UTC` (14,408.0 s / 4.0022 h)
- **Reproduction Command:** `uv run EDA/main.py`
- **Phase Scope:** Pure Exploratory Data Analysis only. No records were cleaned, imputed, modified, matched, or labeled.

## 1. Executive Summary & Core Questions

1. **Is the dataset internally consistent?**  
   **Yes.** SQLite `PRAGMA integrity_check` returned `ok`, primary keys are unique and monotonic across all three tables, zero exact duplicate rows exist, zero unexpected NULLs occur, all 562,962 graded decisions satisfy `solenoid = (lane - 1) * 24 + outlet` with zero mismatches, and `plc_counters.decisions_received` (562,962) matches `status == 0` decisions exactly.
2. **What does each table and column represent?**  
   `decision` logs one vision/grading record per fruit (measurements, status, requested outlet/solenoid); `sensor_hit` logs raw lane-end optical triggers when an occupied cup passes 110 cups downstream of the entry line; `event` logs machine-wide telemetry (`run_start`, `run_stop`, `belt_speed`, `encoder_fault`, `plc_counters`). Full schemas are detailed in Section 2.
3. **What data quality issues exist?**  
   No corrupt records, invalid ranges, or unexpected NULLs were found. Three structural nuances require awareness in Phase 2 (Data Preprocessing): (a) `decision.t_ms` is globally non-monotonic by `id` (due to small cross-lane timestamp jitter on the same cup), although it is strictly monotonic within each lane; (b) the run ends at `12:00:08.000 UTC` (+8 s past a nominal 4-hour mark) due to an 8-second mid-run stop during an encoder fault; (c) `plc_counters.fires_sent` is 279 lower than `decisions_received` (consistent with end-of-run in-flight cups or unexecuted requests — not a confirmed fault).
4. **What are the available grades and their outlet mappings?**  
   There are **19 grades** across Export, Local, and Reject families. Sixteen grades map 1-to-1 to a single outlet, while three high-volume grades (`Export 56 Orange`, `Export 72 Orange`, `Reject`) split evenly across two outlets each. Outlets **21 and 22** have zero assigned decisions.
5. **What abnormal lane or machine behavior is observable?**  
   Three distinct anomalies are visible: (a) **Machine-wide disturbance:** an 8.0-second `encoder_fault` and belt stop (`belt_speed = 0.0`) at `11:00:00–11:00:08 UTC`; (b) **Lane 3 tracking degradation:** `status == 2` (seen too few times) drives Lane 3's tracking error rate to **3.00%** vs. 0.77%–0.84% on other lanes; (c) **Lane 6 reduced throughput / feed starvation:** Lane 6 processes **83,980** fruits vs. ~97.7k–98.1k on Lanes 1–5 (~14.3% lower). Additionally, raw lane-end `sensor_hit` counts are heavily elevated on Lanes 4 and 5 (and moderately on Lanes 2 and 3), which requires Phase 3 (Fault Labeling) to interpret.
6. **Which solenoids and outlets are utilized?**  
   **132 of 144 solenoids** (outlets 1–20, 23–24 across all 6 lanes) have requested ejections; **12 solenoids** (outlets 21 and 22 across all 6 lanes) are completely unobserved.
7. **What limitations remain?**  
   Single continuous 4-hour run of documented dummy/simulated data; no direct ejection confirmation sensors (only lane-end occupancy); no electrical/pneumatic/camera-hardware telemetry; 12 solenoids have zero observations; and no fault labels exist yet.
8. **Is the dataset ready for Phase 2 — Data Preprocessing?**  
   **Yes.** `feed2.db` is clean, structurally consistent, well-indexed on `(lane, cup_index)`, and ready for Phase 2 — Data Preprocessing (chronological ordering, machine-state alignment, and cup wrap-around preparation), followed by Phase 3 — Fault Labeling and Phase 4 — Feature Engineering.

## 2. Data Loading and Table Understanding

### 2.1 Machine Configuration (from Project README)
Per the project `README.md`, the sorter has **6 lanes**, **6 cameras** (each viewing 4 cups simultaneously), **24 outlets per lane**, and **144 solenoids** numbered `(lane - 1) * 24 + outlet`. Cup indices cycle `1..2047` at the entry line under the cameras, nominal belt speed is **8 cups/s** (cup pitch 0.12 m), decisions are written ~4 cups after entry, outlet `k` sits at `12 + 4 * (k - 1)` cups (outlet 1 = 12 cups, outlet 24 = 104 cups), and the **lane-end sensor** sits at **110 cups** after the entry line. Note that the README explicitly states the dataset contains **dummy data** (model dimensions, fruit, and faults), while counts, numbering, and schema match the real machine.

### 2.2 Table Overview & Relationships
| Table | Rows | Columns | Memory (MB) | Purpose |
| --- | --- | --- | --- | --- |
| decision | 573,564 | 14 | 123.69 | One row per fruit tracked by the vision system, recording measurements, grading outcome, and requested outlet/solenoid. |
| sensor_hit | 24,449 | 4 | 0.7500 | Raw lane-end optical sensor triggers recorded whenever a cup reaches the end of a lane (110 cups past entry) still holding a fruit. |
| event | 2,888 | 6 | 0.3800 | Machine-level operational telemetry and lifecycle events (run start/stop, belt speed, encoder faults, and PLC counters). |

**Table Relationships:** `decision` and `sensor_hit` link logically via `(lane, cup_index)` combined with temporal proximity (supported by the SQLite index `decision_lane_cup ON decision (lane, cup_index)`), accounting for the 110-cup travel distance and 1–2047 cup wrap-around. `event` relates to both tables via `t_ms` (machine-wide operational state affecting all 6 lanes simultaneously).

### 2.3 Table: `decision` (573,564 rows × 14 columns, 123.69 MB)

| Column | Dtype | Unit | Unique (excl. NULL) | Missing | Missing % | Description |
| --- | --- | --- | --- | --- | --- | --- |
| id | int64 | index | 573,564 | 0 | 0.00% | Monotonically increasing primary key (poll cursor) |
| t_ms | int64 | ms | 547,982 | 0 | 0.00% | Decision timestamp (Unix epoch milliseconds, UTC) |
| run_start | str | ISO-8601 UTC | 1 | 0 | 0.00% | ISO-8601 UTC start timestamp of the machine run |
| lane | int64 | lane ID | 6 | 0 | 0.00% | Sorter lane number (1–6) |
| cup_index | int64 | cup index | 2,047 | 0 | 0.00% | Cup index at entry line (1–2047, wrapping) |
| status | int64 | code | 4 | 0 | 0.00% | Decision status: 0=Graded, 1=No grade, 2=Seen too few times, 3=Lost |
| outlet | int64 | outlet ID | 23 | 0 | 0.00% | Assigned outlet (1–24); 0 = not ejected (rides to lane end) |
| solenoid | float64 | solenoid ID | 132 | 10,602 | 1.85% | Assigned solenoid (lane-1)*24 + outlet (1–144); NULL if outlet=0 |
| grade | str | category | 19 | 10,602 | 1.85% | Assigned fruit grade name; NULL when status != 0 |
| diameter_mm | float64 | mm | 527 | 1,742 | 0.30% | Estimated fruit diameter; NULL when lost (status=3) |
| hue | float64 | degrees | 999 | 1,742 | 0.30% | Fruit surface color hue (0=red ... 120=green); NULL when lost |
| blemish | float64 | fraction (0–1) | 362 | 1,742 | 0.30% | Fraction of fruit surface with blemish (0–1); NULL when lost |
| mould_rot | float64 | binary (0/1) | 2 | 1,742 | 0.30% | Binary indicator of mould/rot (0/1); NULL when lost |
| skin_cracks | float64 | binary (0/1) | 2 | 1,742 | 0.30% | Binary indicator of skin cracks (0/1); NULL when lost |

**First 10 records of `decision`:**

| id | t_ms | run_start | lane | cup_index | status | outlet | solenoid | grade | diameter_mm | hue | blemish | mould_rot | skin_cracks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1,796,112,000,555 | 2026-12-01T08:00:00Z | 1 | 1 | 0 | 6 | 6.0000 | Export 72 Yellow | 69.70 | 45.50 | 0.0320 | 0.0000 | 0.0000 |
| 2 | 1,796,112,000,555 | 2026-12-01T08:00:00Z | 2 | 1 | 3 | 0 | NULL | NULL | NULL | NULL | NULL | NULL | NULL |
| 3 | 1,796,112,000,541 | 2026-12-01T08:00:00Z | 3 | 1 | 0 | 20 | 68.00 | Local 40 | 84.20 | 28.50 | 0.0560 | 0.0000 | 0.0000 |
| 4 | 1,796,112,000,526 | 2026-12-01T08:00:00Z | 4 | 1 | 0 | 18 | 90.00 | Local 56 | 70.60 | 41.30 | 0.0670 | 0.0000 | 0.0000 |
| 5 | 1,796,112,000,678 | 2026-12-01T08:00:00Z | 1 | 2 | 0 | 5 | 5.0000 | Export 72 Orange | 66.00 | 14.50 | 0.0320 | 0.0000 | 0.0000 |
| 6 | 1,796,112,000,680 | 2026-12-01T08:00:00Z | 2 | 2 | 0 | 8 | 32.00 | Export 56 Yellow | 70.60 | 51.10 | 0.0340 | 0.0000 | 0.0000 |
| 7 | 1,796,112,000,647 | 2026-12-01T08:00:00Z | 3 | 2 | 0 | 16 | 64.00 | Local 88 | 63.60 | 41.50 | 0.0860 | 0.0000 | 0.0000 |
| 8 | 1,796,112,000,669 | 2026-12-01T08:00:00Z | 4 | 2 | 0 | 23 | 95.00 | Reject | 70.90 | 73.90 | 0.0390 | 1.0000 | 0.0000 |
| 9 | 1,796,112,000,665 | 2026-12-01T08:00:00Z | 6 | 2 | 0 | 3 | 123.00 | Export 88 Orange | 63.20 | 31.40 | 0.0040 | 0.0000 | 0.0000 |
| 10 | 1,796,112,000,806 | 2026-12-01T08:00:00Z | 1 | 3 | 0 | 14 | 14.00 | Export 72 Orange | 64.10 | 28.50 | 0.0030 | 0.0000 | 0.0000 |

**Descriptive statistics (`decision` numeric columns):**

| Column | count | mean | std | min | 1% | 25% | 50% | 75% | 99% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 573,564.00 | 286,782.50 | 165,573.81 | 1.0000 | 5,736.63 | 143,391.75 | 286,782.50 | 430,173.25 | 567,828.37 | 573,564.00 |
| t_ms | 573,564.00 | 1,796,119,251,725.87 | 4,191,004.19 | 1,796,112,000,526.00 | 1,796,112,141,367.78 | 1,796,115,567,790.25 | 1,796,119,364,219.50 | 1,796,122,891,519.50 | 1,796,126,267,294.11 | 1,796,126,407,933.00 |
| lane | 573,564.00 | 3.4388 | 1.6830 | 1.0000 | 1.0000 | 2.0000 | 3.0000 | 5.0000 | 6.0000 | 6.0000 |
| cup_index | 573,564.00 | 1,020.78 | 591.78 | 1.0000 | 21.00 | 506.00 | 1,019.00 | 1,534.00 | 2,027.00 | 2,047.00 |
| status | 573,564.00 | 0.0333 | 0.2605 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0000 | 3.0000 |
| outlet | 573,564.00 | 11.94 | 6.2238 | 0.0000 | 0.0000 | 7.0000 | 13.00 | 17.00 | 24.00 | 24.00 |
| solenoid | 562,962.00 | 70.74 | 40.82 | 1.0000 | 3.0000 | 34.00 | 71.00 | 105.00 | 140.00 | 144.00 |
| diameter_mm | 571,822.00 | 69.99 | 6.9925 | 45.00 | 53.70 | 65.30 | 70.00 | 74.70 | 86.30 | 98.00 |
| hue | 571,822.00 | 40.95 | 14.34 | 0.0000 | 15.00 | 31.00 | 38.40 | 48.40 | 79.40 | 107.60 |
| blemish | 571,822.00 | 0.0485 | 0.0414 | 0.0000 | 0.0010 | 0.0170 | 0.0380 | 0.0680 | 0.1860 | 0.4300 |
| mould_rot | 571,822.00 | 0.0100 | 0.0995 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| skin_cracks | 571,822.00 | 0.0204 | 0.1412 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |

### 2.3 Table: `sensor_hit` (24,449 rows × 4 columns, 0.75 MB)

| Column | Dtype | Unit | Unique (excl. NULL) | Missing | Missing % | Description |
| --- | --- | --- | --- | --- | --- | --- |
| id | int64 | index | 24,449 | 0 | 0.00% | Monotonically increasing primary key |
| t_ms | int64 | ms | 22,420 | 0 | 0.00% | Sensor trigger timestamp (Unix epoch milliseconds, UTC) |
| lane | int64 | lane ID | 6 | 0 | 0.00% | Lane where the lane-end sensor triggered (1–6) |
| cup_index | int64 | cup index | 2,047 | 0 | 0.00% | Cup index detected as occupied at the lane end (1–2047) |

**First 10 records of `sensor_hit`:**

| id | t_ms | lane | cup_index |
| --- | --- | --- | --- |
| 1 | 1,796,112,013,750 | 2 | 1 |
| 2 | 1,796,112,014,875 | 5 | 10 |
| 3 | 1,796,112,015,125 | 3 | 12 |
| 4 | 1,796,112,016,875 | 3 | 26 |
| 5 | 1,796,112,020,375 | 4 | 54 |
| 6 | 1,796,112,020,500 | 3 | 55 |
| 7 | 1,796,112,021,125 | 5 | 60 |
| 8 | 1,796,112,022,750 | 5 | 73 |
| 9 | 1,796,112,023,125 | 2 | 76 |
| 10 | 1,796,112,023,125 | 3 | 76 |

**Descriptive statistics (`sensor_hit` numeric columns):**

| Column | count | mean | std | min | 1% | 25% | 50% | 75% | 99% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 24,449.00 | 12,225.00 | 7,057.96 | 1.0000 | 245.48 | 6,113.00 | 12,225.00 | 18,337.00 | 24,204.52 | 24,449.00 |
| t_ms | 24,449.00 | 1,796,120,237,696.86 | 4,008,438.17 | 1,796,112,013,750.00 | 1,796,112,198,365.00 | 1,796,117,256,750.00 | 1,796,120,812,500.00 | 1,796,123,592,375.00 | 1,796,126,303,140.00 | 1,796,126,407,000.00 |
| lane | 24,449.00 | 3.8271 | 1.3072 | 1.0000 | 1.0000 | 3.0000 | 4.0000 | 5.0000 | 6.0000 | 6.0000 |
| cup_index | 24,449.00 | 1,024.02 | 592.48 | 1.0000 | 19.00 | 514.00 | 1,025.00 | 1,540.00 | 2,028.00 | 2,047.00 |

### 2.3 Table: `event` (2,888 rows × 6 columns, 0.38 MB)

| Column | Dtype | Unit | Unique (excl. NULL) | Missing | Missing % | Description |
| --- | --- | --- | --- | --- | --- | --- |
| id | int64 | index | 2,888 | 0 | 0.00% | Monotonically increasing primary key |
| t_ms | int64 | ms | 2,882 | 0 | 0.00% | Event timestamp (Unix epoch milliseconds, UTC) |
| kind | str | category | 5 | 0 | 0.00% | Event category: run_start, run_stop, belt_speed, encoder_fault, plc_counters |
| lane | object | lane ID | 0 | 2,888 | 100.00% | Optional lane identifier (NULL for machine-wide events) |
| value | float64 | cups/s or flag | 19 | 3 | 0.10% | Numeric payload (cups/s for belt_speed; 1/0 for encoder_fault) |
| text | str | JSON string | 1 | 2,887 | 99.97% | Text/JSON payload (PLC run totals for plc_counters) |

**First 10 records of `event`:**

| id | t_ms | kind | lane | value | text |
| --- | --- | --- | --- | --- | --- |
| 1 | 1,796,112,000,000 | run_start | NULL | NULL | NULL |
| 2 | 1,796,112,000,000 | belt_speed | NULL | 8.0000 | NULL |
| 3 | 1,796,112,005,000 | belt_speed | NULL | 8.0500 | NULL |
| 4 | 1,796,112,010,000 | belt_speed | NULL | 8.0700 | NULL |
| 5 | 1,796,112,015,000 | belt_speed | NULL | 8.0700 | NULL |
| 6 | 1,796,112,020,000 | belt_speed | NULL | 8.0100 | NULL |
| 7 | 1,796,112,025,000 | belt_speed | NULL | 7.9400 | NULL |
| 8 | 1,796,112,030,000 | belt_speed | NULL | 8.0700 | NULL |
| 9 | 1,796,112,035,000 | belt_speed | NULL | 8.0300 | NULL |
| 10 | 1,796,112,040,000 | belt_speed | NULL | 8.0400 | NULL |

**Descriptive statistics (`event` numeric columns):**

| Column | count | mean | std | min | 1% | 25% | 50% | 75% | 99% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | 2,888.00 | 1,444.50 | 833.84 | 1.0000 | 29.87 | 722.75 | 1,444.50 | 2,166.25 | 2,859.13 | 2,888.00 |
| t_ms | 2,888.00 | 1,796,119,209,487.53 | 4,165,274.43 | 1,796,112,000,000.00 | 1,796,112,139,350.00 | 1,796,115,603,750.00 | 1,796,119,212,500.00 | 1,796,122,809,250.00 | 1,796,126,273,650.00 | 1,796,126,408,000.00 |
| value | 2,885.00 | 7.9910 | 0.2927 | 0.0000 | 7.9200 | 7.9600 | 8.0000 | 8.0400 | 8.0800 | 8.0800 |

## 3. Data Quality Analysis

### 3.1 Missing Values (Structural vs. Unexpected)
All missing values in `feed2.db` are **100% structural** and match the documented schema rules. In `decision`, `solenoid` and `grade` are NULL exclusively when `status != 0` (10,602 rows = 1.85%), and the five fruit measurement columns (`diameter_mm`, `hue`, `blemish`, `mould_rot`, `skin_cracks`) are NULL exclusively when `status == 3` (Lost, 1,742 rows = 0.30%). `sensor_hit` has zero NULLs. In `event`, `lane` is NULL for all 2,888 rows (machine-wide events), `value` is NULL only on non-numeric events (`run_start`, `plc_counters`, `run_stop`), and `text` is populated only on `plc_counters`.

**Missing values in `decision` broken down by `status`:**

| Status | Rows | solenoid | grade | diameter_mm | hue | blemish | mould_rot | skin_cracks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 (Graded) | 562,962 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 1 (No grade) | 3,858 | 3,858 (100.0%) | 3,858 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 2 (Seen too few times) | 5,002 | 5,002 (100.0%) | 5,002 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| 3 (Lost) | 1,742 | 1,742 (100.0%) | 1,742 (100.0%) | 1,742 (100.0%) | 1,742 (100.0%) | 1,742 (100.0%) | 1,742 (100.0%) | 1,742 (100.0%) |

**Unexpected NULL audit:** Every structural rule check returned **0 violations** (`0` total unexpected NULLs across all checks).

### 3.2 Duplicates, Primary Keys, Ranges & Machine Configuration Verification
| Check | Expected | Observed | Pass |
| --- | --- | --- | --- |
| SQLite PRAGMA integrity_check | ok | ok | Yes |
| Primary key uniqueness & monotonicity (all 3 tables) | True | Unique=True, Mono=True | Yes |
| Exact duplicate rows (excluding id) | 0 | dec=0, hit=0, evt=0 | Yes |
| Lanes present | 1–6 (6 lanes) | [1, 2, 3, 4, 5, 6] (sensor_hit: [1, 2, 3, 4, 5, 6]) | Yes |
| Outlets per lane | 1–24 (plus 0=no eject) | 22 active; unused: [21, 22] | Yes (2 unused) |
| Solenoids active | Up to 144 | 132 active, 12 unobserved | Yes |
| Solenoid formula `(lane-1)*24 + outlet` mismatches | 0 | 0 | Yes |
| Solenoid NULL when `outlet = 0` violations | 0 | 0 | Yes |
| Cup index range (`decision` / `sensor_hit`) | 1–2047 | (1, 2047) / (1, 2047) | Yes |
| Decision statuses | [0, 1, 2, 3] | [0, 1, 2, 3] | Yes |
| Out-of-domain / invalid numeric values | 0 | 0 total across all range checks | Yes |

### 3.3 Timestamp Consistency, Ordering & Ending Timestamp Investigation

| Table | Min t_ms | Start (UTC) | Max t_ms | End (UTC) | Duration (s) | Duration (h) | Global Monotonic | Negative Diffs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision | 1,796,112,000,526 | 2026-12-01 08:00:00.526 UTC | 1,796,126,407,933 | 2026-12-01 12:00:07.933 UTC | 14,407.41 | 4.0021 | False | 224,385 |
| sensor_hit | 1,796,112,013,750 | 2026-12-01 08:00:13.750 UTC | 1,796,126,407,000 | 2026-12-01 12:00:07.000 UTC | 14,393.25 | 3.9981 | True | 0 |
| event | 1,796,112,000,000 | 2026-12-01 08:00:00.000 UTC | 1,796,126,408,000 | 2026-12-01 12:00:08.000 UTC | 14,408.00 | 4.0022 | True | 0 |

- **Number of machine runs:** **1** (`run_start = 2026-12-01T08:00:00Z`, 1 `run_start` event, 1 `run_stop` event).
- **Timestamp ordering:** `sensor_hit` and `event` are globally monotonic in `t_ms`. `decision` has **224,385** negative consecutive `t_ms` differences globally because decisions for the 6 lanes on the same cup are inserted in lane order with slight per-lane timestamp jitter (~±20 ms). **Within each individual lane (Lanes 1–6), `decision.t_ms` is 100% strictly monotonically increasing** (0 negative diffs; minimum inter-decision gap = 81 ms).
- **Ending timestamp investigation:** Starting from `run_start = 2026-12-01 08:00:00.000 UTC`, a nominal 4-hour (14,400 s) run would end at `2026-12-01 12:00:00.000 UTC`. Directly from `feed2.db`, the actual ending timestamps are `2026-12-01 12:00:08.000 UTC` (`event`, `run_stop`), `2026-12-01 12:00:07.933 UTC` (`decision`), and `2026-12-01 12:00:07.000 UTC` (`sensor_hit`) — exactly **+8.0 seconds** beyond 4 hours. This is fully explained by the **8.0-second** mid-run belt stop during the `encoder_fault` event (`11:00:00–11:00:08 UTC`), meaning the machine completed 14,400 s of active belt motion (confirmed by `camera_triggers = 691,200 = 6 lanes × 115,200 cups = 6 × 8 cups/s × 14,400 s`) plus an 8-second pause.

## 4. Decision Status Analysis

| Status | Label | Count | Percentage |
| --- | --- | --- | --- |
| 0 | Graded | 562,962 | 98.1516% |
| 1 | No grade | 3,858 | 0.6726% |
| 2 | Seen too few times | 5,002 | 0.8721% |
| 3 | Lost | 1,742 | 0.3037% |

- **Grading Completion Rate (`status == 0`):** **98.15%**  
- **No-Grade Rate (`status == 1`):** **0.67%**  
- **Seen-Too-Few Rate (`status == 2`):** **0.87%**  
- **Lost-Fruit Rate (`status == 3`):** **0.30%**  
- **Tracking Error Rate (`(status 2 + status 3) / total`):** **1.18%**

> **Important Distinction — Grading Completion vs. Grading Accuracy:** The **grading completion rate** (98.15%) measures only the fraction of detected fruits to which the machine software successfully assigned a grade and outlet. It does **not** measure **grading accuracy**, because no independent ground-truth fruit labels (e.g., manual inspection) exist in `feed2.db`.

### 4.1 Decision Status Distribution per Lane

| Lane | Total | Graded (0) | No Grade (1) | Seen Too Few (2) | Lost (3) | Grading Completion % | No-Grade % | Seen-Too-Few % | Lost % | Tracking Error % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 97,950 | 96,515 | 672 | 494 | 269 | 98.53 | 0.6860 | 0.5040 | 0.2750 | 0.7790 |
| 2 | 98,083 | 96,620 | 638 | 514 | 311 | 98.51 | 0.6500 | 0.5240 | 0.3170 | 0.8410 |
| 3 | 97,653 | 94,061 | 658 | 2,628 | 306 | 96.32 | 0.6740 | 2.6910 | 0.3130 | 3.0050 |
| 4 | 98,052 | 96,623 | 672 | 488 | 269 | 98.54 | 0.6850 | 0.4980 | 0.2740 | 0.7720 |
| 5 | 97,846 | 96,426 | 662 | 449 | 309 | 98.55 | 0.6770 | 0.4590 | 0.3160 | 0.7750 |
| 6 | 83,980 | 82,717 | 556 | 429 | 278 | 98.50 | 0.6620 | 0.5110 | 0.3310 | 0.8420 |

### 4.2 Decision Status Distribution Over Time (10-Minute Windows)

| Start Min | Graded (0) | No Grade (1) | Seen Too Few (2) | Lost (3) | Total | Grading Completion % | Tracking Error % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 24,100 | 176 | 140 | 73 | 24,489 | 98.41 | 0.8700 |
| 10 | 24,079 | 158 | 143 | 65 | 24,445 | 98.50 | 0.8510 |
| 20 | 24,087 | 171 | 136 | 100 | 24,494 | 98.34 | 0.9640 |
| 30 | 24,197 | 165 | 124 | 75 | 24,561 | 98.52 | 0.8100 |
| 40 | 23,755 | 166 | 124 | 71 | 24,116 | 98.50 | 0.8090 |
| 50 | 22,200 | 147 | 114 | 68 | 22,529 | 98.54 | 0.8080 |
| 60 | 22,298 | 163 | 100 | 79 | 22,640 | 98.49 | 0.7910 |
| 70 | 22,331 | 169 | 88 | 58 | 22,646 | 98.61 | 0.6450 |
| 80 | 22,137 | 160 | 115 | 70 | 22,482 | 98.47 | 0.8230 |
| 90 | 22,272 | 134 | 107 | 69 | 22,582 | 98.63 | 0.7790 |
| 100 | 22,217 | 139 | 109 | 60 | 22,525 | 98.63 | 0.7500 |
| 110 | 22,279 | 135 | 109 | 61 | 22,584 | 98.65 | 0.7530 |
| 120 | 24,138 | 163 | 121 | 74 | 24,496 | 98.54 | 0.7960 |
| 130 | 24,074 | 175 | 127 | 90 | 24,466 | 98.40 | 0.8870 |
| 140 | 23,890 | 167 | 264 | 83 | 24,404 | 97.89 | 1.4220 |
| 150 | 23,774 | 164 | 363 | 80 | 24,381 | 97.51 | 1.8170 |
| 160 | 23,937 | 152 | 323 | 70 | 24,482 | 97.77 | 1.6050 |
| 170 | 23,879 | 164 | 353 | 75 | 24,471 | 97.58 | 1.7490 |
| 180 | 23,589 | 164 | 338 | 68 | 24,159 | 97.64 | 1.6810 |
| 190 | 23,832 | 150 | 368 | 73 | 24,423 | 97.58 | 1.8060 |
| 200 | 23,990 | 173 | 310 | 65 | 24,538 | 97.77 | 1.5280 |
| 210 | 23,910 | 154 | 356 | 73 | 24,493 | 97.62 | 1.7520 |
| 220 | 23,870 | 159 | 326 | 69 | 24,424 | 97.73 | 1.6170 |
| 230 | 23,828 | 189 | 339 | 72 | 24,428 | 97.54 | 1.6820 |
| 240 | 299 | 1 | 5 | 1 | 306 | 97.71 | 1.9610 |

![Decision Status Distribution](figures/EDA/01_decision_status_distribution.png)
*Figure 1 — Distribution of all four decision status categories (`573,564` total decisions) on a log10 scale. Grading completion (`98.15%`) measures software grade assignment rather than ground-truth classification accuracy.*

## 5. Grading Analysis

The machine software assigns **19 distinct grades** across three families: `Export` (12 size × color grades), `Local` (6 size grades), and `Reject` (1 grade). No fruit classification model is built here because grading is already performed deterministically by the sorter software.

### 5.1 Grade Frequencies & Grade-to-Outlet Mapping

| Grade | Count | % of Graded | % of All Decisions |
| --- | --- | --- | --- |
| Export 56 Orange | 71,690 | 12.73 | 12.50 |
| Export 72 Orange | 71,536 | 12.71 | 12.47 |
| Local 56 | 59,949 | 10.65 | 10.45 |
| Local 72 | 59,680 | 10.60 | 10.40 |
| Export 48 Orange | 36,243 | 6.4380 | 6.3190 |
| Export 88 Orange | 35,235 | 6.2590 | 6.1430 |
| Reject | 33,051 | 5.8710 | 5.7620 |
| Export 56 Yellow | 31,290 | 5.5580 | 5.4550 |
| Export 72 Yellow | 30,931 | 5.4940 | 5.3930 |
| Local 88 | 30,068 | 5.3410 | 5.2420 |
| Local 48 | 29,933 | 5.3170 | 5.2190 |
| Export 48 Yellow | 15,932 | 2.8300 | 2.7780 |
| Export 88 Yellow | 15,481 | 2.7500 | 2.6990 |
| Export 40 Orange | 9,741 | 1.7300 | 1.6980 |
| Export 113 Orange | 8,826 | 1.5680 | 1.5390 |
| Local 40 | 7,951 | 1.4120 | 1.3860 |
| Local 113 | 7,368 | 1.3090 | 1.2850 |
| Export 40 Yellow | 4,200 | 0.7460 | 0.7320 |
| Export 113 Yellow | 3,857 | 0.6850 | 0.6720 |

**Grade-to-Outlet Mapping Summary:**

| grade | Outlets | Num_Outlets | Total_Count | Split_Detail |
| --- | --- | --- | --- | --- |
| Export 56 Orange | 7, 13 | 2 | 71,690 | 35,845 / 35,845 |
| Export 72 Orange | 5, 14 | 2 | 71,536 | 35,768 / 35,768 |
| Local 56 | 18 | 1 | 59,949 | 59,949 |
| Local 72 | 17 | 1 | 59,680 | 59,680 |
| Export 48 Orange | 9 | 1 | 36,243 | 36,243 |
| Export 88 Orange | 3 | 1 | 35,235 | 35,235 |
| Reject | 23, 24 | 2 | 33,051 | 16,526 / 16,525 |
| Export 56 Yellow | 8 | 1 | 31,290 | 31,290 |
| Export 72 Yellow | 6 | 1 | 30,931 | 30,931 |
| Local 88 | 16 | 1 | 30,068 | 30,068 |
| Local 48 | 19 | 1 | 29,933 | 29,933 |
| Export 48 Yellow | 10 | 1 | 15,932 | 15,932 |
| Export 88 Yellow | 4 | 1 | 15,481 | 15,481 |
| Export 40 Orange | 11 | 1 | 9,741 | 9,741 |
| Export 113 Orange | 1 | 1 | 8,826 | 8,826 |
| Local 40 | 20 | 1 | 7,951 | 7,951 |
| Local 113 | 15 | 1 | 7,368 | 7,368 |
| Export 40 Yellow | 12 | 1 | 4,200 | 4,200 |
| Export 113 Yellow | 2 | 1 | 3,857 | 3,857 |

- **Consistency & Load Balancing:** 16 grades map 1-to-1 to a single outlet. Three high-volume grades map consistently to **two outlets each** with an almost exact 50/50 split: `Export 56 Orange` → outlets 7, 13 (35,845 / 35,845), `Export 72 Orange` → outlets 5, 14 (35,768 / 35,768), `Reject` → outlets 23, 24 (16,526 / 16,525).
- **Unused Outlets:** Outlets **[21, 22]** have **0** requested ejections across the entire 4-hour run. Neither the project README nor `feed2.db` provides a documented reason for why outlets 21 and 22 are unassigned (e.g., spare capacity vs. disabled bins), so no speculative cause is assumed.

### 5.2 Fruit Measurements by Grade

| grade | Count | Diam_Mean | Diam_Std | Diam_Min | Diam_Max | Hue_Mean | Hue_Std | Blemish_Mean | Blemish_Max | Mould_Rot_Pct | Skin_Cracks_Pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Export 56 Orange | 71,690 | 72.77 | 1.7024 | 70.00 | 75.90 | 32.91 | 7.3203 | 0.0225 | 0.0490 | 0.0000 | 0.0000 |
| Export 72 Orange | 71,536 | 67.13 | 1.7003 | 64.00 | 69.90 | 32.89 | 7.3407 | 0.0225 | 0.0490 | 0.0000 | 0.0000 |
| Local 56 | 59,949 | 72.78 | 1.7114 | 70.00 | 75.90 | 41.48 | 14.43 | 0.0816 | 0.1490 | 0.0000 | 0.0000 |
| Local 72 | 59,680 | 67.15 | 1.7015 | 64.00 | 69.90 | 41.45 | 14.41 | 0.0818 | 0.1490 | 0.0000 | 0.0000 |
| Export 48 Orange | 36,243 | 78.43 | 1.6529 | 76.00 | 81.90 | 32.91 | 7.3432 | 0.0226 | 0.0490 | 0.0000 | 0.0000 |
| Export 88 Orange | 35,235 | 61.50 | 1.6545 | 58.00 | 63.90 | 32.86 | 7.3293 | 0.0225 | 0.0490 | 0.0000 | 0.0000 |
| Reject | 33,051 | 70.00 | 6.9876 | 45.00 | 96.60 | 41.37 | 14.52 | 0.1137 | 0.4300 | 17.12 | 34.91 |
| Export 56 Yellow | 31,290 | 72.78 | 1.7094 | 70.00 | 75.90 | 58.21 | 10.05 | 0.0228 | 0.0490 | 0.0000 | 0.0000 |
| Export 72 Yellow | 30,931 | 67.14 | 1.7071 | 64.00 | 69.90 | 58.15 | 10.06 | 0.0228 | 0.0490 | 0.0000 | 0.0000 |
| Local 88 | 30,068 | 61.48 | 1.6630 | 58.00 | 63.90 | 41.46 | 14.47 | 0.0816 | 0.1490 | 0.0000 | 0.0000 |
| Local 48 | 29,933 | 78.44 | 1.6578 | 76.00 | 81.90 | 41.42 | 14.50 | 0.0816 | 0.1490 | 0.0000 | 0.0000 |
| Export 48 Yellow | 15,932 | 78.44 | 1.6581 | 76.00 | 81.90 | 58.19 | 10.05 | 0.0230 | 0.0490 | 0.0000 | 0.0000 |
| Export 88 Yellow | 15,481 | 61.46 | 1.6621 | 58.00 | 63.90 | 57.98 | 9.9212 | 0.0230 | 0.0490 | 0.0000 | 0.0000 |
| Export 40 Orange | 9,741 | 84.43 | 1.9427 | 82.00 | 89.90 | 32.79 | 7.3226 | 0.0224 | 0.0490 | 0.0000 | 0.0000 |
| Export 113 Orange | 8,826 | 55.79 | 1.5840 | 52.00 | 57.90 | 32.79 | 7.4071 | 0.0226 | 0.0490 | 0.0000 | 0.0000 |
| Local 40 | 7,951 | 84.44 | 1.9522 | 82.00 | 89.90 | 41.63 | 14.43 | 0.0811 | 0.1490 | 0.0000 | 0.0000 |
| Local 113 | 7,368 | 55.80 | 1.5750 | 52.00 | 57.90 | 41.78 | 14.14 | 0.0818 | 0.1490 | 0.0000 | 0.0000 |
| Export 40 Yellow | 4,200 | 84.48 | 1.9808 | 82.00 | 89.90 | 57.96 | 9.9242 | 0.0228 | 0.0490 | 0.0000 | 0.0000 |
| Export 113 Yellow | 3,857 | 55.77 | 1.5843 | 52.00 | 57.90 | 58.06 | 10.09 | 0.0226 | 0.0490 | 0.0000 | 0.0000 |

### 5.3 Grade Distribution per Lane (% of Lane Graded Fruits) & Over Time

| Grade | Lane 1 % | Lane 2 % | Lane 3 % | Lane 4 % | Lane 5 % | Lane 6 % |
| --- | --- | --- | --- | --- | --- | --- |
| Export 113 Orange | 1.6500 | 1.6600 | 1.1200 | 1.6700 | 1.6500 | 1.6600 |
| Export 113 Yellow | 0.7100 | 0.7000 | 0.5600 | 0.6900 | 0.6800 | 0.7800 |
| Export 40 Orange | 1.8700 | 1.9000 | 1.2000 | 1.8300 | 1.7700 | 1.8000 |
| Export 40 Yellow | 0.7200 | 0.8500 | 0.6100 | 0.7700 | 0.7200 | 0.8100 |
| Export 48 Orange | 6.7700 | 6.7000 | 4.5900 | 6.8800 | 6.8500 | 6.8600 |
| Export 48 Yellow | 2.9900 | 2.9600 | 2.2500 | 2.8500 | 2.9100 | 3.0400 |
| Export 56 Orange | 13.52 | 13.29 | 9.0300 | 13.53 | 13.46 | 13.60 |
| Export 56 Yellow | 5.7100 | 5.7200 | 4.6000 | 5.7200 | 5.8800 | 5.7300 |
| Export 72 Orange | 13.41 | 13.56 | 9.0200 | 13.49 | 13.37 | 13.40 |
| Export 72 Yellow | 5.6900 | 5.6400 | 4.4500 | 5.5800 | 5.8200 | 5.8000 |
| Export 88 Orange | 6.5900 | 6.6900 | 4.4200 | 6.6700 | 6.6100 | 6.5800 |
| Export 88 Yellow | 2.7900 | 2.8700 | 2.2500 | 2.9200 | 2.7900 | 2.8800 |
| Local 113 | 1.1700 | 1.2400 | 1.8800 | 1.1600 | 1.1900 | 1.2100 |
| Local 40 | 1.2600 | 1.3600 | 1.9700 | 1.2700 | 1.2600 | 1.3600 |
| Local 48 | 4.8700 | 4.9100 | 7.3200 | 4.9700 | 5.0700 | 4.7300 |
| Local 56 | 9.9200 | 9.8100 | 14.84 | 9.7700 | 9.7900 | 9.7400 |
| Local 72 | 9.8100 | 9.7000 | 14.76 | 9.7700 | 9.8600 | 9.6900 |
| Local 88 | 4.8700 | 4.9500 | 7.6000 | 4.9100 | 4.8500 | 4.8500 |
| Reject | 5.6600 | 5.5000 | 7.5300 | 5.5500 | 5.4700 | 5.5000 |

**Grade Family Share Over Time (30-Minute Windows, %):**

| Start Min | Export | Local | Reject |
| --- | --- | --- | --- |
| 0 | 62.87 | 31.75 | 5.3700 |
| 30 | 62.38 | 31.94 | 5.6800 |
| 60 | 62.28 | 32.29 | 5.4300 |
| 90 | 62.50 | 31.76 | 5.7400 |
| 120 | 60.91 | 33.49 | 5.6000 |
| 150 | 55.03 | 38.60 | 6.3700 |
| 180 | 55.02 | 38.59 | 6.3900 |
| 210 | 55.42 | 38.24 | 6.3500 |
| 240 | 55.52 | 38.80 | 5.6900 |

### 5.4 Outlet Utilization (All 24 Outlets)

| Outlet | Mapped Grade(s) | Requested Ejections | % of Graded |
| --- | --- | --- | --- |
| 1 | Export 113 Orange | 8,826 | 1.5680 |
| 2 | Export 113 Yellow | 3,857 | 0.6850 |
| 3 | Export 88 Orange | 35,235 | 6.2590 |
| 4 | Export 88 Yellow | 15,481 | 2.7500 |
| 5 | Export 72 Orange | 35,768 | 6.3540 |
| 6 | Export 72 Yellow | 30,931 | 5.4940 |
| 7 | Export 56 Orange | 35,845 | 6.3670 |
| 8 | Export 56 Yellow | 31,290 | 5.5580 |
| 9 | Export 48 Orange | 36,243 | 6.4380 |
| 10 | Export 48 Yellow | 15,932 | 2.8300 |
| 11 | Export 40 Orange | 9,741 | 1.7300 |
| 12 | Export 40 Yellow | 4,200 | 0.7460 |
| 13 | Export 56 Orange | 35,845 | 6.3670 |
| 14 | Export 72 Orange | 35,768 | 6.3540 |
| 15 | Local 113 | 7,368 | 1.3090 |
| 16 | Local 88 | 30,068 | 5.3410 |
| 17 | Local 72 | 59,680 | 10.60 |
| 18 | Local 56 | 59,949 | 10.65 |
| 19 | Local 48 | 29,933 | 5.3170 |
| 20 | Local 40 | 7,951 | 1.4120 |
| 21 | UNUSED | 0 | 0.0000 |
| 22 | UNUSED | 0 | 0.0000 |
| 23 | Reject | 16,526 | 2.9360 |
| 24 | Reject | 16,525 | 2.9350 |

![Grade Family Distribution](figures/EDA/02_grade_family_distribution.png)
*Figure 2 — Distribution of successfully graded fruits (`562,962` decisions, `status = 0`) across Export, Local, and Reject families. Detailed per-grade counts and grade-to-outlet mappings are presented in Sections 5.1–5.4.*

## 6. Fruit Feature Analysis

Analyzed across all **571,822** measured fruits (`status` ∈ {0, 1, 2}; excludes 1,742 `status == 3` lost fruits). Unusual measurements in the tails are reported using the 1.5×IQR rule for awareness only and are **not** treated as data errors, as biological fruit variation (especially small/large or heavily blemished/defective fruit) naturally produces skewed distributions.

### 6.1 Descriptive Statistics & Potential Outliers (1.5×IQR)

| Feature | Count | Mean | Std | Min | P01 | Q1 (25%) | Median | Q3 (75%) | P99 | Max | Skew |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| diameter_mm | 571,822 | 69.99 | 6.9925 | 45.00 | 53.70 | 65.30 | 70.00 | 74.70 | 86.30 | 98.00 | -0.0010 |
| hue | 571,822 | 40.95 | 14.34 | 0.0000 | 15.00 | 31.00 | 38.40 | 48.40 | 79.40 | 107.60 | 0.7330 |
| blemish | 571,822 | 0.0485 | 0.0414 | 0.0000 | 0.0010 | 0.0170 | 0.0380 | 0.0680 | 0.1860 | 0.4300 | 1.5150 |
| mould_rot | 571,822 | 0.0100 | 0.0995 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 9.8510 |
| skin_cracks | 571,822 | 0.0204 | 0.1412 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 6.7930 |

| Feature | Q1 | Q3 | IQR | Lower Fence | Upper Fence | Below Lower | Above Upper | Total IQR Outliers | Outlier % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| diameter_mm | 65.30 | 74.70 | 9.4000 | 51.20 | 88.80 | 2,054 | 2,036 | 4,090 | 0.72% |
| hue | 31.00 | 48.40 | 17.40 | 4.9000 | 74.50 | 191 | 13,745 | 13,936 | 2.44% |
| blemish | 0.0170 | 0.0680 | 0.0510 | -0.0600 | 0.1450 | 0 | 19,208 | 19,208 | 3.36% |

### 6.2 Feature Correlations (Pearson) & Comparison by Decision Status

| Feature | diameter_mm | hue | blemish | mould_rot | skin_cracks |
| --- | --- | --- | --- | --- | --- |
| diameter_mm | 1.0000 | 0.0014 | -0.0024 | 0.0007 | -0.0015 |
| hue | 0.0014 | 1.0000 | 0.0326 | -0.0008 | 0.0014 |
| blemish | -0.0024 | 0.0326 | 1.0000 | -0.0003 | -0.0008 |
| mould_rot | 0.0007 | -0.0008 | -0.0003 | 1.0000 | 0.0024 |
| skin_cracks | -0.0015 | 0.0014 | -0.0008 | 0.0024 | 1.0000 |

| Status | Count | Diam Mean (mm) | Hue Mean (deg) | Blemish Mean | Mould/Rot % | Skin Cracks % |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (Graded) | 562,962 | 70.04 | 40.92 | 0.0484 | 1.0100 | 2.0500 |
| 1 (No grade) | 3,858 | 62.90 | 40.82 | 0.0443 | 0.0000 | 0.0000 |
| 2 (Seen too few times) | 5,002 | 70.02 | 44.34 | 0.0643 | 1.1600 | 2.0400 |

**Key Feature Observations:** `diameter_mm` and `hue` are nearly uncorrelated (size and color vary independently). `blemish` shows a right-skewed tail and higher mean values on `Reject` and `Local` grades. `mould_rot` and `skin_cracks` are 100% concentrated in `Reject` among graded fruits (0.00% on `No grade`, and baseline 1.16% / 2.04% on `Seen too few times`), confirming that defect flags drive rejection rules.

![Fruit Diameter Distribution](figures/EDA/03_fruit_diameter_distribution.png)
*Figure 3 — Distribution of measured fruit diameters in millimeters (`571,822` measured fruits, excluding `1,742` structurally missing `status = 3` lost-fruit records without imputation; all valid extremes retained). Summary statistics for `hue`, `blemish`, `mould_rot`, and `skin_cracks` are provided in Section 6.1.*

## 7. Lane and Camera Performance Analysis

### 7.1 Overall Lane Performance

| Lane | Total Fruits | Fruits/sec | Fruits/min | Grading Completion % | No-Grade % | Seen-Too-Few % | Lost % | Tracking Error % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 97,950 | 6.7980 | 407.90 | 98.53 | 0.6860 | 0.5040 | 0.2750 | 0.7790 |
| 2 | 98,083 | 6.8080 | 408.45 | 98.51 | 0.6500 | 0.5240 | 0.3170 | 0.8410 |
| 3 | 97,653 | 6.7780 | 406.66 | 96.32 | 0.6740 | 2.6910 | 0.3130 | 3.0050 |
| 4 | 98,052 | 6.8050 | 408.32 | 98.54 | 0.6850 | 0.4980 | 0.2740 | 0.7720 |
| 5 | 97,846 | 6.7910 | 407.47 | 98.55 | 0.6770 | 0.4590 | 0.3160 | 0.7750 |
| 6 | 83,980 | 5.8290 | 349.72 | 98.50 | 0.6620 | 0.5110 | 0.3310 | 0.8420 |

### 7.2 High-Resolution Temporal Exploration (30-Second & 60-Second Windows)

**30-Second Window Tracking Error Summary:**

| Lane | 30s Mean Track Err % | 30s Median Track Err % | 30s Max Track Err % | 30s Windows >3% |
| --- | --- | --- | --- | --- |
| 1 | 0.7800 | 0.5155 | 2.5126 | 0 |
| 2 | 0.8417 | 0.9479 | 3.1250 | 1 |
| 3 | 3.0032 | 1.4706 | 11.76 | 189 |
| 4 | 0.7731 | 0.5102 | 3.3333 | 1 |
| 5 | 0.7758 | 0.5076 | 3.5176 | 2 |
| 6 | 0.8395 | 0.8969 | 4.0000 | 7 |

**30-Second Window Throughput Summary:**

| Lane | 30s Mean fps | 30s Median fps | 30s Min fps | 30s Max fps | 30s Windows <5 fps |
| --- | --- | --- | --- | --- | --- |
| 1 | 6.7981 | 6.8000 | 5.0333 | 7.2667 | 0 |
| 2 | 6.8072 | 6.8333 | 4.7000 | 7.2667 | 1 |
| 3 | 6.7777 | 6.8000 | 4.8667 | 7.3000 | 1 |
| 4 | 6.8056 | 6.8000 | 4.7333 | 7.3000 | 1 |
| 5 | 6.7911 | 6.8000 | 4.8667 | 7.2667 | 1 |
| 6 | 5.8282 | 6.7000 | 3.0333 | 7.2667 | 145 |

**Detected Elevated Tracking Error Periods (60-Second Windows > 3.0%):**

| Lane | Start (UTC) | End (UTC) | Duration (min) | Windows | Mean track_err_pct | Peak/Min track_err_pct |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 2026-12-01 10:24:00.000 UTC | 2026-12-01 12:00:00.000 UTC | 96.00 | 96 | 6.2400 | 9.8800 |

**Detected Low-Throughput / Feed-Starvation Periods (60-Second Windows < 5.0 fruits/s):**

| Lane | Start (UTC) | End (UTC) | Duration (min) | Windows | Mean throughput_fps | Peak/Min throughput_fps |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | 2026-12-01 08:48:00.000 UTC | 2026-12-01 10:00:00.000 UTC | 72.00 | 72 | 3.6100 | 3.1000 |

**Lane-Specific Anomalies vs. Machine-Wide Disturbances:**  
- **Lane 3 (Lane-Specific Tracking Degradation):** Lane 3 exhibits a markedly elevated `status == 2` (seen too few times) rate, pushing its overall tracking error rate to **3.00%** (more than 3.5× the 0.77%–0.84% baseline of Lanes 1, 2, 4, 5, and 6). Because `status == 3` (lost) remains similar to other lanes and no camera diagnostics exist in `feed2.db`, this is classified as an **observable tracking anomaly**, not a confirmed camera hardware failure.  
- **Lane 6 (Lane-Specific Feed Starvation / Reduced Throughput):** Lane 6 averages **5.83 fruits/s** (349.7 fruits/min) vs. **6.78–6.81 fruits/s** (~407–408 fruits/min) on Lanes 1–5 — a ~14.3% shortfall concentrated in specific low-feed periods visible in the 30s/60s plots.  
- **Machine-Wide Disturbance (`11:00:00–11:00:08 UTC`):** All 6 lanes simultaneously drop to 0 decisions during the 8-second encoder fault stop.

![Lane Throughput Over Time](figures/EDA/04_lane_throughput_over_time.png)
*Figure 4 — Per-lane throughput (fruits/s) in 60-second windows, accounting for actual window durations. Lane 6 shows a sustained throughput reduction between 08:48 and 10:00 UTC, and all lanes dip simultaneously at the 11:00 UTC belt stop (causes are not confirmed from telemetry alone).*

![Lane Tracking Error Rate Over Time](figures/EDA/05_lane_tracking_error_rate_over_time.png)
*Figure 5 — Per-lane tracking error rate `(status 2 + status 3) / total` (%) in 60-second windows (zero-decision windows treated as undefined). Lane 3 exhibits a sustained elevation from 10:24 UTC onward; this is an observable tracking anomaly, not a confirmed camera hardware fault.*

## 8. Machine Event Analysis

### 8.1 Event Types & Non-Belt-Speed Events

| Event Kind | Count |
| --- | --- |
| belt_speed | 2,883 |
| encoder_fault | 2 |
| run_start | 1 |
| plc_counters | 1 |
| run_stop | 1 |

| id | t_ms | kind | lane | value | text |
| --- | --- | --- | --- | --- | --- |
| 1 | 1,796,112,000,000 | run_start | NULL | NULL | NULL |
| 2,162 | 1,796,122,800,000 | encoder_fault | NULL | 1.0000 | NULL |
| 2,164 | 1,796,122,808,000 | encoder_fault | NULL | 0.0000 | NULL |
| 2,887 | 1,796,126,408,000 | plc_counters | NULL | NULL | {"decisions_received": 562962, "fires_sent": 562683, "camera_triggers": 691200} |
| 2,888 | 1,796,126,408,000 | run_stop | NULL | NULL | NULL |

### 8.2 Belt Speed Distribution, Encoder Faults & Machine Stops

- **Belt Speed (All 2,883 samples, median sampling interval 5.0 s):** mean = `7.9962` cups/s, std = `0.2158`, min = `0.00`, max = `8.08`.
- **Belt Speed (Running only, `value > 0`, 2,881 samples):** mean = `8.0017` cups/s, std = `0.0468`, min = `7.92`, max = `8.08` (tightly regulated around the documented 8.0 cups/s nominal speed).

**Encoder Fault Intervals:**

| Start (UTC) | End (UTC) | Start t_ms | End t_ms | Duration (s) |
| --- | --- | --- | --- | --- |
| 2026-12-01 11:00:00.000 UTC | 2026-12-01 11:00:08.000 UTC | 1,796,122,800,000 | 1,796,122,808,000 | 8.0000 |

**Machine Stops (`belt_speed == 0.0`):**

| Stop Start (UTC) | Next Speed Event (UTC) | Duration (s) | Context |
| --- | --- | --- | --- |
| 2026-12-01 11:00:00.000 UTC | 2026-12-01 11:00:08.000 UTC | 8.0000 | Mid-run stop (resumed at next belt_speed > 0) |
| 2026-12-01 12:00:08.000 UTC | 2026-12-01 12:00:08.000 UTC | 0.0000 | End-of-run stop (coincident with run_stop) |

**Temporal Association Between Encoder Fault, Belt Speed & Throughput:**

| Fault Window | Decisions 30s Before (fps) | Decisions During Fault | Decisions 30s After (fps) | Max Decision Gap (s) |
| --- | --- | --- | --- | --- |
| 2026-12-01 11:00:00.000 UTC → 2026-12-01 11:00:08.000 UTC | 40.67 | 0 | 40.13 | 8.1060 |

- **PLC Counters (`plc_counters` JSON at `run_stop`):** `decisions_received = 562,962`, `fires_sent = 562,683`, `camera_triggers = 691,200`. `decisions_received` matches `status == 0` decisions (562,962) exactly. `fires_sent` is 279 lower than `decisions_received` (plausibly cups still in transit between entry and outlet at `run_stop`, though unverified without PLC internal logs).
- **Association vs. Causality:** The `encoder_fault = 1` event, `belt_speed = 0.0`, and the ~8-second cessation of `decision` rows coincide at the exact same millisecond (`11:00:00.000 UTC`) and recover together at `11:00:08.000 UTC`. While this is a strong temporal association consistent with an interlock stop, the database alone does not prove whether the encoder fault caused the belt stop or both were triggered by an upstream PLC halt.

![Belt Speed Timeline](figures/EDA/06_belt_speed_timeline.png)
*Figure 6 — Full 4-hour step-style timeline of recorded belt speed (cups/s) relative to the nominal 8.0 cups/s reference, highlighting the 8.0-second encoder fault and zero-speed stop interval (temporal association only; physical causality is not confirmed).*

## 9. Solenoid Utilization Analysis

> **Scope Note:** All counts below represent **requested ejection commands** from the `decision` table (`outlet > 0`), **not** confirmed physical solenoid activations or successful fruit ejections. No failure rates or health scores are computed in Phase 1.

- **Total Requested Ejections:** 562,962
- **Active Solenoids:** **132 / 144** (mean = 4,264.9, std = 2,771.4, min = 531, median = 4,248.0, max = 13,958)
- **Unobserved Solenoids (12):** `[21, 22, 45, 46, 69, 70, 93, 94, 117, 118, 141, 142]` (precisely outlets 21 and 22 on all 6 lanes)
- **Top 5 Most-Requested Solenoids:** S66 (13,958), S65 (13,885), S18 (9,576), S113 (9,503), S42 (9,474)
- **Bottom 5 Active Solenoids:** S50 (531), S60 (573), S122 (644), S98 (656), S74 (670)

**Requested Ejections per Lane:**

| Lane | Requested Ejections | % of Total |
| --- | --- | --- |
| 1 | 96,515 | 17.14 |
| 2 | 96,620 | 17.16 |
| 3 | 94,061 | 16.71 |
| 4 | 96,623 | 17.16 |
| 5 | 96,426 | 17.13 |
| 6 | 82,717 | 14.69 |

**Requested Solenoid Ejections Over Time (30-Minute Windows):**

| Start Min | Lane 1 | Lane 2 | Lane 3 | Lane 4 | Lane 5 | Lane 6 | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 12,048 | 12,078 | 12,004 | 12,027 | 12,011 | 12,075 | 72,243 |
| 30 | 12,034 | 12,027 | 12,057 | 12,128 | 12,129 | 9,780 | 70,155 |
| 60 | 12,070 | 12,074 | 12,016 | 12,092 | 12,081 | 6,432 | 66,765 |
| 90 | 12,061 | 12,079 | 12,098 | 12,128 | 12,035 | 6,370 | 66,771 |
| 120 | 12,103 | 12,132 | 11,825 | 12,010 | 11,983 | 12,045 | 72,098 |
| 150 | 12,030 | 12,024 | 11,406 | 12,098 | 12,095 | 11,959 | 71,612 |
| 180 | 12,041 | 12,062 | 11,279 | 12,007 | 11,990 | 12,012 | 71,391 |
| 210 | 12,071 | 12,086 | 11,327 | 12,081 | 12,049 | 11,990 | 71,604 |
| 240 | 57 | 58 | 49 | 52 | 53 | 54 | 323 |

![Solenoid Utilization Heatmap](figures/EDA/07_solenoid_utilization_heatmap.png)
*Figure 7 — Requested ejection counts across all 144 configured solenoids (`6 lanes × 24 outlets`), with unobserved outlets 21–22 distinctly marked `N/A`. Represents requested sorting commands only — not confirmed physical firings, failure rates, or solenoid health.*

## 10. Sensor Hit Analysis (Raw, Unmatched)

**What a Lane-End Sensor Hit Represents:** Positioned 110 cups downstream of the entry line (6 cups past the last outlet, outlet 24), the lane-end optical sensor triggers whenever a cup arrives **still holding a fruit**. A hit can be completely **expected** (for any fruit with `outlet == 0`, i.e. `status` ∈ {1, 2, 3}, which rides intentionally to the lane end) **or** potentially indicate an **un-ejected fruit** whose assigned solenoid (`outlet > 0`) failed to eject it. Therefore, raw sensor hits must **not** all be classified as failures, and no decision-to-sensor-hit matching or fault labeling is performed in Phase 1.

- **Total Raw Sensor Hits:** **24,449** (101.81 hits/min, 1.697 hits/s)
- **First Sensor Hit Offset:** `13.750 s` after `run_start` (matches the documented 110 cups / 8 cups/s = 13.75 s travel time from entry line to lane-end sensor!)
- **Duplicates & Ordering:** Exact duplicates = `0`, same `(t_ms, lane)` = `0`, cross-lane simultaneous hits = `2,029`, globally monotonic = `True`, within-lane monotonic = `True`.
- **Cup-Index Distribution:** Covers all `2,047` cup indices (`1..2047`), mean = `11.94` hits/cup (std = `3.39`, min = `3`, max = `25`).

**Raw Sensor Hits per Lane:**

| Lane | Sensor Hits | % of Total Hits | Hits/min | Hits/sec |
| --- | --- | --- | --- | --- |
| 1 | 1,481 | 6.0600 | 6.1700 | 0.1028 |
| 2 | 3,189 | 13.04 | 13.28 | 0.2213 |
| 3 | 3,626 | 14.83 | 15.10 | 0.2517 |
| 4 | 7,222 | 29.54 | 30.07 | 0.5012 |
| 5 | 7,642 | 31.26 | 31.82 | 0.5304 |
| 6 | 1,289 | 5.2700 | 5.3700 | 0.0895 |

**Observation:** Lanes 4 and 5 record dramatically more raw lane-end sensor hits (7,222 and 7,642) than Lanes 1 and 6 (1,481 and 1,289), and Lanes 2 and 3 are also moderately elevated (3,189 and 3,626), even though `outlet == 0` counts are similar across lanes (except Lane 3's elevated `status == 2`). Confirming whether these excess hits represent missed ejections on specific solenoids requires Phase 3 (Fault Labeling) cup-index matching.

![Raw Sensor Hits by Lane](figures/EDA/08_raw_sensor_hits_by_lane.png)
*Figure 8 — Raw lane-end sensor-hit counts and percentages across all six lanes (`24,449` unmatched hits). Raw counts include both expected retained fruits (`outlet = 0`) and potential missed ejections; no matching or failure classification is performed in Phase 1.*

## 11. Visualizations Index

| Figure File | Description |
| --- | --- |
| `figures/EDA/01_decision_status_distribution.png` | Distribution of all four decision status categories with counts and percentages (grading completion rate is distinct from classification accuracy). |
| `figures/EDA/02_grade_family_distribution.png` | Distribution of successfully graded fruits across Export, Local, and Reject families (denominator = graded decisions). |
| `figures/EDA/03_fruit_diameter_distribution.png` | Histogram of measured fruit diameters in millimeters with mean and median (excluding structurally missing status = 3 rows). |
| `figures/EDA/04_lane_throughput_over_time.png` | Per-lane throughput (fruits/s) in 60-second windows, accounting for actual window durations and highlighting the recorded belt stop. |
| `figures/EDA/05_lane_tracking_error_rate_over_time.png` | Per-lane tracking error rate (%) in 60-second windows with zero-decision windows treated as undefined. |
| `figures/EDA/06_belt_speed_timeline.png` | Full 4-hour step-style belt-speed timeline with nominal 8.0 cups/s reference and highlighted encoder fault/stop interval. |
| `figures/EDA/07_solenoid_utilization_heatmap.png` | 6 × 24 heatmap of requested solenoid ejection counts across all 144 configured solenoids, distinguishing unobserved solenoids. |
| `figures/EDA/08_raw_sensor_hits_by_lane.png` | Raw lane-end sensor-hit counts and percentages across all six lanes (includes expected retained fruits and potential missed ejections). |

## 12. Dataset Limitations and Preliminary Model Feasibility

### 12.1 Key Dataset Limitations
1. **Synthetic / Dummy Origin:** The project README explicitly states the data (fruit, dimensions, faults) is dummy data conforming to the real machine's schema and numbering. Models trained here are proof-of-concept digital-twin prototypes and must be recalibrated/retrained on real factory data before production deployment.
2. **Single 4-Hour Run:** Only one continuous run (`2026-12-01 08:00:00` → `12:00:08 UTC`) is present. Multi-day wear, seasonal fruit variation, shift changes, and maintenance resets cannot be observed.
3. **Missing Direct Hardware Telemetry:** No solenoid coil current/voltage, pneumatic air pressure, mechanical cup-tip feedback, camera exposure/focus/illumination metrics, or environmental sensors exist.
4. **Incomplete Component Coverage:** 12 of 144 solenoids (outlets 21–22 on all 6 lanes) have zero requested ejections, so no model can assess their behavior from `feed2.db`.
5. **Indirect Fault Observability:** Because there is no per-outlet ejection sensor, suspected ejection failures can only be inferred indirectly in Phase 3 (Fault Labeling) by matching `sensor_hit` to the latest `decision` on `(lane, cup_index)`.
6. **No Ground-Truth Fault or Grade Labels Yet:** Neither confirmed mechanical faults nor manual grade verifications exist in the raw database.

### 12.2 Preliminary Model Feasibility Assessment
| Use Case | Feasibility | Evidence & Prerequisites |
| --- | --- | --- |
| 1. Solenoid Anomaly Detection | High (after Phase 3 fault labeling) | Strong raw lane-level sensor-hit asymmetry (Lanes 4–5 > 5× Lanes 1/6) suggests detectable anomalies, but requires Phase 3 cup-index matching to isolate per-solenoid miss bursts; cannot cover 12 unobserved solenoids. |
| 2. Camera & Tracking Anomaly Detection | High (ready after Phase 2 preprocessing & Phase 4 features) | Lane 3 tracking error (3.00% vs. ~0.8%) and Lane 6 feed starvation (~14.3% throughput drop) are directly observable in `decision` 30s/60s windows without fault labeling; distinguishes anomalies from confirmed hardware failure. |
| 3. Ejection Failure Prediction | Moderate (conditional on Phase 3 & Phase 4) | Depends on whether matched failures in Phase 3 show progressive degradation or feature/speed precursors in Phase 4 rather than purely random/instantaneous faults. Limited by single 4-hour run and lack of electrical/pneumatic telemetry. |
| 4. Solenoid Health Scoring | Moderate-High (after Phase 3 fault labeling) | Rolling failure-rate and activation-weighted health indices can be computed for the 132 active solenoids once Phase 3 fault labeling is complete; unobserved solenoids (21–22) must be marked 'Unknown / Unobserved'. |

> **Verification Boundary:** No missed ejections, physical solenoid failures, or camera hardware failures are claimed as confirmed in Phase 1. All solenoid-level fault conclusions require Phase 3 (Fault Labeling) cup-index matching before verification.

---
*End of Phase 1 EDA Report. Project workflow: Phase 1 (EDA) → Phase 2 (Data Preprocessing) → Phase 3 (Fault Labeling) → Phase 4 (Feature Engineering).*
