# Phase 3 — Physics-Based Fault Labeling Report (`preprocessed_4h.db` → `fault_labels_4h.db`)

- **Input Database (Read-Only):** `outputs_4h/preprocessed_4h.db` (150.04 MB, SHA-256: `6877a818a0e154fd...`)
- **Output Database:** `outputs_4h/fault_labels_4h.db` (114.58 MB)
- **Reproduction Command:** `uv run Fault_Labeling/main.py`
- **Labeling Version:** `phase3_v1.0`

## 1. Phase Objectives and Scope

Reconstruct auditable, physics-grounded ejection outcomes for the 4-hour fruit sorter run by matching lane-end `sensor_hit` records to preceding `decision` records using run boundaries, lane/cup identity, timestamps, and piecewise-constant estimated belt movement. No machine learning models, feature engineering, train/test splits, or composite health scores were created in this phase.

> **Critical Semantic Distinctions:**
> - **Observed Missed Ejection (`label = 1`)** ≠ **Confirmed Physical Solenoid Failure:** It indicates that a fruit assigned `outlet > 0` reached the lane-end sensor. Mechanical, pneumatic, cup-jam, or fruit-sticking causes cannot be distinguished from telemetry alone.
> - **No Observed Miss (`label = 0`)** ≠ **Confirmed Successful Ejection:** It indicates that the full plausible sensor-arrival window passed without a lane-end hit. There is no per-outlet sensor confirming the fruit landed in the correct bin.

## 2. Input Database and Machine Configuration

Reused `MachineConfig` from `Preprocessing/config.py` (documented assumptions from `README.md`, not field-calibrated measurements): **6 lanes**, **24 outlets/lane**, **144 solenoids** (`(lane - 1) * 24 + outlet`), cup indices `1..2047`, nominal belt speed `8.0` cups/s (pitch `0.12` m), decision offset `~4` cups, outlet `k` offset `12 + 4*(k-1)` cups, lane-end sensor offset `110` cups, and expected decision-to-sensor travel distance **`106.0` cups**.

## 3. Physics-Based Matching Methodology

1. Decisions are indexed by `(run_id, lane, cup_index)` and sorted by `(t_ms, id)`.
2. For each `sensor_hit`, binary search locates all strictly preceding decisions (`decision_t_ms < sensor_t_ms`) on the same `(run_id, lane, cup_index)`.
3. Every preceding candidate is evaluated by **belt-movement travel distance** `travel_distance_cups = sensor_belt_pos - decision_belt_pos` against the physically plausible window `[102.0, 110.0]` cups (residual `±4.0` cups around `106.0` cups).
4. Strict **one-to-one** matching is enforced: `0` candidates → `unmatched_sensor_hit`; `>1` candidates or multiple hits claiming the same decision → `ambiguous_sensor_hit`.
5. Using belt-movement distance instead of fixed wall-clock travel time makes matching immune to variable belt speed and the 8-second mid-run belt stop (where wall-clock travel time jumps from ~13.2 s to ~21.2 s while belt-movement distance stays ~106 cups).

## 4. Matching Tolerance Selection and Sensitivity

**Selected Tolerance:** **`±4.0` cups** (window `[102.0, 110.0]` cups). This value is grounded in documented geometry and telemetry uncertainty (~±1 cup decision-offset variation + ~±1.5–2 cups piecewise-constant 5-second belt-speed integration error + timing jitter), while remaining orders of magnitude smaller than one full 2,047-cup wrap-around cycle. *Exploratory Note:* Because residual bounds were inspected on the full 4-hour recording, this tolerance must be treated as a configurable assumption and validated on independent/training-only data in future real-machine deployments.

| Tolerance (±cups) | Window (cups) | Expected Hits | Observed Misses | Total Matched | Unmatched | Ambiguous | Matched % | Min Resid (cups) | Max Resid (cups) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | [105.0, 107.0] | 10,286 | 13,625 | 23,911 | 538 | 0 | 97.80% | -1.0000 | 0.8900 |
| 2.0000 | [104.0, 108.0] | 10,516 | 13,933 | 24,449 | 0 | 0 | 100.00% | -1.3820 | 0.8900 |
| 3.0000 | [103.0, 109.0] | 10,516 | 13,933 | 24,449 | 0 | 0 | 100.00% | -1.3820 | 0.8900 |
| 4.0000 | [102.0, 110.0] | 10,516 | 13,933 | 24,449 | 0 | 0 | 100.00% | -1.3820 | 0.8900 |
| 5.0000 | [101.0, 111.0] | 10,516 | 13,933 | 24,449 | 0 | 0 | 100.00% | -1.3820 | 0.8900 |
| 8.0000 | [98.0, 114.0] | 10,516 | 13,933 | 24,449 | 0 | 0 | 100.00% | -1.3820 | 0.8900 |

**Matched Residual & Timing Summary (at `±4.0` cups):** Travel distance range = `[104.618, 106.890]` cups (median `105.736`), residual range = `[-1.382, 0.890]` cups, travel time range = `[13.191, 21.234]` s (with hits crossing the 8 s encoder-fault belt stop matching cleanly at ~21.2 s travel time).

![Travel Distance Distribution](figures/Fault_Labeling/02_travel_distance_distribution.png)
*Figure 2 — Distribution of estimated decision-to-sensor travel distances for all valid matched sensor hits. All 24,449 hits cluster tightly between 104.62 and 106.89 cups, well inside the ±4.0-cup physical tolerance window.*

## 5. Sensor-Hit Classification Results

| Category | Count | % of Hits |
| --- | --- | --- |
| Expected Sensor Hit (`outlet == 0`) | 10,516 | 43.01% |
| Observed Missed Ejection (`outlet > 0`) | 13,933 | 56.99% |
| Unmatched Sensor Hit | 0 | 0.00% |
| Ambiguous Sensor Hit | 0 | 0.00% |
| TOTAL Sensor Hits | 24,449 | 100.00% |

![Sensor-Hit Classification](figures/Fault_Labeling/01_sensor_hit_classification.png)
*Figure 1 — Breakdown of all 24,449 raw lane-end sensor hits. 43.01% are expected hits from un-ejected (`outlet = 0`) fruit, 56.99% are observed missed ejections (`outlet > 0`), and zero hits are unmatched or ambiguous.*

## 6. Ejection Label Definitions and Distributions

| Label | Count | % of Requests | % of Completed |
| --- | --- | --- | --- |
| 0 — No Observed Miss | 548,482 | 97.428% | 97.523% |
| 1 — Observed Missed Ejection | 13,933 | 2.475% | 2.477% |
| NULL — Unknown / Censored | 547 | 0.097% | Excluded from denominator |
| TOTAL Ejection Requests (`outlet > 0`) | 562,962 | 100.000% | Completed = 562,415 |

- **Overall Observed Missed-Ejection Rate (`missed / completed`):** **`2.4774%`** (13,933 / 562,415).

![Ejection Outcome Distribution](figures/Fault_Labeling/03_ejection_outcome_distribution.png)
*Figure 3 — Distribution of positive (1), negative (0), and unknown/right-censored (NULL) ejection outcomes on a clearly labeled log10 scale, preserving full visibility of minority and censored classes.*

## 7. Unknown Outcomes and Censoring

**547** ejection requests (`0.0972%`) are assigned `ejection_failure_label = NULL` (`observation_complete = 0`, `observable_t_ms = NULL`). These are **never** forced into class `0` and are excluded from failure-rate denominators:

| Unknown Reason | Count |
| --- | --- |
| right_censored_incomplete_observation_window | 547 |

## 8. Outcome Availability and Observation Delays

- For `label = 1`, `observable_t_ms = sensor_t_ms` (when the lane-end hit occurs).
- For `label = 0`, `observable_t_ms` is the earliest millisecond when cumulative belt position reaches `decision_belt_pos + 110.0` cups (computed via piecewise-constant inversion of `machine_state`, properly pausing across belt stops).
- *Latency Approximation:* Because PLC/sensor acquisition reporting latency is undocumented, recorded event timestamps are used as an approximation of label availability. Phase 4 rolling features must only aggregate outcomes with `observable_t_ms <= current_decision_t_ms`.

| Outcome | Count | Mean Delay (s) | Std (s) | Min (s) | Median (s) | P99 (s) | Max (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Observed Missed Ejection (1) | 13,933 | 13.22 | 0.2150 | 13.19 | 13.21 | 13.23 | 21.23 |
| No Observed Miss (0) | 548,482 | 13.76 | 0.2520 | 13.61 | 13.75 | 13.85 | 21.76 |

![Outcome Availability Delay](figures/Fault_Labeling/04_outcome_availability_delay.png)
*Figure 4 — Outcome availability delay distribution (`observable_t_ms - decision_t_ms`). Positive outcomes become observable at ~13.21 s (median), negative outcomes after the full tolerance window at ~13.75 s (median), and cups spanning the 8-second belt stop form the secondary cluster at ~21–22 s.*

## 9. Solenoid-Level Descriptive Statistics

Across all **144 configured solenoids**: **96** active solenoids have `>= 1` observed missed ejection, **36** active solenoids have `0` observed misses, and **12** solenoids (outlets 21–22 across all 6 lanes) are **Unobserved** (0 ejection requests). *Consecutive-miss rule:* Unknown (`NULL`) outcomes interrupt/censor a consecutive sequence (resetting the streak to 0).

![Solenoid Failure Heatmap](figures/Fault_Labeling/05_solenoid_failure_heatmap.png)
*Figure 5 — 6 × 24 heatmap of observed missed-ejection rates across all 144 configured solenoids. Three solenoids stand out sharply against a <0.3% baseline (S103 at 95.9%, S90 at 60.9%, S37 at 26.2%), while unobserved outlets 21–22 are distinctly marked `N/A`.*

![Solenoid Failure Rate Ranking](figures/Fault_Labeling/06_solenoid_failure_rate_ranking.png)
*Figure 6 — Ranking of the top 12 active solenoids (filtered by completed observations ≥ 100) by observed missed-ejection rate with 95% Wilson score confidence intervals, confirming strong statistical separation of S103, S90, and S37 from baseline solenoids.*

**Solenoids with Observed Missed Ejections (Sorted by Miss Count):**

| Solenoid | Lane | Outlet | Coverage | Requested | Completed | Observed Misses (1) | No Observed Miss (0) | Unknown (NULL) | Observed Miss Rate % | Max Consec. Misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 103 | 5 | 7 | Active (Misses Observed) | 6,524 | 6,524 | 6,255 | 269 | 0 | 95.88 | 168 |
| 90 | 4 | 18 | Active (Misses Observed) | 9,444 | 9,438 | 5,748 | 3,690 | 6 | 60.90 | 5,746 |
| 37 | 2 | 13 | Active (Misses Observed) | 6,396 | 6,393 | 1,677 | 4,716 | 3 | 26.23 | 5 |
| 41 | 2 | 17 | Active (Misses Observed) | 9,375 | 9,361 | 8 | 9,353 | 14 | 0.0855 | 1 |
| 89 | 4 | 17 | Active (Misses Observed) | 9,436 | 9,428 | 8 | 9,420 | 8 | 0.0849 | 1 |
| 66 | 3 | 18 | Active (Misses Observed) | 13,958 | 13,938 | 7 | 13,931 | 20 | 0.0502 | 1 |
| 16 | 1 | 16 | Active (Misses Observed) | 4,703 | 4,701 | 6 | 4,695 | 2 | 0.1276 | 1 |
| 86 | 4 | 14 | Active (Misses Observed) | 6,509 | 6,509 | 6 | 6,503 | 0 | 0.0922 | 1 |
| 75 | 4 | 3 | Active (Misses Observed) | 6,445 | 6,441 | 6 | 6,435 | 4 | 0.0932 | 1 |
| 65 | 3 | 17 | Active (Misses Observed) | 13,885 | 13,870 | 6 | 13,864 | 15 | 0.0433 | 1 |
| 79 | 4 | 7 | Active (Misses Observed) | 6,461 | 6,459 | 5 | 6,454 | 2 | 0.0774 | 1 |
| 17 | 1 | 17 | Active (Misses Observed) | 9,468 | 9,453 | 5 | 9,448 | 15 | 0.0529 | 1 |
| 42 | 2 | 18 | Active (Misses Observed) | 9,474 | 9,463 | 5 | 9,458 | 11 | 0.0528 | 1 |
| 31 | 2 | 7 | Active (Misses Observed) | 6,442 | 6,439 | 5 | 6,434 | 3 | 0.0777 | 1 |
| 18 | 1 | 18 | Active (Misses Observed) | 9,576 | 9,570 | 5 | 9,565 | 6 | 0.0522 | 1 |
| 43 | 2 | 19 | Active (Misses Observed) | 4,743 | 4,742 | 5 | 4,737 | 1 | 0.1054 | 1 |
| 105 | 5 | 9 | Active (Misses Observed) | 6,601 | 6,591 | 5 | 6,586 | 10 | 0.0759 | 1 |
| 104 | 5 | 8 | Active (Misses Observed) | 5,671 | 5,667 | 5 | 5,662 | 4 | 0.0882 | 1 |
| 55 | 3 | 7 | Active (Misses Observed) | 4,258 | 4,258 | 4 | 4,254 | 0 | 0.0939 | 1 |
| 100 | 5 | 4 | Active (Misses Observed) | 2,690 | 2,685 | 4 | 2,681 | 5 | 0.1490 | 1 |
| 114 | 5 | 18 | Active (Misses Observed) | 9,437 | 9,427 | 4 | 9,423 | 10 | 0.0424 | 1 |
| 85 | 4 | 13 | Active (Misses Observed) | 6,614 | 6,604 | 4 | 6,600 | 10 | 0.0606 | 1 |
| 72 | 3 | 24 | Active (Misses Observed) | 3,590 | 3,585 | 4 | 3,581 | 5 | 0.1116 | 1 |
| 91 | 4 | 19 | Active (Misses Observed) | 4,799 | 4,793 | 4 | 4,789 | 6 | 0.0835 | 1 |
| 23 | 1 | 23 | Active (Misses Observed) | 2,681 | 2,679 | 4 | 2,675 | 2 | 0.1493 | 1 |
| 40 | 2 | 16 | Active (Misses Observed) | 4,787 | 4,782 | 4 | 4,778 | 5 | 0.0836 | 1 |
| 29 | 2 | 5 | Active (Misses Observed) | 6,636 | 6,631 | 4 | 6,627 | 5 | 0.0603 | 1 |
| 13 | 1 | 13 | Active (Misses Observed) | 6,549 | 6,543 | 4 | 6,539 | 6 | 0.0611 | 1 |
| 113 | 5 | 17 | Active (Misses Observed) | 9,503 | 9,492 | 4 | 9,488 | 11 | 0.0421 | 1 |
| 129 | 6 | 9 | Active (Misses Observed) | 5,671 | 5,661 | 4 | 5,657 | 10 | 0.0707 | 1 |
| 125 | 6 | 5 | Active (Misses Observed) | 5,483 | 5,475 | 4 | 5,471 | 8 | 0.0731 | 1 |
| 14 | 1 | 14 | Active (Misses Observed) | 6,490 | 6,483 | 3 | 6,480 | 7 | 0.0463 | 1 |
| 3 | 1 | 3 | Active (Misses Observed) | 6,361 | 6,354 | 3 | 6,351 | 7 | 0.0472 | 1 |
| 9 | 1 | 9 | Active (Misses Observed) | 6,533 | 6,530 | 3 | 6,527 | 3 | 0.0459 | 1 |
| 1 | 1 | 1 | Active (Misses Observed) | 1,594 | 1,594 | 3 | 1,591 | 0 | 0.1882 | 1 |
| 71 | 3 | 23 | Active (Misses Observed) | 3,493 | 3,489 | 3 | 3,486 | 4 | 0.0860 | 1 |
| 99 | 5 | 3 | Active (Misses Observed) | 6,373 | 6,370 | 3 | 6,367 | 3 | 0.0471 | 1 |
| 109 | 5 | 13 | Active (Misses Observed) | 6,458 | 6,455 | 3 | 6,452 | 3 | 0.0465 | 1 |
| 137 | 6 | 17 | Active (Misses Observed) | 8,013 | 8,001 | 3 | 7,998 | 12 | 0.0375 | 1 |
| 48 | 2 | 24 | Active (Misses Observed) | 2,605 | 2,605 | 3 | 2,602 | 0 | 0.1152 | 1 |
| 52 | 3 | 4 | Active (Misses Observed) | 2,112 | 2,112 | 3 | 2,109 | 0 | 0.1420 | 1 |
| 67 | 3 | 19 | Active (Misses Observed) | 6,889 | 6,876 | 3 | 6,873 | 13 | 0.0436 | 1 |
| 51 | 3 | 3 | Active (Misses Observed) | 4,154 | 4,153 | 3 | 4,150 | 1 | 0.0722 | 1 |
| 78 | 4 | 6 | Active (Misses Observed) | 5,393 | 5,388 | 3 | 5,385 | 5 | 0.0557 | 1 |
| 27 | 2 | 3 | Active (Misses Observed) | 6,462 | 6,455 | 3 | 6,452 | 7 | 0.0465 | 1 |
| 38 | 2 | 14 | Active (Misses Observed) | 6,462 | 6,455 | 3 | 6,452 | 7 | 0.0465 | 1 |
| 26 | 2 | 2 | Active (Misses Observed) | 673 | 673 | 2 | 671 | 0 | 0.2972 | 1 |
| 32 | 2 | 8 | Active (Misses Observed) | 5,524 | 5,520 | 2 | 5,518 | 4 | 0.0362 | 1 |
| 138 | 6 | 18 | Active (Misses Observed) | 8,060 | 8,052 | 2 | 8,050 | 8 | 0.0248 | 1 |
| 133 | 6 | 13 | Active (Misses Observed) | 5,590 | 5,590 | 2 | 5,588 | 0 | 0.0358 | 1 |
| 123 | 6 | 3 | Active (Misses Observed) | 5,440 | 5,433 | 2 | 5,431 | 7 | 0.0368 | 1 |
| 119 | 5 | 23 | Active (Misses Observed) | 2,692 | 2,690 | 2 | 2,688 | 2 | 0.0743 | 1 |
| 127 | 6 | 7 | Active (Misses Observed) | 5,660 | 5,654 | 2 | 5,652 | 6 | 0.0354 | 1 |
| 136 | 6 | 16 | Active (Misses Observed) | 4,008 | 4,003 | 2 | 4,001 | 5 | 0.0500 | 1 |
| 110 | 5 | 14 | Active (Misses Observed) | 6,415 | 6,407 | 2 | 6,405 | 8 | 0.0312 | 1 |
| 101 | 5 | 5 | Active (Misses Observed) | 6,480 | 6,474 | 2 | 6,472 | 6 | 0.0309 | 1 |
| 33 | 2 | 9 | Active (Misses Observed) | 6,474 | 6,465 | 2 | 6,463 | 9 | 0.0309 | 1 |
| 4 | 1 | 4 | Active (Misses Observed) | 2,693 | 2,689 | 2 | 2,687 | 4 | 0.0744 | 1 |
| 24 | 1 | 24 | Active (Misses Observed) | 2,786 | 2,784 | 2 | 2,782 | 2 | 0.0718 | 1 |
| 7 | 1 | 7 | Active (Misses Observed) | 6,500 | 6,490 | 2 | 6,488 | 10 | 0.0308 | 1 |
| 58 | 3 | 10 | Active (Misses Observed) | 2,117 | 2,115 | 2 | 2,113 | 2 | 0.0946 | 1 |
| 73 | 4 | 1 | Active (Misses Observed) | 1,609 | 1,607 | 2 | 1,605 | 2 | 0.1245 | 1 |
| 62 | 3 | 14 | Active (Misses Observed) | 4,292 | 4,289 | 2 | 4,287 | 3 | 0.0466 | 1 |
| 115 | 5 | 19 | Active (Misses Observed) | 4,884 | 4,880 | 2 | 4,878 | 4 | 0.0410 | 1 |
| 95 | 4 | 23 | Active (Misses Observed) | 2,682 | 2,681 | 2 | 2,679 | 1 | 0.0746 | 1 |
| 34 | 2 | 10 | Active (Misses Observed) | 2,857 | 2,857 | 1 | 2,856 | 0 | 0.0350 | 1 |
| 28 | 2 | 4 | Active (Misses Observed) | 2,777 | 2,775 | 1 | 2,774 | 2 | 0.0360 | 1 |
| 30 | 2 | 6 | Active (Misses Observed) | 5,453 | 5,445 | 1 | 5,444 | 8 | 0.0184 | 1 |
| 10 | 1 | 10 | Active (Misses Observed) | 2,885 | 2,882 | 1 | 2,881 | 3 | 0.0347 | 1 |
| 6 | 1 | 6 | Active (Misses Observed) | 5,491 | 5,485 | 1 | 5,484 | 6 | 0.0182 | 1 |
| 5 | 1 | 5 | Active (Misses Observed) | 6,451 | 6,442 | 1 | 6,441 | 9 | 0.0155 | 1 |
| 20 | 1 | 20 | Active (Misses Observed) | 1,220 | 1,217 | 1 | 1,216 | 3 | 0.0822 | 1 |
| 35 | 2 | 11 | Active (Misses Observed) | 1,837 | 1,835 | 1 | 1,834 | 2 | 0.0545 | 1 |
| 64 | 3 | 16 | Active (Misses Observed) | 7,146 | 7,136 | 1 | 7,135 | 10 | 0.0140 | 1 |
| 47 | 2 | 23 | Active (Misses Observed) | 2,706 | 2,703 | 1 | 2,702 | 3 | 0.0370 | 1 |
| 54 | 3 | 6 | Active (Misses Observed) | 4,184 | 4,182 | 1 | 4,181 | 2 | 0.0239 | 1 |
| 60 | 3 | 12 | Active (Misses Observed) | 573 | 573 | 1 | 572 | 0 | 0.1745 | 1 |
| 56 | 3 | 8 | Active (Misses Observed) | 4,325 | 4,323 | 1 | 4,322 | 2 | 0.0231 | 1 |
| 59 | 3 | 11 | Active (Misses Observed) | 1,131 | 1,131 | 1 | 1,130 | 0 | 0.0884 | 1 |
| 68 | 3 | 20 | Active (Misses Observed) | 1,856 | 1,854 | 1 | 1,853 | 2 | 0.0539 | 1 |
| 80 | 4 | 8 | Active (Misses Observed) | 5,524 | 5,515 | 1 | 5,514 | 9 | 0.0181 | 1 |
| 81 | 4 | 9 | Active (Misses Observed) | 6,649 | 6,641 | 1 | 6,640 | 8 | 0.0151 | 1 |
| 83 | 4 | 11 | Active (Misses Observed) | 1,772 | 1,771 | 1 | 1,770 | 1 | 0.0565 | 1 |
| 84 | 4 | 12 | Active (Misses Observed) | 741 | 741 | 1 | 740 | 0 | 0.1350 | 1 |
| 74 | 4 | 2 | Active (Misses Observed) | 670 | 670 | 1 | 669 | 0 | 0.1493 | 1 |
| 77 | 4 | 5 | Active (Misses Observed) | 6,527 | 6,522 | 1 | 6,521 | 5 | 0.0153 | 1 |
| 97 | 5 | 1 | Active (Misses Observed) | 1,590 | 1,589 | 1 | 1,588 | 1 | 0.0629 | 1 |
| 102 | 5 | 6 | Active (Misses Observed) | 5,616 | 5,612 | 1 | 5,611 | 4 | 0.0178 | 1 |
| 106 | 5 | 10 | Active (Misses Observed) | 2,809 | 2,809 | 1 | 2,808 | 0 | 0.0356 | 1 |
| 96 | 4 | 24 | Active (Misses Observed) | 2,685 | 2,682 | 1 | 2,681 | 3 | 0.0373 | 1 |
| 120 | 5 | 24 | Active (Misses Observed) | 2,585 | 2,582 | 1 | 2,581 | 3 | 0.0387 | 1 |
| 121 | 6 | 1 | Active (Misses Observed) | 1,372 | 1,371 | 1 | 1,370 | 1 | 0.0729 | 1 |
| 124 | 6 | 4 | Active (Misses Observed) | 2,385 | 2,380 | 1 | 2,379 | 5 | 0.0420 | 1 |
| 130 | 6 | 10 | Active (Misses Observed) | 2,513 | 2,511 | 1 | 2,510 | 2 | 0.0398 | 1 |
| 139 | 6 | 19 | Active (Misses Observed) | 3,914 | 3,910 | 1 | 3,909 | 4 | 0.0256 | 1 |
| 140 | 6 | 20 | Active (Misses Observed) | 1,123 | 1,123 | 1 | 1,122 | 0 | 0.0890 | 1 |

## 10. Lane-Level Descriptive Statistics

| Lane | Requested | Completed | Observed Misses (1) | No Observed Miss (0) | Unknown (NULL) | Observed Miss Rate % | Max Consec. Misses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 96,515 | 96,415 | 46 | 96,369 | 100 | 0.0477 | 1 |
| 2 | 96,620 | 96,526 | 1,728 | 94,798 | 94 | 1.7902 | 3 |
| 3 | 94,061 | 93,975 | 43 | 93,932 | 86 | 0.0458 | 1 |
| 4 | 96,623 | 96,538 | 5,795 | 90,743 | 85 | 6.0028 | 4 |
| 5 | 96,426 | 96,339 | 6,295 | 90,044 | 87 | 6.5342 | 2 |
| 6 | 82,717 | 82,622 | 26 | 82,596 | 95 | 0.0315 | 1 |

**Outlet-Level Summary (All 24 Outlets):**

| Outlet | Requested | Completed | Observed Misses (1) | No Observed Miss (0) | Unknown (NULL) | Observed Miss Rate % | Max Consec. Misses |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 8,826 | 8,819 | 7 | 8,812 | 7 | 0.0794 | 1 |
| 2 | 3,857 | 3,854 | 3 | 3,851 | 3 | 0.0778 | 1 |
| 3 | 35,235 | 35,206 | 20 | 35,186 | 29 | 0.0568 | 1 |
| 4 | 15,481 | 15,462 | 11 | 15,451 | 19 | 0.0711 | 1 |
| 5 | 35,768 | 35,734 | 12 | 35,722 | 34 | 0.0336 | 1 |
| 6 | 30,931 | 30,902 | 7 | 30,895 | 29 | 0.0227 | 1 |
| 7 | 35,845 | 35,824 | 6,273 | 29,551 | 21 | 17.51 | 5 |
| 8 | 31,290 | 31,261 | 9 | 31,252 | 29 | 0.0288 | 1 |
| 9 | 36,243 | 36,201 | 15 | 36,186 | 42 | 0.0414 | 1 |
| 10 | 15,932 | 15,922 | 6 | 15,916 | 10 | 0.0377 | 1 |
| 11 | 9,741 | 9,733 | 3 | 9,730 | 8 | 0.0308 | 1 |
| 12 | 4,200 | 4,193 | 2 | 4,191 | 7 | 0.0477 | 1 |
| 13 | 35,845 | 35,823 | 1,690 | 34,133 | 22 | 4.7176 | 4 |
| 14 | 35,768 | 35,734 | 16 | 35,718 | 34 | 0.0448 | 1 |
| 15 | 7,368 | 7,359 | 0 | 7,359 | 9 | 0.0000 | 0 |
| 16 | 30,068 | 30,036 | 13 | 30,023 | 32 | 0.0433 | 1 |
| 17 | 59,680 | 59,605 | 34 | 59,571 | 75 | 0.0570 | 1 |
| 18 | 59,949 | 59,888 | 5,771 | 54,117 | 61 | 9.6363 | 4 |
| 19 | 29,933 | 29,900 | 15 | 29,885 | 33 | 0.0502 | 1 |
| 20 | 7,951 | 7,938 | 3 | 7,935 | 13 | 0.0378 | 1 |
| 21 | 0 | 0 | 0 | 0 | 0 | NULL | 0 |
| 22 | 0 | 0 | 0 | 0 | 0 | NULL | 0 |
| 23 | 16,526 | 16,511 | 12 | 16,499 | 15 | 0.0727 | 1 |
| 24 | 16,525 | 16,510 | 11 | 16,499 | 15 | 0.0666 | 1 |

## 11. Temporal Failure Patterns

Top solenoids by observed missed ejections and their active 5-minute windows (characterizing persistent vs. sudden-onset vs. intermittent patterns without assigning confirmed physical root causes):

| Solenoid | Lane | Outlet | Observed Misses | Overall Miss Rate % | First Miss Bin (min) | Last Miss Bin (min) | Active Miss Bins (5m) | Peak 5m Rate % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 103 | 5 | 7 | 6,255 | 95.88 | 0 | 235 | 48 | 100.00 |
| 90 | 4 | 18 | 5,748 | 60.90 | 20 | 235 | 31 | 100.00 |
| 37 | 2 | 13 | 1,677 | 26.23 | 0 | 235 | 48 | 35.25 |
| 41 | 2 | 17 | 8 | 0.0900 | 5 | 210 | 8 | 0.5400 |
| 89 | 4 | 17 | 8 | 0.0800 | 120 | 235 | 8 | 0.5400 |
| 66 | 3 | 18 | 7 | 0.0500 | 5 | 230 | 6 | 0.5300 |
| 16 | 1 | 16 | 6 | 0.1300 | 5 | 235 | 5 | 1.9400 |
| 86 | 4 | 14 | 6 | 0.0900 | 55 | 230 | 6 | 0.7900 |
| 75 | 4 | 3 | 6 | 0.0900 | 30 | 230 | 6 | 0.8800 |
| 65 | 3 | 17 | 6 | 0.0400 | 20 | 170 | 6 | 0.5500 |

![Temporal Failure Patterns](figures/Fault_Labeling/07_temporal_failure_patterns.png)
*Figure 7 — Evolution of observed missed-ejection rates in 10-minute `observable_t_ms` windows (minimum 30 completed observations/bin) for dynamically selected solenoids: S103 exhibits persistent ~96% misses, S90 transitions abruptly from ~0% to 100% near minute 95, and S37 exhibits persistent ~26% intermittent misses.*

## 12. Figures Index

| Figure | Description |
| --- | --- |
| `figures/Fault_Labeling/01_sensor_hit_classification.png` | Classification of all 24,449 lane-end sensor hits into expected hits, observed missed ejections, unmatched, and ambiguous categories. |
| `figures/Fault_Labeling/02_travel_distance_distribution.png` | Distribution of estimated decision-to-sensor travel distances for all valid matched hits relative to the 106-cup expectation and ±4.0-cup tolerance. |
| `figures/Fault_Labeling/03_ejection_outcome_distribution.png` | Distribution of positive (1), negative (0), and unknown/right-censored (NULL) ejection outcomes on a clearly labeled log10 scale. |
| `figures/Fault_Labeling/04_outcome_availability_delay.png` | Outcome availability delay distribution distinguishing observed misses (label 1) and completed negative outcomes (label 0), including the belt-stop delay cluster. |
| `figures/Fault_Labeling/05_solenoid_failure_heatmap.png` | 6 × 24 solenoid observed missed-ejection rate heatmap clearly distinguishing unobserved solenoids (outlets 21–22) from active zero-miss solenoids. |
| `figures/Fault_Labeling/06_solenoid_failure_rate_ranking.png` | Ranking of top 12 solenoids (completed observations ≥ 100) by observed missed-ejection rate with 95% Wilson confidence intervals. |
| `figures/Fault_Labeling/07_temporal_failure_patterns.png` | Temporal evolution of observed missed-ejection rates in 10-minute `observable_t_ms` windows (minimum 30 completed observations/window) for dynamically selected solenoids. |

## 13. Validation and Leakage-Test Results

### 13.1 Automated Database & Physics Validation Suite

| Validation Check | Status | Details |
| --- | --- | --- |
| Input preprocessed_4h.db unchanged | PASS | SHA-256=6877a818a0e154fd... |
| Output SQLite integrity_check | PASS | PRAGMA integrity_check=['ok'] |
| Every sensor_hit classified once (unique PK) | PASS | 24,449 sensor_hit_matches == 24,449 sensor_hits |
| Every ejection request labeled once (unique PK, outlet > 0 only) | PASS | 562,962 ejection_labels == 562,962 decisions with outlet > 0 |
| Valid FKs & no cross-run/cross-lane/cup mismatches | PASS | Verified across 24,449 matched pairs (decision_t_ms < sensor_t_ms) |
| Physically plausible distances & strict 1-to-1 matching | PASS | Travel distance range [104.62, 106.89] cups within [102.0, 110.0] |
| Solenoid mapping valid & expected hits excluded from failures | PASS | 10,516 expected hits (outlet=0) completely excluded from ejection_labels |
| Label category & NULL accounting consistency | PASS | pos=13,933, neg=548,482, unknown=547 (sum=562,962) |
| Valid outcome availability timestamps (`decision_t_ms <= observable_t_ms <= run_end`) | PASS | Delay range: [13.191s, 21.756s] |
| Variable belt speed & belt-stop matching | PASS | 20 hits spanning the 8s belt stop matched with max \|resid\|=0.648 cups |
| Cup-index wrap-around matching | PASS | 1,214 boundary cup-index hits (<=50 or >=2000) matched cleanly |
| Recording-end right-censoring (no premature negative labels) | PASS | 547 end-of-run decisions without full observation window preserved as NULL |
| Metadata table populated | PASS | 10 metadata entries written |
| Causal prefix-replay test (4 temporal cutoffs) | PASS | All 4 cutoffs PASSED with zero future-label leakage |

### 13.2 Causal Prefix-Replay Test (Frozen Tolerance Across 4 Cutoffs)

| Cutoff Scenario | Cutoff (UTC) | Ejection Requests <= Cutoff | Finalized & Identical | Unresolved (Censored) | Status |
| --- | --- | --- | --- | --- | --- |
| Before encoder fault (mid-run) | 2026-12-01T09:30:00.000Z | 209,163 | 208,646 | 517 | PASS |
| During encoder fault / belt stop | 2026-12-01T11:00:04.000Z | 419,644 | 419,100 | 544 | PASS |
| Shortly after encoder fault recovery | 2026-12-01T11:00:28.000Z | 420,417 | 419,888 | 529 | PASS |
| Near recording end (censoring boundary) | 2026-12-01T11:59:53.000Z | 562,364 | 561,820 | 544 | PASS |

## 14. Data Limitations and Readiness for Phase 4

- **Indirect Observability Only:** Lane-end hits confirm a fruit remained in its cup, not whether the fault was electrical, pneumatic, mechanical, or fruit-induced; absence of a hit does not directly confirm correct-bin delivery.
- **Single 4-Hour Dummy Dataset:** Results are proof-of-concept digital-twin prototypes and do not establish production-level reliability.
- **Unobserved Components:** 12 solenoids (outlets 21–22) have zero requests and cannot be evaluated.
- **Readiness for Phase 4 — Feature Engineering:** **Ready.** `outputs_4h/fault_labels_4h.db` provides verified, leak-free `ejection_failure_label` targets, `observable_t_ms` availability boundaries for causal rolling features, and clean join keys (`decision_id`, `sensor_hit_id`) to `outputs_4h/preprocessed_4h.db`.

---
*End of Phase 3 Fault Labeling Report. Halting here per stop condition pending review and approval before Phase 4 — Feature Engineering.*
