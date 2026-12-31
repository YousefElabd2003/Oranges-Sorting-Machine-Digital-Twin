using System;
using System.Collections.Generic;
using SolenoidAnomalyCore.Config;
using SolenoidAnomalyCore.Models;
using SolenoidAnomalyCore.Preprocessing;

namespace SolenoidAnomalyCore.Labeling
{
    /// <summary>
    /// Exact online port of `Fault_Labeling/{matching,labeling}.py`:
    /// - Physics-based 1-to-1 sensor_hit &lt;-&gt; decision matching within `[expected - tol, expected + tol]` cups.
    /// - Preserves belt stops, ambiguous matches (&gt;1 candidate or duplicate decision claim -&gt; unknown),
    ///   and run-end right-censoring.
    /// - Finalizes `no_observed_miss` (0) ONLY when cumulative belt travel crosses `+110.0` cups AND
    ///   `t_cross &lt;= watermarkTMs` (no premature negative finalization under delayed sensor feedback).
    /// - Belt-position-based pruning ONLY (never wall-clock pruning during conveyor stops).
    /// </summary>
    public sealed class OnlineFaultLabeler
    {
        private sealed class IndexedDecision
        {
            public long DecisionId;
            public int RunId;
            public long TMs;
            public int Lane;
            public int CupIndex;
            public int Outlet;
            public int? Solenoid;
            public double? BeltPosCups;
            public EjectionOutcomeRecord? EjectionOutcome;
            public SensorHitMatchRecord? ClaimedByHit;
            public bool IsSettled;
        }

        private readonly MachineSection _machine;
        private readonly double _expectedDist;
        private readonly double _tol;
        private readonly double _minDist;
        private readonly double _maxDist;
        private readonly double _pruneDist;

        private readonly Dictionary<(int runId, int lane, int cup), List<IndexedDecision>> _byCup =
            new Dictionary<(int, int, int), List<IndexedDecision>>();
        private readonly List<IndexedDecision> _pendingEjections = new List<IndexedDecision>();
        private readonly List<SensorHitMatchRecord> _matches = new List<SensorHitMatchRecord>();
        private readonly List<EjectionOutcomeRecord> _allEjectionOutcomes = new List<EjectionOutcomeRecord>();
        private readonly Dictionary<long, EjectionOutcomeRecord> _outcomeByDecisionId =
            new Dictionary<long, EjectionOutcomeRecord>();

        public IReadOnlyList<SensorHitMatchRecord> Matches => _matches;
        public IReadOnlyList<EjectionOutcomeRecord> EjectionOutcomes => _allEjectionOutcomes;
        public int ActivePendingEjectionsCount => _pendingEjections.Count;

        public bool TryGetEjectionOutcome(long decisionId, out EjectionOutcomeRecord outcome)
            => _outcomeByDecisionId.TryGetValue(decisionId, out outcome!);

        public OnlineFaultLabeler(MachineSection machine)
        {
            _machine = machine;
            _expectedDist = machine.ExpectedDecisionToSensorCups;
            _tol = machine.DistanceToleranceCups;
            _minDist = _expectedDist - _tol;
            _maxDist = _expectedDist + _tol;
            _pruneDist = _maxDist + machine.PruningSafetyMarginCups;
        }

        public EjectionOutcomeRecord? OnDecision(int runId, RawDecision dec, double? beltPosCups)
        {
            EjectionOutcomeRecord? outcome = null;
            if (dec.Outlet > 0)
            {
                int solId = dec.Solenoid ?? ((dec.Lane - 1) * _machine.OutletsPerLane + dec.Outlet);
                outcome = new EjectionOutcomeRecord
                {
                    DecisionId = dec.Id,
                    RunId = runId,
                    DecisionTMs = dec.TMs,
                    Lane = dec.Lane,
                    CupIndex = dec.CupIndex,
                    Outlet = dec.Outlet,
                    SolenoidId = solId,
                    DecisionBeltPosCups = beltPosCups,
                    OutcomeStatus = "pending",
                    OutcomeReason = "in_flight",
                    ObservationComplete = false,
                    IsSettled = false
                };
                _allEjectionOutcomes.Add(outcome);
                _outcomeByDecisionId[dec.Id] = outcome;
            }

            var idxDec = new IndexedDecision
            {
                DecisionId = dec.Id,
                RunId = runId,
                TMs = dec.TMs,
                Lane = dec.Lane,
                CupIndex = dec.CupIndex,
                Outlet = dec.Outlet,
                Solenoid = dec.Solenoid,
                BeltPosCups = beltPosCups,
                EjectionOutcome = outcome,
                IsSettled = (dec.Outlet == 0)
            };

            var key = (runId, dec.Lane, dec.CupIndex);
            if (!_byCup.TryGetValue(key, out var list))
            {
                list = new List<IndexedDecision>(4);
                _byCup[key] = list;
            }
            list.Add(idxDec);

            if (outcome != null)
            {
                _pendingEjections.Add(idxDec);
            }
            return outcome;
        }

        public SensorHitMatchRecord OnSensorHit(int runId, RawSensorHit hit, double? hitPosCups)
        {
            if (!hitPosCups.HasValue)
            {
                return RecordUnmatched(runId, hit, "missing_sensor_belt_position");
            }

            var key = (runId, hit.Lane, hit.CupIndex);
            if (!_byCup.TryGetValue(key, out var list) || list.Count == 0)
            {
                return RecordUnmatched(runId, hit, "no_decision_for_lane_cup");
            }

            var plausible = new List<IndexedDecision>(2);
            for (int i = 0; i < list.Count; i++)
            {
                IndexedDecision cand = list[i];
                if (cand.TMs >= hit.TMs) break; // strictly preceding decisions only
                if (!cand.BeltPosCups.HasValue) continue;
                double dist = hitPosCups.Value - cand.BeltPosCups.Value;
                if (dist >= _minDist && dist <= _maxDist)
                {
                    plausible.Add(cand);
                }
            }

            if (plausible.Count == 0)
            {
                return RecordUnmatched(runId, hit, "no_candidate_within_distance_tolerance");
            }

            if (plausible.Count > 1)
            {
                for (int i = 0; i < plausible.Count; i++)
                {
                    MarkDecisionAmbiguous(plausible[i]);
                }
                var amb = new SensorHitMatchRecord
                {
                    SensorHitId = hit.Id,
                    DecisionId = null,
                    RunId = runId,
                    Lane = hit.Lane,
                    CupIndex = hit.CupIndex,
                    SensorTMs = hit.TMs,
                    CandidateCount = plausible.Count,
                    MatchStatus = "ambiguous_sensor_hit",
                    MatchReason = "multiple_plausible_decisions"
                };
                _matches.Add(amb);
                return amb;
            }

            IndexedDecision winner = plausible[0];
            if (winner.ClaimedByHit != null)
            {
                // Enforce strict 1-to-1: invalidate both the previous hit and current hit
                SensorHitMatchRecord prev = winner.ClaimedByHit;
                prev.MatchStatus = "ambiguous_sensor_hit";
                prev.MatchReason = "multiple_sensor_hits_same_decision";
                prev.DecisionId = null;
                prev.DecisionTMs = null;
                prev.Outlet = null;
                prev.Solenoid = null;
                MarkDecisionAmbiguous(winner);

                var conflict = new SensorHitMatchRecord
                {
                    SensorHitId = hit.Id,
                    DecisionId = null,
                    RunId = runId,
                    Lane = hit.Lane,
                    CupIndex = hit.CupIndex,
                    SensorTMs = hit.TMs,
                    CandidateCount = 1,
                    MatchStatus = "ambiguous_sensor_hit",
                    MatchReason = "multiple_sensor_hits_same_decision"
                };
                _matches.Add(conflict);
                return conflict;
            }

            double travelDist = hitPosCups.Value - winner.BeltPosCups!.Value;
            double resid = travelDist - _expectedDist;
            string status;
            string reason;

            if (winner.Outlet == 0)
            {
                status = "expected_sensor_hit";
                reason = "matched_decision_outlet_zero";
            }
            else
            {
                int expectedSol = (hit.Lane - 1) * _machine.OutletsPerLane + winner.Outlet;
                if (winner.Solenoid.HasValue && winner.Solenoid.Value == expectedSol)
                {
                    status = "observed_missed_ejection";
                    reason = "matched_ejection_request";
                }
                else
                {
                    status = "ambiguous_sensor_hit";
                    reason = "invalid_solenoid_mapping";
                    MarkDecisionAmbiguous(winner);
                }
            }

            var rec = new SensorHitMatchRecord
            {
                SensorHitId = hit.Id,
                DecisionId = winner.DecisionId,
                RunId = runId,
                Lane = hit.Lane,
                CupIndex = hit.CupIndex,
                SensorTMs = hit.TMs,
                DecisionTMs = winner.TMs,
                Outlet = winner.Outlet,
                Solenoid = winner.Solenoid,
                TravelDistanceCups = travelDist,
                DistanceResidualCups = resid,
                CandidateCount = 1,
                MatchStatus = status,
                MatchReason = reason
            };
            winner.ClaimedByHit = rec;
            _matches.Add(rec);

            if (status == "observed_missed_ejection" && winner.EjectionOutcome != null && !winner.EjectionOutcome.IsAmbiguous)
            {
                var o = winner.EjectionOutcome;
                o.MatchedSensorHitId = hit.Id;
                o.EjectionFailureLabel = 1;
                o.OutcomeStatus = "observed_missed_ejection";
                o.OutcomeReason = "matched_lane_end_sensor_hit";
                o.ObservableTMs = hit.TMs;
                o.ObservationComplete = true;
                o.IsSettled = true;
                winner.IsSettled = true;
            }
            return rec;
        }

        /// <summary>
        /// Finalize pending ejection requests whose observation window has genuinely completed
        /// (`beltPos &gt;= decision_pos + expected + tol` AND `t_cross &lt;= watermarkTMs`), then prune
        /// ONLY by belt position (`+120.0` cups), NEVER by wall-clock elapsed time.
        /// </summary>
        public List<EjectionOutcomeRecord> FinalizeCompletedUpTo(int runId, long watermarkTMs, MachineStateTracker machine)
        {
            var newlySettled = new List<EjectionOutcomeRecord>();
            double? curPos = machine.EstimateBeltPositionAt(runId, watermarkTMs);

            for (int i = _pendingEjections.Count - 1; i >= 0; i--)
            {
                IndexedDecision d = _pendingEjections[i];
                if (d.RunId != runId) continue;
                EjectionOutcomeRecord o = d.EjectionOutcome!;

                if (o.IsSettled)
                {
                    _pendingEjections.RemoveAt(i);
                    continue;
                }

                if (o.IsAmbiguous)
                {
                    o.EjectionFailureLabel = null;
                    o.OutcomeStatus = "unknown";
                    o.OutcomeReason = "ambiguous_sensor_hit_match";
                    o.ObservableTMs = null;
                    o.ObservationComplete = false;
                    o.IsSettled = true;
                    d.IsSettled = true;
                    _pendingEjections.RemoveAt(i);
                    continue;
                }

                if (!d.BeltPosCups.HasValue)
                {
                    continue; // Remains unresolved until run end
                }

                double targetPos = d.BeltPosCups.Value + _maxDist;
                long? tCross = machine.ComputePositionCrossingTimeMs(runId, targetPos, d.TMs, watermarkTMs);
                if (tCross.HasValue && tCross.Value <= watermarkTMs)
                {
                    o.EjectionFailureLabel = 0;
                    o.OutcomeStatus = "no_observed_miss";
                    o.OutcomeReason = "observation_window_completed_without_hit";
                    o.ObservableTMs = tCross.Value;
                    o.ObservationComplete = true;
                    o.IsSettled = true;
                    d.IsSettled = true;
                    newlySettled.Add(o);
                    _pendingEjections.RemoveAt(i);
                }
            }

            // Belt-position-based pruning ONLY (conveyor stops NEVER trigger pruning!)
            if (curPos.HasValue)
            {
                double cutoffPos = curPos.Value - _pruneDist;
                foreach (var kv in _byCup)
                {
                    if (kv.Key.runId != runId) continue;
                    var list = kv.Value;
                    int removeCount = 0;
                    while (removeCount < list.Count)
                    {
                        IndexedDecision head = list[removeCount];
                        if (head.IsSettled && head.BeltPosCups.HasValue && head.BeltPosCups.Value < cutoffPos)
                        {
                            removeCount++;
                        }
                        else
                        {
                            break;
                        }
                    }
                    if (removeCount > 0)
                    {
                        list.RemoveRange(0, removeCount);
                    }
                }
            }

            return newlySettled;
        }

        /// <summary>
        /// Right-censor all remaining unsettled pending decisions for `runId` as `unknown` on run stop.
        /// </summary>
        public void FlushRunEnd(int runId)
        {
            for (int i = _pendingEjections.Count - 1; i >= 0; i--)
            {
                IndexedDecision d = _pendingEjections[i];
                if (d.RunId != runId) continue;
                EjectionOutcomeRecord o = d.EjectionOutcome!;
                if (!o.IsSettled)
                {
                    o.EjectionFailureLabel = null;
                    o.OutcomeStatus = "unknown";
                    o.OutcomeReason = o.IsAmbiguous
                        ? "ambiguous_sensor_hit_match"
                        : (!d.BeltPosCups.HasValue ? "missing_belt_position" : "right_censored_incomplete_observation_window");
                    o.ObservableTMs = null;
                    o.ObservationComplete = false;
                    o.IsSettled = true;
                    d.IsSettled = true;
                }
                _pendingEjections.RemoveAt(i);
            }

            var toRemove = new List<(int, int, int)>();
            foreach (var kv in _byCup)
            {
                if (kv.Key.runId == runId) toRemove.Add(kv.Key);
            }
            foreach (var k in toRemove)
            {
                _byCup.Remove(k);
            }
        }

        private SensorHitMatchRecord RecordUnmatched(int runId, RawSensorHit hit, string reason)
        {
            var rec = new SensorHitMatchRecord
            {
                SensorHitId = hit.Id,
                DecisionId = null,
                RunId = runId,
                Lane = hit.Lane,
                CupIndex = hit.CupIndex,
                SensorTMs = hit.TMs,
                CandidateCount = 0,
                MatchStatus = "unmatched_sensor_hit",
                MatchReason = reason
            };
            _matches.Add(rec);
            return rec;
        }

        private static void MarkDecisionAmbiguous(IndexedDecision dec)
        {
            if (dec.EjectionOutcome != null)
            {
                dec.EjectionOutcome.IsAmbiguous = true;
                dec.EjectionOutcome.MatchedSensorHitId = null;
                dec.EjectionOutcome.EjectionFailureLabel = null;
                dec.EjectionOutcome.OutcomeStatus = "unknown";
                dec.EjectionOutcome.OutcomeReason = "ambiguous_sensor_hit_match";
                dec.EjectionOutcome.ObservableTMs = null;
                dec.EjectionOutcome.ObservationComplete = false;
                dec.EjectionOutcome.IsSettled = true;
            }
            dec.IsSettled = true;
        }
    }
}
