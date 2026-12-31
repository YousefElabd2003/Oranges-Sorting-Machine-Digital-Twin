using System;
using System.Collections.Generic;
using SolenoidAnomalyCore.Config;
using SolenoidAnomalyCore.Models;

namespace SolenoidAnomalyCore.Detection
{
    /// <summary>
    /// Exact streaming port of Rev. 3 `Anomaly_Detection/detectors.py`:
    /// - Rule-Based baseline (+ 95% Wilson lower bound).
    /// - Non-overlapping dual-baseline CUSUM (`fleet` + `self`) on disjoint 10s incremental bins.
    /// - Isolation Forest thresholds applied to ONNX Runtime anomaly scores.
    /// - Duration + distinct-event persistence (initiating bin included once; immediate reset on clear).
    /// - Duration + distinct-observation recovery (inactivity never advances recovery).
    /// - Deterministic 144-solenoid ranking and evidence-backed `flag_reason`.
    /// </summary>
    public sealed class SolenoidDetectorEngine
    {
        private sealed class PersistenceMachineState
        {
            public SolenoidStatus CurrentStatus = SolenoidStatus.INSUFFICIENT_DATA;
            public SolenoidStatus HistoricalMax = SolenoidStatus.INSUFFICIENT_DATA;
            public int HistoricalEpisodes;
            public long? FirstFlaggedTMs;
            public long? LastFlaggedTMs;

            public bool CandActive;
            public long? CandStartTMs;
            public int CandDistObs;
            public int CandDistMiss;

            public long? RecovStartTMs;
            public int RecovDistObs;
            public int RecovDistMiss;

            public EvidenceState Step(
                SolenoidStatus cand,
                bool isValid,
                int incObs,
                int incMiss,
                long tMs,
                double missRate5m,
                SolenoidStatus ruleRaw,
                bool cusumOn,
                int nDetectorsFlagging,
                bool requireFusionCrit,
                DeploymentConfig cfg)
            {
                if (!isValid)
                {
                    if (HistoricalMax == SolenoidStatus.INSUFFICIENT_DATA)
                    {
                        CurrentStatus = SolenoidStatus.INSUFFICIENT_DATA;
                    }
                    RecovStartTMs = null;
                    RecovDistObs = 0;
                    RecovDistMiss = 0;
                    return EvidenceState.INSUFFICIENT;
                }

                EvidenceState ev = incObs > 0 ? EvidenceState.FRESH : EvidenceState.NO_NEW_OBS;
                double persistMs = cfg.FusionAndPersistence.PersistDurationS * 1000.0;
                int minObs = cfg.FusionAndPersistence.PersistMinDistinctObs;
                int minMissWarn = cfg.FusionAndPersistence.PersistMinDistinctMissesWarn;
                int minMissCrit = Math.Max(minMissWarn, cfg.FusionAndPersistence.PersistMinDistinctMissesCrit);
                double recovMs = cfg.Recovery.DurationS * 1000.0;

                if (cand == SolenoidStatus.WARNING || cand == SolenoidStatus.CRITICAL)
                {
                    RecovStartTMs = null;
                    RecovDistObs = 0;
                    RecovDistMiss = 0;

                    if (!CandActive)
                    {
                        // Initiating disjoint bin IS included once
                        CandActive = true;
                        CandStartTMs = tMs;
                        CandDistObs = incObs;
                        CandDistMiss = incMiss;
                    }
                    else
                    {
                        CandDistObs += incObs;
                        CandDistMiss += incMiss;
                    }

                    double elapsedCand = tMs - (CandStartTMs ?? tMs);
                    bool warnConfirmed = elapsedCand >= persistMs && CandDistObs >= minObs && CandDistMiss >= minMissWarn;
                    bool critConsensus = (!requireFusionCrit) || ruleRaw == SolenoidStatus.CRITICAL || nDetectorsFlagging >= 2;
                    bool critConfirmed = warnConfirmed
                        && CandDistMiss >= minMissCrit
                        && !double.IsNaN(missRate5m)
                        && missRate5m >= cfg.FusionAndPersistence.FusionCritMinRate5m
                        && critConsensus;

                    if (critConfirmed && cand == SolenoidStatus.CRITICAL)
                    {
                        if (CurrentStatus == SolenoidStatus.NORMAL || CurrentStatus == SolenoidStatus.INSUFFICIENT_DATA)
                            HistoricalEpisodes++;
                        CurrentStatus = SolenoidStatus.CRITICAL;
                        if (SolenoidStatus.CRITICAL > HistoricalMax) HistoricalMax = SolenoidStatus.CRITICAL;
                        if (!FirstFlaggedTMs.HasValue) FirstFlaggedTMs = tMs;
                        LastFlaggedTMs = tMs;
                    }
                    else if (warnConfirmed)
                    {
                        if (CurrentStatus == SolenoidStatus.NORMAL || CurrentStatus == SolenoidStatus.INSUFFICIENT_DATA)
                            HistoricalEpisodes++;
                        if (CurrentStatus != SolenoidStatus.CRITICAL)
                            CurrentStatus = SolenoidStatus.WARNING;
                        if (SolenoidStatus.WARNING > HistoricalMax) HistoricalMax = SolenoidStatus.WARNING;
                        if (!FirstFlaggedTMs.HasValue) FirstFlaggedTMs = tMs;
                        LastFlaggedTMs = tMs;
                    }
                    else if (CurrentStatus == SolenoidStatus.INSUFFICIENT_DATA)
                    {
                        CurrentStatus = SolenoidStatus.NORMAL;
                        if (SolenoidStatus.NORMAL > HistoricalMax) HistoricalMax = SolenoidStatus.NORMAL;
                    }
                }
                else
                {
                    // Candidate cleared: IMMEDIATELY reset pending timer & distinct-event counters!
                    CandActive = false;
                    CandStartTMs = null;
                    CandDistObs = 0;
                    CandDistMiss = 0;

                    if (CurrentStatus == SolenoidStatus.WARNING || CurrentStatus == SolenoidStatus.CRITICAL)
                    {
                        // Recovery advances ONLY on NEW non-overlapping completed observations
                        if (incObs > 0 && !cusumOn && ruleRaw != SolenoidStatus.CRITICAL)
                        {
                            if (!RecovStartTMs.HasValue)
                            {
                                RecovStartTMs = tMs;
                                RecovDistObs = incObs;
                                RecovDistMiss = incMiss;
                            }
                            else
                            {
                                RecovDistObs += incObs;
                                RecovDistMiss += incMiss;
                            }

                            double recovRate = RecovDistObs > 0 ? (double)RecovDistMiss / RecovDistObs : 1.0;
                            double elapsedRecov = tMs - RecovStartTMs.Value;
                            if (elapsedRecov >= recovMs
                                && RecovDistObs >= cfg.Recovery.MinDistinctObs
                                && recovRate < cfg.Recovery.RateThresh)
                            {
                                CurrentStatus = SolenoidStatus.NORMAL;
                                RecovStartTMs = null;
                                RecovDistObs = 0;
                                RecovDistMiss = 0;
                            }
                            else if (recovRate >= cfg.Recovery.RateThresh)
                            {
                                RecovStartTMs = null;
                                RecovDistObs = 0;
                                RecovDistMiss = 0;
                            }
                        }
                        else if (cusumOn || ruleRaw == SolenoidStatus.CRITICAL)
                        {
                            RecovStartTMs = null;
                            RecovDistObs = 0;
                            RecovDistMiss = 0;
                        }
                    }
                    else
                    {
                        CurrentStatus = SolenoidStatus.NORMAL;
                        if (SolenoidStatus.NORMAL > HistoricalMax) HistoricalMax = SolenoidStatus.NORMAL;
                    }
                }

                return ev;
            }
        }

        private sealed class SolenoidDetectorState
        {
            public int CurrentRunId;
            // Non-overlapping CUSUM state (resets on new run_id)
            public double Sf;
            public bool SeenFleet;
            public double HistN;
            public double HistM;
            public int HistBins;
            public double Ss;

            // Persisted state machines (standalone + fused)
            public PersistenceMachineState RuleMachine = new PersistenceMachineState();
            public PersistenceMachineState CusumFleetMachine = new PersistenceMachineState();
            public PersistenceMachineState CusumSelfMachine = new PersistenceMachineState();
            public PersistenceMachineState IfMachine = new PersistenceMachineState();
            public PersistenceMachineState FusedMachine = new PersistenceMachineState();

            // Summary trackers across valid updates
            public readonly List<double> ValidCombinedScores = new List<double>();
            public int ValidFlaggedUpdates;
            public int OperationalAnomalyUpdates;
            public bool LastOperationalFlag;
            public double? LastIfScore;
            public double? MaxCusumFleet;
            public double? MaxCusumSelf;
            public EvidenceState LastEvidenceState = EvidenceState.INSUFFICIENT;

            public void ResetForNewRun(int newRunId)
            {
                CurrentRunId = newRunId;
                Sf = 0.0;
                SeenFleet = false;
                HistN = 0.0;
                HistM = 0.0;
                HistBins = 0;
                Ss = 0.0;
                RuleMachine = new PersistenceMachineState();
                CusumFleetMachine = new PersistenceMachineState();
                CusumSelfMachine = new PersistenceMachineState();
                IfMachine = new PersistenceMachineState();
                FusedMachine = new PersistenceMachineState();
            }
        }

        private readonly DeploymentConfig _config;
        private readonly SolenoidDetectorState[] _states;

        public SolenoidDetectorEngine(DeploymentConfig config)
        {
            _config = config;
            int total = config.Machine.TotalSolenoids;
            _states = new SolenoidDetectorState[total + 1];
            for (int sid = 1; sid <= total; sid++)
            {
                _states[sid] = new SolenoidDetectorState();
            }
        }

        public void ApplyTick(List<SolenoidUpdateRecord> updates, Dictionary<int, double> ifScoresBySolenoid)
        {
            var cu = _config.Cusum;
            var rb = _config.RuleBased;
            var ift = _config.IsolationForest.Thresholds;
            var fp = _config.FusionAndPersistence;
            double effFleetMu = Math.Max(cu.MuFloor, cu.FleetMuPrior);

            for (int i = 0; i < updates.Count; i++)
            {
                var u = updates[i];
                var st = _states[u.SolenoidId];
                if (st.CurrentRunId != u.RunId)
                {
                    st.ResetForNewRun(u.RunId);
                }

                // 1. Non-overlapping CUSUM update on disjoint 10s incremental bin
                double cfVal = double.NaN;
                double csVal = double.NaN;
                if (u.IncCompletedObs > 0)
                {
                    double nt = u.IncCompletedObs;
                    double mt = u.IncObservedMiss;
                    double rt = mt / nt;

                    double sigF = Math.Sqrt(effFleetMu * (1.0 - effFleetMu) / nt);
                    st.Sf = Math.Min(cu.Cap, Math.Max(0.0, st.Sf + (rt - effFleetMu - cu.SlackK) / Math.Max(sigF, 1e-6)));
                    st.SeenFleet = true;
                    cfVal = st.Sf;

                    if (st.HistBins >= _config.Gating.MinHistoryBins && st.HistN > 0.0)
                    {
                        double muS = Math.Min(cu.SelfBaselineMaxMu, Math.Max(cu.MuFloor, st.HistM / st.HistN));
                        double sigS = Math.Sqrt(muS * (1.0 - muS) / nt);
                        st.Ss = Math.Min(cu.Cap, Math.Max(0.0, st.Ss + (rt - muS - cu.SlackK) / Math.Max(sigS, 1e-6)));
                        csVal = st.Ss;
                    }

                    st.HistN += nt;
                    st.HistM += mt;
                    st.HistBins++;
                }
                else
                {
                    if (st.SeenFleet) cfVal = st.Sf;
                    if (st.HistBins >= _config.Gating.MinHistoryBins) csVal = st.Ss;
                }

                u.CusumFleetS = cfVal;
                u.CusumSelfS = csVal;

                // 2. Rule-Based raw status
                SolenoidStatus ruleRaw;
                double ruleRawVal = double.NaN;
                if (!u.IsValid5m || double.IsNaN(u.MissRate5m))
                {
                    ruleRaw = SolenoidStatus.INSUFFICIENT_DATA;
                }
                else
                {
                    double lb = WilsonLowerBound95(u.ObservedMiss5m, u.CompletedObs5m);
                    ruleRawVal = u.MissRate5m;
                    if (u.MissRate5m >= rb.CritRate && lb >= rb.CritWilsonLb)
                        ruleRaw = SolenoidStatus.CRITICAL;
                    else if (u.MissRate5m >= rb.WarnRate && lb >= rb.WarnWilsonLb)
                        ruleRaw = SolenoidStatus.WARNING;
                    else
                        ruleRaw = SolenoidStatus.NORMAL;
                }
                u.RuleRawStatus = ruleRaw;

                // 3. CUSUM & IF raw statuses
                SolenoidStatus cfRaw = StatusFromThresholds(cfVal, cu.WarnH, cu.CritH, u.IsValid5m);
                SolenoidStatus csRaw = StatusFromThresholds(csVal, cu.WarnH, cu.CritH, u.IsValid5m);
                u.CusumFleetRawStatus = cfRaw;
                u.CusumSelfRawStatus = csRaw;

                double ifScore = ifScoresBySolenoid.TryGetValue(u.SolenoidId, out double sc) ? sc : double.NaN;
                u.IfScore = ifScore;
                SolenoidStatus ifRaw = StatusFromThresholds(ifScore, ift.Warn, ift.Crit, u.IsValid5m);
                u.IfRawStatus = ifRaw;

                // 4. Normalized [0, 100] combined score & fused raw candidate
                double ruleNorm = NormalizeTo100(ruleRawVal, cu.FleetMuPrior, rb.WarnRate, rb.CritRate);
                double cfNorm = NormalizeTo100(cfVal, 0.0, cu.WarnH, cu.CritH);
                double csNorm = NormalizeTo100(csVal, 0.0, cu.WarnH, cu.CritH);
                double ifNorm = NormalizeTo100(ifScore, ift.Base, ift.Warn, ift.Crit);
                double comb = u.IsValid5m
                    ? fp.WeightRule * ruleNorm + fp.WeightCusum * Math.Max(cfNorm, csNorm) + fp.WeightIf * ifNorm
                    : double.NaN;
                u.CombinedScore = comb;

                bool ruleOn = ruleRaw == SolenoidStatus.WARNING || ruleRaw == SolenoidStatus.CRITICAL;
                bool cusumOn = cfRaw == SolenoidStatus.WARNING || cfRaw == SolenoidStatus.CRITICAL
                    || csRaw == SolenoidStatus.WARNING || csRaw == SolenoidStatus.CRITICAL;
                bool ifOn = ifRaw == SolenoidStatus.WARNING || ifRaw == SolenoidStatus.CRITICAL;
                int nDet = (ruleOn ? 1 : 0) + (cusumOn ? 1 : 0) + (ifOn ? 1 : 0);

                SolenoidStatus rawFused;
                if (!u.IsValid5m)
                    rawFused = SolenoidStatus.INSUFFICIENT_DATA;
                else if (ruleRaw == SolenoidStatus.CRITICAL || (nDet >= 2 && !double.IsNaN(u.MissRate5m) && u.MissRate5m >= fp.FusionCritMinRate5m))
                    rawFused = SolenoidStatus.CRITICAL;
                else if (nDet >= 1)
                    rawFused = SolenoidStatus.WARNING;
                else
                    rawFused = SolenoidStatus.NORMAL;

                // 5. Advance standalone + fused duration/distinct-event state machines
                st.RuleMachine.Step(ruleRaw, u.IsValid5m, u.IncCompletedObs, u.IncObservedMiss, u.UpdateTMs, u.MissRate5m, ruleRaw, false, 1, false, _config);
                st.CusumFleetMachine.Step(cfRaw, u.IsValid5m, u.IncCompletedObs, u.IncObservedMiss, u.UpdateTMs, u.MissRate5m, SolenoidStatus.NORMAL, cfRaw != SolenoidStatus.NORMAL, 1, false, _config);
                st.CusumSelfMachine.Step(csRaw, u.IsValid5m, u.IncCompletedObs, u.IncObservedMiss, u.UpdateTMs, u.MissRate5m, SolenoidStatus.NORMAL, csRaw != SolenoidStatus.NORMAL, 1, false, _config);
                st.IfMachine.Step(ifRaw, u.IsValid5m, u.IncCompletedObs, u.IncObservedMiss, u.UpdateTMs, u.MissRate5m, SolenoidStatus.NORMAL, false, 1, false, _config);
                EvidenceState ev = st.FusedMachine.Step(rawFused, u.IsValid5m, u.IncCompletedObs, u.IncObservedMiss, u.UpdateTMs, u.MissRate5m, ruleRaw, cusumOn, nDet, true, _config);

                u.CurrentAnomalyStatus = st.FusedMachine.CurrentStatus;
                u.EvidenceState = ev;

                if (u.IsValid5m)
                {
                    st.ValidCombinedScores.Add(comb);
                    if (u.CurrentAnomalyStatus == SolenoidStatus.WARNING || u.CurrentAnomalyStatus == SolenoidStatus.CRITICAL)
                    {
                        st.ValidFlaggedUpdates++;
                    }
                    if (u.OperationalAnomalyFlag)
                    {
                        st.OperationalAnomalyUpdates++;
                    }
                    st.LastOperationalFlag = u.OperationalAnomalyFlag;
                    if (!double.IsNaN(ifScore)) st.LastIfScore = ifScore;
                    if (!double.IsNaN(cfVal) && (!st.MaxCusumFleet.HasValue || cfVal > st.MaxCusumFleet.Value)) st.MaxCusumFleet = cfVal;
                    if (!double.IsNaN(csVal) && (!st.MaxCusumSelf.HasValue || csVal > st.MaxCusumSelf.Value)) st.MaxCusumSelf = csVal;
                    st.LastEvidenceState = ev;
                }
            }
        }

        public List<SolenoidRankingRecord> BuildRankings(
            Func<int, (int req, int comp, int pend, int unk, int miss, int maxStreak, long? firstValidTMs, long? lastObsTMs, int incComp, int incMiss)> getTotals,
            long currentClockTMs)
        {
            int total = _config.Machine.TotalSolenoids;
            int opl = _config.Machine.OutletsPerLane;

            var activeRates = new List<double>(total);
            var totalsCache = new (int req, int comp, int pend, int unk, int miss, int maxStreak, long? firstValidTMs, long? lastObsTMs, int incComp, int incMiss)[total + 1];
            for (int sid = 1; sid <= total; sid++)
            {
                totalsCache[sid] = getTotals(sid);
                if (totalsCache[sid].comp >= _config.Gating.MinTotalObs)
                {
                    activeRates.Add((double)totalsCache[sid].miss / totalsCache[sid].comp);
                }
            }
            double fleetMedianPct = activeRates.Count > 0 ? 100.0 * Features.SolenoidFeatureEngine.Median(activeRates) : 0.0;

            var records = new List<SolenoidRankingRecord>(total);
            for (int sid = 1; sid <= total; sid++)
            {
                var t = totalsCache[sid];
                var st = _states[sid];
                int lane = (sid - 1) / opl + 1;
                int outlet = (sid - 1) % opl + 1;

                if (t.comp < _config.Gating.MinTotalObs || st.ValidCombinedScores.Count == 0)
                {
                    records.Add(new SolenoidRankingRecord
                    {
                        SolenoidId = sid,
                        Lane = lane,
                        Outlet = outlet,
                        RequestCount = t.req,
                        CompletedObsCount = t.comp,
                        PendingObsCount = t.pend,
                        UnknownObsCount = t.unk,
                        ObservedMissCount = t.miss,
                        MissedEjectionRate = null,
                        AnomalyScore = null,
                        CurrentAnomalyStatus = SolenoidStatus.INSUFFICIENT_DATA,
                        HistoricalMaxSeverity = SolenoidStatus.INSUFFICIENT_DATA,
                        HistoricalAlarmEpisodes = 0,
                        RecoveredToNormal = false,
                        CurrentEvidenceState = EvidenceState.INSUFFICIENT,
                        MaxConsecMisses = t.maxStreak,
                        RulePersistedStatus = SolenoidStatus.INSUFFICIENT_DATA,
                        CusumFleetPersistedStatus = SolenoidStatus.INSUFFICIENT_DATA,
                        CusumSelfPersistedStatus = SolenoidStatus.INSUFFICIENT_DATA,
                        IfPersistedStatus = SolenoidStatus.INSUFFICIENT_DATA,
                        FlagReason = t.req == 0
                            ? "No ejection requests observed in recording (unobserved solenoid)."
                            : $"Insufficient completed observations ({t.comp} completed)."
                    });
                    continue;
                }

                double rate = (double)t.miss / t.comp;
                double pctFlagged = 100.0 * st.ValidFlaggedUpdates / st.ValidCombinedScores.Count;
                double lastSc = st.ValidCombinedScores[st.ValidCombinedScores.Count - 1];
                double q90 = QuantileLinear(st.ValidCombinedScores, 0.90);
                double solScore = Math.Round(0.50 * lastSc + 0.35 * q90 + 0.15 * pctFlagged, 4);

                bool isStale = !t.lastObsTMs.HasValue || ((currentClockTMs - t.lastObsTMs.Value) / 1000.0) >= _config.Recovery.StaleEvidenceS;
                EvidenceState curEv = isStale ? EvidenceState.STALE : st.LastEvidenceState;

                var fm = st.FusedMachine;
                bool recovered = (fm.HistoricalMax == SolenoidStatus.WARNING || fm.HistoricalMax == SolenoidStatus.CRITICAL)
                    && fm.CurrentStatus == SolenoidStatus.NORMAL;

                var rec = new SolenoidRankingRecord
                {
                    SolenoidId = sid,
                    Lane = lane,
                    Outlet = outlet,
                    RequestCount = t.req,
                    CompletedObsCount = t.comp,
                    PendingObsCount = t.pend,
                    UnknownObsCount = t.unk,
                    ObservedMissCount = t.miss,
                    MissedEjectionRate = rate,
                    AnomalyScore = solScore,
                    CurrentAnomalyStatus = fm.CurrentStatus,
                    HistoricalMaxSeverity = fm.HistoricalMax,
                    HistoricalAlarmEpisodes = fm.HistoricalEpisodes,
                    RecoveredToNormal = recovered,
                    CurrentEvidenceState = curEv,
                    MaxConsecMisses = t.maxStreak,
                    PctValidUpdatesFlagged = Math.Round(pctFlagged, 2),
                    OperationalAnomalyUpdates = st.OperationalAnomalyUpdates,
                    OperationalAnomalyFlag = st.LastOperationalFlag,
                    RulePersistedStatus = st.RuleMachine.HistoricalMax,
                    CusumFleetPersistedStatus = st.CusumFleetMachine.HistoricalMax,
                    CusumSelfPersistedStatus = st.CusumSelfMachine.HistoricalMax,
                    IfPersistedStatus = st.IfMachine.HistoricalMax,
                    IfScore = st.LastIfScore.HasValue ? Math.Round(st.LastIfScore.Value, 6) : (double?)null,
                    CusumFleetMax = st.MaxCusumFleet.HasValue ? Math.Round(st.MaxCusumFleet.Value, 3) : (double?)null,
                    CusumSelfMax = st.MaxCusumSelf.HasValue ? Math.Round(st.MaxCusumSelf.Value, 3) : (double?)null,
                    FirstValid5mTMs = t.firstValidTMs,
                    FirstFlaggedTMs = fm.FirstFlaggedTMs,
                    LastFlaggedTMs = fm.LastFlaggedTMs
                };
                rec.FlagReason = BuildFlagReason(rec, fleetMedianPct);
                records.Add(rec);
            }

            records.Sort((a, b) =>
            {
                int c = ((int)b.CurrentAnomalyStatus).CompareTo((int)a.CurrentAnomalyStatus);
                if (c != 0) return c;
                c = ((int)b.HistoricalMaxSeverity).CompareTo((int)a.HistoricalMaxSeverity);
                if (c != 0) return c;
                c = (b.AnomalyScore ?? -1.0).CompareTo(a.AnomalyScore ?? -1.0);
                if (c != 0) return c;
                c = (b.MissedEjectionRate ?? -1.0).CompareTo(a.MissedEjectionRate ?? -1.0);
                if (c != 0) return c;
                return a.SolenoidId.CompareTo(b.SolenoidId);
            });

            for (int i = 0; i < records.Count; i++)
            {
                records[i].Rank = i + 1;
            }
            return records;
        }

        private static string BuildFlagReason(SolenoidRankingRecord r, double fleetMedianPct)
        {
            double ratePct = 100.0 * (r.MissedEjectionRate ?? 0.0);
            if (r.CurrentAnomalyStatus == SolenoidStatus.NORMAL)
            {
                if ((r.HistoricalMaxSeverity == SolenoidStatus.WARNING || r.HistoricalMaxSeverity == SolenoidStatus.CRITICAL) && r.ObservedMissCount > 0)
                {
                    return $"Recovered to NORMAL (run rate {ratePct:F2}% vs. fleet median {fleetMedianPct:F2}%); prior max severity {r.HistoricalMaxSeverity} ({r.HistoricalAlarmEpisodes} episode(s)).";
                }
                return $"Within expected ejection envelope ({ratePct:F2}% miss rate vs. fleet median {fleetMedianPct:F2}%).";
            }
            if (r.ObservedMissCount == 0)
            {
                return "No observed missed ejections; review operational_anomaly_flag separately.";
            }

            var triggers = new List<string>(3);
            if (r.RulePersistedStatus == SolenoidStatus.WARNING || r.RulePersistedStatus == SolenoidStatus.CRITICAL)
                triggers.Add($"Rule({r.RulePersistedStatus})");
            if (r.CusumFleetPersistedStatus == SolenoidStatus.WARNING || r.CusumFleetPersistedStatus == SolenoidStatus.CRITICAL
                || r.CusumSelfPersistedStatus == SolenoidStatus.WARNING || r.CusumSelfPersistedStatus == SolenoidStatus.CRITICAL)
                triggers.Add("CUSUM");
            if (r.IfPersistedStatus == SolenoidStatus.WARNING || r.IfPersistedStatus == SolenoidStatus.CRITICAL)
                triggers.Add("IF");

            string trigText = triggers.Count > 0 ? string.Join(", ", triggers) : "persisted fusion";
            return $"Sustained elevated miss rate ({ratePct:F2}% vs. fleet median {fleetMedianPct:F2}%); max streak {r.MaxConsecMisses}; confirmed by {trigText}.";
        }

        public static double WilsonLowerBound95(double k, double n)
        {
            if (n <= 0.0) return 0.0;
            const double z = 1.959963984540054;
            double p = Math.Max(0.0, Math.Min(1.0, k / n));
            double denom = 1.0 + (z * z) / n;
            double center = p + (z * z) / (2.0 * n);
            double margin = z * Math.Sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n);
            return Math.Max(0.0, (center - margin) / denom);
        }

        private static double NormalizeTo100(double val, double baseVal, double warn, double crit)
        {
            if (double.IsNaN(val) || double.IsInfinity(val)) return 0.0;
            double warnSafe = Math.Max(warn, baseVal + 1e-9);
            double critSafe = Math.Max(crit, warnSafe + 1e-9);
            if (val <= baseVal) return 0.0;
            if (val <= warnSafe) return 50.0 * (val - baseVal) / (warnSafe - baseVal);
            if (val <= critSafe) return 50.0 + 30.0 * (val - warnSafe) / (critSafe - warnSafe);
            double slopeHi = 20.0 / Math.Max(critSafe - warnSafe, 1e-9);
            return Math.Min(100.0, 80.0 + slopeHi * (val - critSafe));
        }

        private static SolenoidStatus StatusFromThresholds(double val, double warn, double crit, bool valid)
        {
            if (!valid || double.IsNaN(val) || double.IsInfinity(val)) return SolenoidStatus.INSUFFICIENT_DATA;
            if (val >= crit) return SolenoidStatus.CRITICAL;
            if (val >= warn) return SolenoidStatus.WARNING;
            return SolenoidStatus.NORMAL;
        }

        private static double QuantileLinear(List<double> values, double q)
        {
            int n = values.Count;
            if (n == 0) return double.NaN;
            if (n == 1) return values[0];
            var arr = values.ToArray();
            Array.Sort(arr);
            double pos = q * (n - 1);
            int lo = (int)Math.Floor(pos);
            int hi = (int)Math.Ceiling(pos);
            if (lo == hi) return arr[lo];
            return arr[lo] + (pos - lo) * (arr[hi] - arr[lo]);
        }
    }
}
