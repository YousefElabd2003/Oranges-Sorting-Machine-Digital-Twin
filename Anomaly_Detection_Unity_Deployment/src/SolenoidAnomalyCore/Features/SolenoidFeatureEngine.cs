using System;
using System.Collections.Generic;
using SolenoidAnomalyCore.Config;
using SolenoidAnomalyCore.Models;

namespace SolenoidAnomalyCore.Features
{
    /// <summary>
    /// Streaming port of Rev. 3 `Anomaly_Detection/features.py`:
    /// - 10s update cadence decoupled from 1m / 5m / 15m rolling cohort lookbacks.
    /// - Exact mutually exclusive `completed + pending + unknown == request_count` per cohort.
    /// - Disjoint 10s incremental completed-outcome bins `(T_prev, T]` strictly by `observable_t_ms`
    ///   (every `decision_id` enters at most once).
    /// - Deterministic causal consecutive-miss order `(observable_t_ms, decision_t_ms, decision_id)`.
    /// - Zero/near-zero MAD floor fallback and separated `operational_anomaly_flag`.
    /// - Single-pass median imputation and RobustScaler transformation right before ONNX inference.
    /// </summary>
    public sealed class SolenoidFeatureEngine
    {
        private readonly struct StreakPoint
        {
            public readonly long ObservableTMs;
            public readonly int Streak;

            public StreakPoint(long observableTMs, int streak)
            {
                ObservableTMs = observableTMs;
                Streak = streak;
            }
        }

        private sealed class SolenoidBuffer
        {
            public int SolenoidId;
            public int Lane;
            public int Outlet;
            public long? FirstRequestTMs;
            public long? FirstValid5mTMs;

            // Rolling request buffer (pruned only for settled entries older than T - 15m)
            public readonly List<EjectionOutcomeRecord> RollingRequests = new List<EjectionOutcomeRecord>();

            // Newly settled outcomes waiting to enter the next disjoint incremental bin (T_prev, T]
            public readonly List<EjectionOutcomeRecord> PendingIncrementalOutcomes = new List<EjectionOutcomeRecord>();

            // Causal streak buffer for 5m max_consec_misses (sorted by observable_t_ms)
            public readonly List<StreakPoint> StreakWindow = new List<StreakPoint>();
            public int CurrentStreak;
            public int MaxConsecMissesRun;
            public long? LastObservableTMs;

            // Exact run-level totals (preserved across pruning)
            public int TotalRequests;
            public int PrunedCompleted;
            public int PrunedUnknown;
            public int PrunedMisses;

            // Accounting check: exact sum of disjoint incremental bins
            public int TotalIncCompleted;
            public int TotalIncMisses;
        }

        private readonly DeploymentConfig _config;
        private readonly Dictionary<int, SolenoidBuffer[]> _byRun = new Dictionary<int, SolenoidBuffer[]>();
        private readonly long _wShortMs;
        private readonly long _wPrimaryMs;
        private readonly long _wLongMs;

        public SolenoidFeatureEngine(DeploymentConfig config)
        {
            _config = config;
            _wShortMs = config.Streaming.WindowShortS * 1000L;
            _wPrimaryMs = config.Streaming.WindowPrimaryS * 1000L;
            _wLongMs = config.Streaming.WindowLongS * 1000L;
        }

        private SolenoidBuffer[] GetOrCreateRun(int runId)
        {
            if (!_byRun.TryGetValue(runId, out var arr))
            {
                int total = _config.Machine.TotalSolenoids;
                int opl = _config.Machine.OutletsPerLane;
                arr = new SolenoidBuffer[total + 1];
                for (int sid = 1; sid <= total; sid++)
                {
                    arr[sid] = new SolenoidBuffer
                    {
                        SolenoidId = sid,
                        Lane = (sid - 1) / opl + 1,
                        Outlet = (sid - 1) % opl + 1
                    };
                }
                _byRun[runId] = arr;
            }
            return arr;
        }

        public void RegisterEjectionRequest(EjectionOutcomeRecord outcome)
        {
            var arr = GetOrCreateRun(outcome.RunId);
            if (outcome.SolenoidId < 1 || outcome.SolenoidId >= arr.Length) return;
            var buf = arr[outcome.SolenoidId];
            if (!buf.FirstRequestTMs.HasValue || outcome.DecisionTMs < buf.FirstRequestTMs.Value)
            {
                buf.FirstRequestTMs = outcome.DecisionTMs;
            }
            buf.RollingRequests.Add(outcome);
            buf.TotalRequests++;
        }

        public void RegisterCompletedOutcome(EjectionOutcomeRecord outcome)
        {
            if (!outcome.ObservationComplete || !outcome.ObservableTMs.HasValue || !outcome.EjectionFailureLabel.HasValue)
            {
                return;
            }
            var arr = GetOrCreateRun(outcome.RunId);
            if (outcome.SolenoidId < 1 || outcome.SolenoidId >= arr.Length) return;
            arr[outcome.SolenoidId].PendingIncrementalOutcomes.Add(outcome);
        }

        public List<SolenoidUpdateRecord> ComputeTickFeatures(int runId, long runStartTMs, long prevTMs, long curTMs)
        {
            var arr = GetOrCreateRun(runId);
            int total = _config.Machine.TotalSolenoids;
            double elapsedS = (curTMs - runStartTMs) / 1000.0;
            string period = elapsedS <= _config.Streaming.ReferencePeriodS ? "reference" : "monitoring";

            long l1 = Math.Max(runStartTMs, curTMs - _wShortMs);
            long l5 = Math.Max(runStartTMs, curTMs - _wPrimaryMs);
            long l15 = Math.Max(runStartTMs, curTMs - _wLongMs);
            double dur5Min = Math.Max(1e-6, (curTMs - l5) / 60000.0);

            var updates = new List<SolenoidUpdateRecord>(total);
            var validRates5m = new List<double>(total);
            var validComp5m = new List<double>(total);
            var validFreq5m = new List<double>(total);

            for (int sid = 1; sid <= total; sid++)
            {
                SolenoidBuffer buf = arr[sid];
                if (!buf.FirstRequestTMs.HasValue || buf.FirstRequestTMs.Value > curTMs)
                {
                    continue;
                }

                // 1. Drain disjoint incremental completed outcomes with observable_t_ms <= curTMs
                //    in deterministic causal order: (observable_t_ms, decision_t_ms, decision_id)
                int incN = 0;
                int incMiss = 0;
                if (buf.PendingIncrementalOutcomes.Count > 0)
                {
                    var ready = new List<EjectionOutcomeRecord>();
                    var keep = new List<EjectionOutcomeRecord>();
                    for (int i = 0; i < buf.PendingIncrementalOutcomes.Count; i++)
                    {
                        var o = buf.PendingIncrementalOutcomes[i];
                        if (o.ObservableTMs!.Value <= curTMs)
                            ready.Add(o);
                        else
                            keep.Add(o);
                    }
                    buf.PendingIncrementalOutcomes.Clear();
                    if (keep.Count > 0) buf.PendingIncrementalOutcomes.AddRange(keep);

                    if (ready.Count > 0)
                    {
                        ready.Sort((a, b) =>
                        {
                            int c = a.ObservableTMs!.Value.CompareTo(b.ObservableTMs!.Value);
                            if (c != 0) return c;
                            c = a.DecisionTMs.CompareTo(b.DecisionTMs);
                            if (c != 0) return c;
                            return a.DecisionId.CompareTo(b.DecisionId);
                        });

                        for (int i = 0; i < ready.Count; i++)
                        {
                            var o = ready[i];
                            int lbl = o.EjectionFailureLabel!.Value;
                            incN++;
                            if (lbl == 1)
                            {
                                incMiss++;
                                buf.CurrentStreak++;
                                if (buf.CurrentStreak > buf.MaxConsecMissesRun)
                                {
                                    buf.MaxConsecMissesRun = buf.CurrentStreak;
                                }
                            }
                            else
                            {
                                buf.CurrentStreak = 0;
                            }
                            long ot = o.ObservableTMs!.Value;
                            buf.LastObservableTMs = ot;
                            buf.StreakWindow.Add(new StreakPoint(ot, buf.CurrentStreak));
                        }
                    }
                }
                buf.TotalIncCompleted += incN;
                buf.TotalIncMisses += incMiss;

                // Prune streak points strictly older than l5 (keep last point if any)
                int rmStreak = 0;
                while (rmStreak < buf.StreakWindow.Count - 1 && buf.StreakWindow[rmStreak].ObservableTMs <= l5)
                {
                    rmStreak++;
                }
                if (rmStreak > 0) buf.StreakWindow.RemoveRange(0, rmStreak);

                int maxConsec5m = 0;
                for (int i = 0; i < buf.StreakWindow.Count; i++)
                {
                    if (buf.StreakWindow[i].ObservableTMs > l5 && buf.StreakWindow[i].ObservableTMs <= curTMs)
                    {
                        if (buf.StreakWindow[i].Streak > maxConsec5m)
                        {
                            maxConsec5m = buf.StreakWindow[i].Streak;
                        }
                    }
                }

                // 2. Cohort-consistent rolling window counts for (L, curTMs] evaluated at curTMs
                int req1 = 0, comp1 = 0, miss1 = 0;
                int req5 = 0, comp5 = 0, pend5 = 0, unk5 = 0, miss5 = 0;
                int req15 = 0, comp15 = 0, miss15 = 0;

                for (int i = 0; i < buf.RollingRequests.Count; i++)
                {
                    var o = buf.RollingRequests[i];
                    long dt = o.DecisionTMs;
                    if (dt > curTMs) break;
                    if (dt <= l15) continue;

                    bool isComp = o.ObservationComplete && o.ObservableTMs.HasValue && o.ObservableTMs.Value <= curTMs && o.EjectionFailureLabel.HasValue;
                    bool isUnk = o.IsSettled && !o.ObservationComplete;
                    bool isMiss = isComp && o.EjectionFailureLabel!.Value == 1;

                    req15++;
                    if (isComp)
                    {
                        comp15++;
                        if (isMiss) miss15++;
                    }

                    if (dt > l5)
                    {
                        req5++;
                        if (isComp)
                        {
                            comp5++;
                            if (isMiss) miss5++;
                        }
                        else if (isUnk)
                        {
                            unk5++;
                        }
                        else
                        {
                            pend5++;
                        }
                    }

                    if (dt > l1)
                    {
                        req1++;
                        if (isComp)
                        {
                            comp1++;
                            if (isMiss) miss1++;
                        }
                    }
                }

                // Prune settled requests older than l15 (recording into cumulative totals first!)
                int rmReq = 0;
                while (rmReq < buf.RollingRequests.Count)
                {
                    var head = buf.RollingRequests[rmReq];
                    if (head.DecisionTMs <= l15 && head.IsSettled)
                    {
                        if (head.ObservationComplete && head.EjectionFailureLabel.HasValue)
                        {
                            buf.PrunedCompleted++;
                            if (head.EjectionFailureLabel.Value == 1) buf.PrunedMisses++;
                        }
                        else
                        {
                            buf.PrunedUnknown++;
                        }
                        rmReq++;
                    }
                    else
                    {
                        break;
                    }
                }
                if (rmReq > 0) buf.RollingRequests.RemoveRange(0, rmReq);

                double r1 = comp1 >= _config.Gating.MinObs1m ? (double)miss1 / comp1 : double.NaN;
                double r5 = comp5 >= _config.Gating.MinObs5m ? (double)miss5 / comp5 : double.NaN;
                double r15 = comp15 >= _config.Gating.MinObs15m ? (double)miss15 / comp15 : double.NaN;
                double trend = (!double.IsNaN(r1) && !double.IsNaN(r15)) ? (r1 - r15) : double.NaN;
                bool isValid5m = comp5 >= _config.Gating.MinObs5m;
                if (isValid5m && !buf.FirstValid5mTMs.HasValue)
                {
                    buf.FirstValid5mTMs = curTMs;
                }

                double freq5 = req5 / dur5Min;
                var rec = new SolenoidUpdateRecord
                {
                    RunId = runId,
                    UpdateTMs = curTMs,
                    ElapsedS = elapsedS,
                    Period = period,
                    SolenoidId = sid,
                    Lane = buf.Lane,
                    Outlet = buf.Outlet,
                    RequestCount5m = req5,
                    CompletedObs5m = comp5,
                    PendingObs5m = pend5,
                    UnknownObs5m = unk5,
                    ObservedMiss5m = miss5,
                    MissRate1m = r1,
                    MissRate5m = r5,
                    MissRate15m = r15,
                    MaxConsecMisses5m = maxConsec5m,
                    Trend1mVs15m = trend,
                    RequestFreqPerMin5m = freq5,
                    IncCompletedObs = incN,
                    IncObservedMiss = incMiss,
                    IsValid5m = isValid5m
                };
                updates.Add(rec);

                if (isValid5m)
                {
                    validRates5m.Add(r5);
                    validComp5m.Add(comp5);
                    validFreq5m.Add(freq5);
                }
            }

            // 3. Peer-deviation MAD fallback & separate operational request-frequency z-score
            if (validRates5m.Count > 0)
            {
                double medRate = Median(validRates5m);
                var absDevR = new List<double>(validRates5m.Count);
                for (int i = 0; i < validRates5m.Count; i++) absDevR.Add(Math.Abs(validRates5m[i] - medRate));
                double scaledMad = 1.4826 * Median(absDevR);
                double medN = Math.Max(1.0, Median(validComp5m));
                double sigmaBinom = Math.Sqrt(_config.Gating.MadPFloor * (1.0 - _config.Gating.MadPFloor) / medN);
                double sigmaFloor = Math.Max(_config.Gating.MinMadFloor, sigmaBinom);
                double scaleR = Math.Max(scaledMad, sigmaFloor);

                double medFreq = Median(validFreq5m);
                var absDevF = new List<double>(validFreq5m.Count);
                for (int i = 0; i < validFreq5m.Count; i++) absDevF.Add(Math.Abs(validFreq5m[i] - medFreq));
                double scaleF = Math.Max(1.4826 * Median(absDevF), 1.0);

                for (int i = 0; i < updates.Count; i++)
                {
                    var u = updates[i];
                    if (!u.IsValid5m) continue;
                    u.PeerMadZscore5m = (u.MissRate5m - medRate) / scaleR;
                    double fz = (u.RequestFreqPerMin5m - medFreq) / scaleF;
                    u.OperationalAnomalyFlag = Math.Abs(fz) >= _config.Gating.OperationalFreqZThresh;
                }
            }

            return updates;
        }

        /// <summary>
        /// Single-pass median imputation and RobustScaler transformation in C# (never duplicated in ONNX).
        /// </summary>
        public float[] BuildScaledBatchForOnnx(IReadOnlyList<SolenoidUpdateRecord> validUpdates)
        {
            var pre = _config.Preprocessing;
            int nFeat = pre.PeerFeatures.Count;
            var batch = new float[validUpdates.Count * nFeat];
            var raw = new double[nFeat];

            for (int i = 0; i < validUpdates.Count; i++)
            {
                var u = validUpdates[i];
                for (int j = 0; j < nFeat; j++)
                {
                    raw[j] = GetFeatureValue(u, pre.PeerFeatures[j]);
                    double v = double.IsNaN(raw[j]) || double.IsInfinity(raw[j]) ? pre.Medians[j] : raw[j];
                    double sc = (v - pre.ScalerCenter[j]) / pre.ScalerScale[j];
                    batch[i * nFeat + j] = (float)sc;
                }
            }
            return batch;
        }

        public (int req, int comp, int pend, int unk, int miss, int maxStreak, long? firstValidTMs, long? lastObsTMs, int incComp, int incMiss) GetRunTotals(int solenoidId)
        {
            int totReq = 0, totComp = 0, totPend = 0, totUnk = 0, totMiss = 0, maxStreak = 0, incComp = 0, incMiss = 0;
            long? firstValid = null;
            long? lastObs = null;

            foreach (var arr in _byRun.Values)
            {
                var b = arr[solenoidId];
                totReq += b.TotalRequests;
                totComp += b.PrunedCompleted;
                totUnk += b.PrunedUnknown;
                totMiss += b.PrunedMisses;
                incComp += b.TotalIncCompleted;
                incMiss += b.TotalIncMisses;
                if (b.MaxConsecMissesRun > maxStreak) maxStreak = b.MaxConsecMissesRun;
                if (!firstValid.HasValue && b.FirstValid5mTMs.HasValue) firstValid = b.FirstValid5mTMs;
                if (b.LastObservableTMs.HasValue && (!lastObs.HasValue || b.LastObservableTMs.Value > lastObs.Value))
                {
                    lastObs = b.LastObservableTMs;
                }

                for (int i = 0; i < b.RollingRequests.Count; i++)
                {
                    var o = b.RollingRequests[i];
                    if (o.ObservationComplete && o.EjectionFailureLabel.HasValue)
                    {
                        totComp++;
                        if (o.EjectionFailureLabel.Value == 1) totMiss++;
                    }
                    else if (o.IsSettled)
                    {
                        totUnk++;
                    }
                    else
                    {
                        totPend++;
                    }
                }
            }
            return (totReq, totComp, totPend, totUnk, totMiss, maxStreak, firstValid, lastObs, incComp, incMiss);
        }

        private static double GetFeatureValue(SolenoidUpdateRecord u, string name)
        {
            switch (name)
            {
                case "miss_rate_1m": return u.MissRate1m;
                case "miss_rate_5m": return u.MissRate5m;
                case "miss_rate_15m": return u.MissRate15m;
                case "max_consec_misses_5m": return u.MaxConsecMisses5m;
                case "trend_1m_vs_15m": return u.Trend1mVs15m;
                case "peer_mad_zscore_5m": return u.PeerMadZscore5m;
                default:
                    throw new ArgumentException($"Unknown peer feature: {name}");
            }
        }

        internal static double Median(List<double> values)
        {
            int n = values.Count;
            if (n == 0) return double.NaN;
            var arr = values.ToArray();
            Array.Sort(arr);
            int mid = n / 2;
            return (n % 2 == 1) ? arr[mid] : 0.5 * (arr[mid - 1] + arr[mid]);
        }
    }
}
