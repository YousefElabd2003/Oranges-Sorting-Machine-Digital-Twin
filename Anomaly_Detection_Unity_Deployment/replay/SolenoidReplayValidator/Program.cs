using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using SolenoidAnomalyCore;
using SolenoidAnomalyCore.Config;
using SolenoidAnomalyCore.Inference;
using SolenoidAnomalyCore.Models;
using SolenoidAnomalyCore.Preprocessing;

namespace SolenoidReplayValidator
{
    internal sealed class ZeroModelRunner : IAnomalyModelRunner
    {
        private readonly double _fixedScore;
        public ZeroModelRunner(double fixedScore = -0.1) => _fixedScore = fixedScore;
        public int FeatureCount => 6;
        public double[] ScoreBatch(float[] scaledFeaturesFlat, int rowCount)
        {
            var res = new double[rowCount];
            for (int i = 0; i < rowCount; i++) res[i] = _fixedScore;
            return res;
        }
        public void Dispose() { }
    }

    internal static class Program
    {
        private static int Main(string[] args)
        {
            try
            {
                string deployRoot = ResolveDeployRoot();
                string projectRoot = Directory.GetParent(deployRoot)!.FullName;
                string feedDbPath = Path.Combine(projectRoot, "feed2.db");
                string configPath = Path.Combine(deployRoot, "config", "deployment_config.json");
                string onnxPath = Path.Combine(deployRoot, "models", "if_solenoid.onnx");
                string outDir = Path.Combine(deployRoot, "validation", "replay_out");
                Directory.CreateDirectory(outDir);

                Console.WriteLine("======================================================================");
                Console.WriteLine("  Solenoid Anomaly Detection — C# Replay & Edge-Case Validator");
                Console.WriteLine("======================================================================");
                Console.WriteLine($"Deploy root : {deployRoot}");
                Console.WriteLine($"feed2.db    : {feedDbPath}");
                Console.WriteLine($"ONNX model  : {onnxPath}");
                Console.WriteLine($"Config      : {configPath}");

                var cfg = DeploymentConfig.LoadFromFile(configPath);

                // 1. Streaming edge-case unit tests
                Console.WriteLine("\n[1/4] Running streaming edge-case unit tests...");
                RunAllEdgeCaseTests(cfg);
                Console.WriteLine("  ALL 8 EDGE-CASE UNIT TESTS PASSED.");

                // 2. Load raw records from feed2.db in read-only mode
                Console.WriteLine("\n[2/4] Loading raw records from feed2.db (SQLite read-only)...");
                var swLoad = Stopwatch.StartNew();
                var (events, decisions, hits, maxDecisionTMs) = LoadFeedDbReadOnly(feedDbPath);
                swLoad.Stop();
                Console.WriteLine(
                    $"  Loaded {events.Count:N0} events, {decisions.Count:N0} decisions, {hits.Count:N0} sensor_hits in {swLoad.Elapsed.TotalSeconds:F2}s");

                // Merge into a single chronologically ordered feed stream
                var merged = MergeChronological(events, decisions, hits);
                Console.WriteLine($"  Total merged records: {merged.Count:N0} (maxDecisionTMs={maxDecisionTMs})");

                // 3. Full 4-hour replay — Mode A (max_lateness_ms=0, exact parity) + determinism check
                Console.WriteLine("\n[3/4] Running full 4-hour replay (Mode A: max_lateness_ms=0, Pass 1 & Pass 2)...");
                var pass1 = ExecuteReplay(configPath, onnxPath, merged, maxDecisionTMs, maxLatenessMs: 0, recordUpdateHistory: true);
                var pass2 = ExecuteReplay(configPath, onnxPath, merged, maxDecisionTMs, maxLatenessMs: 0, recordUpdateHistory: false);

                bool deterministic = CompareRankingsExact(pass1.Rankings, pass2.Rankings);
                Console.WriteLine($"  Mode A Pass 1: {pass1.WallSeconds:F2}s ({merged.Count / pass1.WallSeconds:N0} rec/s) | PeakWS={pass1.PeakWorkingSetMb:F1} MB");
                Console.WriteLine($"  Mode A Pass 2: {pass2.WallSeconds:F2}s | Bit-for-bit deterministic: {deterministic}");
                if (!deterministic)
                {
                    throw new InvalidOperationException("Determinism check FAILED between Pass 1 and Pass 2!");
                }

                // 4. Full 4-hour replay — Mode B (max_lateness_ms=2000, live streaming buffer)
                Console.WriteLine("\n[4/4] Running full 4-hour replay (Mode B: max_lateness_ms=2000, live buffering)...");
                var modeB = ExecuteReplay(configPath, onnxPath, merged, maxDecisionTMs, maxLatenessMs: 2000, recordUpdateHistory: false);
                bool modeBExactStatus = CompareRankingStatusesExact(pass1.Rankings, modeB.Rankings);
                Console.WriteLine($"  Mode B: {modeB.WallSeconds:F2}s | Exact 144-solenoid status agreement with Mode A: {modeBExactStatus}");
                if (!modeBExactStatus)
                {
                    throw new InvalidOperationException("Mode B (max_lateness_ms=2000) status agreement FAILED!");
                }

                // Export artifacts for Python parity comparison
                ExportReplayOutputs(outDir, pass1, modeB, deterministic, modeBExactStatus, merged.Count);
                Console.WriteLine($"\nExported replay outputs to: {outDir}");
                PrintLatencySummary(pass1, merged.Count);
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"FATAL: {ex}");
                return 1;
            }
        }

        private sealed class ReplayResult
        {
            public List<MachineStatePoint> MachineState = new();
            public List<SensorHitMatchRecord> Matches = new();
            public List<EjectionOutcomeRecord> Outcomes = new();
            public List<SolenoidUpdateRecord> Updates = new();
            public List<SolenoidRankingRecord> Rankings = new();
            public List<TickLatencySample> Latencies = new();
            public double WallSeconds;
            public double PeakWorkingSetMb;
            public long ManagedMemoryMb;
        }

        private static ReplayResult ExecuteReplay(
            string configPath,
            string onnxPath,
            List<StreamEnvelope> merged,
            long runEndDecisionTMs,
            long maxLatenessMs,
            bool recordUpdateHistory)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();

            var sw = Stopwatch.StartNew();
            using var pipeline = SolenoidAnomalyPipeline.CreateDefault(
                configPath,
                onnxPath,
                maxLatenessMsOverride: maxLatenessMs,
                recordUpdateHistory: recordUpdateHistory);

            for (int i = 0; i < merged.Count; i++)
            {
                StreamEnvelope env = merged[i];
                switch (env.Kind)
                {
                    case StreamRecordKind.Event:
                        pipeline.SubmitEvent(env.Event);
                        break;
                    case StreamRecordKind.Decision:
                        pipeline.SubmitDecision(env.Decision);
                        break;
                    case StreamRecordKind.SensorHit:
                        pipeline.SubmitSensorHit(env.SensorHit);
                        break;
                }

                // Batch advance at timestamp boundaries to reflect realistic event-time progression
                bool isLast = (i + 1 == merged.Count) || (merged[i + 1].TMs != env.TMs);
                if (isLast)
                {
                    pipeline.AdvanceTo(env.TMs);
                }
            }

            // Use runEndDecisionTMs (matching Python run_bounds MAX(decision.t_ms)) so final tick matches exactly
            pipeline.FlushRunEnd(runEndDecisionTMs);
            sw.Stop();

            using var proc = Process.GetCurrentProcess();
            return new ReplayResult
            {
                MachineState = pipeline.MachineState.GetTimeline(pipeline.MachineState.CurrentRunId).ToList(),
                Matches = pipeline.FaultLabeler.Matches.ToList(),
                Outcomes = pipeline.FaultLabeler.EjectionOutcomes.ToList(),
                Updates = pipeline.UpdateHistory.ToList(),
                Rankings = pipeline.GetRankings().ToList(),
                Latencies = pipeline.LatencySamples.ToList(),
                WallSeconds = sw.Elapsed.TotalSeconds,
                PeakWorkingSetMb = proc.PeakWorkingSet64 / (1024.0 * 1024.0),
                ManagedMemoryMb = GC.GetTotalMemory(false) / (1024L * 1024L)
            };
        }

        private static (List<RawEvent>, List<RawDecision>, List<RawSensorHit>, long) LoadFeedDbReadOnly(string dbPath)
        {
            var events = new List<RawEvent>(1024);
            var decisions = new List<RawDecision>(520000);
            var hits = new List<RawSensorHit>(120000);
            long maxDecisionTMs = 0;

            string connStr = new SqliteConnectionStringBuilder
            {
                DataSource = dbPath,
                Mode = SqliteOpenMode.ReadOnly
            }.ToString();

            using var conn = new SqliteConnection(connStr);
            conn.Open();

            using (var cmd = conn.CreateCommand())
            {
                cmd.CommandText = "SELECT id, t_ms, kind, lane, value, text FROM event ORDER BY t_ms, id";
                using var rdr = cmd.ExecuteReader();
                while (rdr.Read())
                {
                    events.Add(new RawEvent(
                        id: rdr.GetInt64(0),
                        tMs: rdr.GetInt64(1),
                        kind: rdr.IsDBNull(2) ? "" : rdr.GetString(2),
                        lane: rdr.IsDBNull(3) ? null : rdr.GetInt32(3),
                        value: rdr.IsDBNull(4) ? null : rdr.GetDouble(4),
                        text: rdr.IsDBNull(5) ? null : rdr.GetString(5)));
                }
            }

            using (var cmd = conn.CreateCommand())
            {
                cmd.CommandText = "SELECT id, t_ms, run_start, lane, cup_index, status, outlet, solenoid FROM decision ORDER BY t_ms, id";
                using var rdr = cmd.ExecuteReader();
                while (rdr.Read())
                {
                    long tMs = rdr.GetInt64(1);
                    if (tMs > maxDecisionTMs) maxDecisionTMs = tMs;
                    decisions.Add(new RawDecision(
                        id: rdr.GetInt64(0),
                        tMs: tMs,
                        runStart: rdr.IsDBNull(2) ? "" : rdr.GetString(2),
                        lane: rdr.GetInt32(3),
                        cupIndex: rdr.GetInt32(4),
                        status: rdr.GetInt32(5),
                        outlet: rdr.GetInt32(6),
                        solenoid: rdr.IsDBNull(7) ? null : rdr.GetInt32(7)));
                }
            }

            using (var cmd = conn.CreateCommand())
            {
                cmd.CommandText = "SELECT id, t_ms, lane, cup_index FROM sensor_hit ORDER BY t_ms, id";
                using var rdr = cmd.ExecuteReader();
                while (rdr.Read())
                {
                    hits.Add(new RawSensorHit(
                        id: rdr.GetInt64(0),
                        tMs: rdr.GetInt64(1),
                        lane: rdr.GetInt32(2),
                        cupIndex: rdr.GetInt32(3)));
                }
            }

            return (events, decisions, hits, maxDecisionTMs);
        }

        private static List<StreamEnvelope> MergeChronological(
            List<RawEvent> events,
            List<RawDecision> decisions,
            List<RawSensorHit> hits)
        {
            var all = new List<StreamEnvelope>(events.Count + decisions.Count + hits.Count);
            foreach (var e in events) all.Add(new StreamEnvelope(e));
            foreach (var d in decisions) all.Add(new StreamEnvelope(d));
            foreach (var h in hits) all.Add(new StreamEnvelope(h));
            all.Sort((a, b) => a.CompareTo(b));
            return all;
        }

        private static bool CompareRankingsExact(List<SolenoidRankingRecord> a, List<SolenoidRankingRecord> b)
        {
            if (a.Count != b.Count) return false;
            for (int i = 0; i < a.Count; i++)
            {
                if (a[i].SolenoidId != b[i].SolenoidId
                    || a[i].Rank != b[i].Rank
                    || a[i].CurrentAnomalyStatus != b[i].CurrentAnomalyStatus
                    || a[i].HistoricalMaxSeverity != b[i].HistoricalMaxSeverity
                    || a[i].CompletedObsCount != b[i].CompletedObsCount
                    || a[i].ObservedMissCount != b[i].ObservedMissCount
                    || a[i].FirstFlaggedTMs != b[i].FirstFlaggedTMs)
                {
                    return false;
                }
            }
            return true;
        }

        private static bool CompareRankingStatusesExact(List<SolenoidRankingRecord> a, List<SolenoidRankingRecord> b)
        {
            var mapB = b.ToDictionary(x => x.SolenoidId);
            foreach (var r in a)
            {
                if (!mapB.TryGetValue(r.SolenoidId, out var rb)) return false;
                if (r.CurrentAnomalyStatus != rb.CurrentAnomalyStatus
                    || r.HistoricalMaxSeverity != rb.HistoricalMaxSeverity
                    || r.ObservedMissCount != rb.ObservedMissCount
                    || r.CompletedObsCount != rb.CompletedObsCount)
                {
                    Console.Error.WriteLine(
                        $"  Mode B mismatch on S{r.SolenoidId}: A=({r.CurrentAnomalyStatus},{r.HistoricalMaxSeverity},{r.ObservedMissCount}/{r.CompletedObsCount}) " +
                        $"vs B=({rb.CurrentAnomalyStatus},{rb.HistoricalMaxSeverity},{rb.ObservedMissCount}/{rb.CompletedObsCount})");
                    return false;
                }
            }
            return true;
        }

        private static void ExportReplayOutputs(
            string outDir,
            ReplayResult pass1,
            ReplayResult modeB,
            bool deterministic,
            bool modeBExactStatus,
            int totalRecords)
        {
            var inv = CultureInfo.InvariantCulture;

            // 1. machine_state.csv
            using (var sw = new StreamWriter(Path.Combine(outDir, "machine_state.csv"), false, Encoding.UTF8))
            {
                sw.WriteLine("run_id,t_ms,belt_speed_cps,encoder_fault_active,belt_stopped,machine_state,estimated_belt_position_cups");
                foreach (var p in pass1.MachineState)
                {
                    sw.WriteLine(string.Join(",",
                        p.RunId.ToString(inv),
                        p.TMs.ToString(inv),
                        p.BeltSpeedCps.HasValue ? p.BeltSpeedCps.Value.ToString("R", inv) : "",
                        p.EncoderFaultActive.HasValue ? p.EncoderFaultActive.Value.ToString(inv) : "",
                        p.BeltStopped.HasValue ? p.BeltStopped.Value.ToString(inv) : "",
                        p.MachineState,
                        p.EstimatedBeltPositionCups.ToString("R", inv)));
                }
            }

            // 2. sensor_hit_matches.csv
            using (var sw = new StreamWriter(Path.Combine(outDir, "sensor_hit_matches.csv"), false, Encoding.UTF8))
            {
                sw.WriteLine("sensor_hit_id,decision_id,run_id,lane,cup_index,sensor_t_ms,decision_t_ms,travel_distance_cups,distance_residual_cups,match_status");
                foreach (var m in pass1.Matches)
                {
                    sw.WriteLine(string.Join(",",
                        m.SensorHitId.ToString(inv),
                        m.DecisionId.HasValue ? m.DecisionId.Value.ToString(inv) : "",
                        m.RunId.ToString(inv),
                        m.Lane.ToString(inv),
                        m.CupIndex.ToString(inv),
                        m.SensorTMs.ToString(inv),
                        m.DecisionTMs.HasValue ? m.DecisionTMs.Value.ToString(inv) : "",
                        m.TravelDistanceCups.HasValue ? m.TravelDistanceCups.Value.ToString("R", inv) : "",
                        m.DistanceResidualCups.HasValue ? m.DistanceResidualCups.Value.ToString("R", inv) : "",
                        m.MatchStatus));
                }
            }

            // 3. ejection_outcomes.csv
            using (var sw = new StreamWriter(Path.Combine(outDir, "ejection_outcomes.csv"), false, Encoding.UTF8))
            {
                sw.WriteLine("decision_id,run_id,solenoid_id,ejection_failure_label,outcome_status,observable_t_ms,observation_complete");
                foreach (var o in pass1.Outcomes)
                {
                    sw.WriteLine(string.Join(",",
                        o.DecisionId.ToString(inv),
                        o.RunId.ToString(inv),
                        o.SolenoidId.ToString(inv),
                        o.EjectionFailureLabel.HasValue ? o.EjectionFailureLabel.Value.ToString(inv) : "",
                        o.OutcomeStatus,
                        o.ObservableTMs.HasValue ? o.ObservableTMs.Value.ToString(inv) : "",
                        o.ObservationComplete ? "1" : "0"));
                }
            }

            // 4. solenoid_updates.csv (valid 5m updates + flagged updates for feature/IF/CUSUM parity)
            using (var sw = new StreamWriter(Path.Combine(outDir, "solenoid_updates.csv"), false, Encoding.UTF8))
            {
                sw.WriteLine(
                    "run_id,update_t_ms,solenoid_id,is_valid_5m,completed_obs_5m,observed_miss_5m,miss_rate_1m,miss_rate_5m,miss_rate_15m," +
                    "max_consec_misses_5m,trend_1m_vs_15m,peer_mad_zscore_5m,request_freq_per_min_5m,operational_anomaly_flag," +
                    "inc_completed_obs,inc_observed_miss,rule_raw_status,cusum_fleet_s,cusum_self_s,cusum_fleet_raw_status,cusum_self_raw_status," +
                    "if_score,if_raw_status,combined_score,current_anomaly_status,evidence_state");
                foreach (var u in pass1.Updates)
                {
                    if (!u.IsValid5m && u.CurrentAnomalyStatus == SolenoidStatus.INSUFFICIENT_DATA) continue;
                    sw.WriteLine(string.Join(",",
                        u.RunId.ToString(inv),
                        u.UpdateTMs.ToString(inv),
                        u.SolenoidId.ToString(inv),
                        u.IsValid5m ? "1" : "0",
                        u.CompletedObs5m.ToString(inv),
                        u.ObservedMiss5m.ToString(inv),
                        FmtDouble(u.MissRate1m),
                        FmtDouble(u.MissRate5m),
                        FmtDouble(u.MissRate15m),
                        u.MaxConsecMisses5m.ToString(inv),
                        FmtDouble(u.Trend1mVs15m),
                        FmtDouble(u.PeerMadZscore5m),
                        FmtDouble(u.RequestFreqPerMin5m),
                        u.OperationalAnomalyFlag ? "1" : "0",
                        u.IncCompletedObs.ToString(inv),
                        u.IncObservedMiss.ToString(inv),
                        u.RuleRawStatus.ToString(),
                        FmtDouble(u.CusumFleetS),
                        FmtDouble(u.CusumSelfS),
                        u.CusumFleetRawStatus.ToString(),
                        u.CusumSelfRawStatus.ToString(),
                        FmtDouble(u.IfScore),
                        u.IfRawStatus.ToString(),
                        FmtDouble(u.CombinedScore),
                        u.CurrentAnomalyStatus.ToString(),
                        u.EvidenceState.ToString()));
                }
            }

            // 5. solenoid_rankings.csv
            using (var sw = new StreamWriter(Path.Combine(outDir, "solenoid_rankings.csv"), false, Encoding.UTF8))
            {
                sw.WriteLine(
                    "rank,solenoid_id,lane,outlet,request_count,completed_obs_count,pending_obs_count,unknown_obs_count,observed_miss_count," +
                    "missed_ejection_rate,anomaly_score,current_anomaly_status,historical_max_severity,historical_alarm_episodes," +
                    "recovered_to_normal,current_evidence_state,max_consec_misses,operational_anomaly_flag," +
                    "rule_persisted_status,cusum_fleet_persisted_status,cusum_self_persisted_status,if_persisted_status," +
                    "if_score,cusum_fleet_max,cusum_self_max,first_valid_5m_t_ms,first_flagged_t_ms,last_flagged_t_ms,flag_reason");
                foreach (var r in pass1.Rankings)
                {
                    sw.WriteLine(string.Join(",",
                        r.Rank.ToString(inv),
                        r.SolenoidId.ToString(inv),
                        r.Lane.ToString(inv),
                        r.Outlet.ToString(inv),
                        r.RequestCount.ToString(inv),
                        r.CompletedObsCount.ToString(inv),
                        r.PendingObsCount.ToString(inv),
                        r.UnknownObsCount.ToString(inv),
                        r.ObservedMissCount.ToString(inv),
                        r.MissedEjectionRate.HasValue ? r.MissedEjectionRate.Value.ToString("R", inv) : "",
                        r.AnomalyScore.HasValue ? r.AnomalyScore.Value.ToString("R", inv) : "",
                        r.CurrentAnomalyStatus.ToString(),
                        r.HistoricalMaxSeverity.ToString(),
                        r.HistoricalAlarmEpisodes.ToString(inv),
                        r.RecoveredToNormal ? "1" : "0",
                        r.CurrentEvidenceState.ToString(),
                        r.MaxConsecMisses.ToString(inv),
                        r.OperationalAnomalyFlag ? "1" : "0",
                        r.RulePersistedStatus.ToString(),
                        r.CusumFleetPersistedStatus.ToString(),
                        r.CusumSelfPersistedStatus.ToString(),
                        r.IfPersistedStatus.ToString(),
                        r.IfScore.HasValue ? r.IfScore.Value.ToString("R", inv) : "",
                        r.CusumFleetMax.HasValue ? r.CusumFleetMax.Value.ToString("R", inv) : "",
                        r.CusumSelfMax.HasValue ? r.CusumSelfMax.Value.ToString("R", inv) : "",
                        r.FirstValid5mTMs.HasValue ? r.FirstValid5mTMs.Value.ToString(inv) : "",
                        r.FirstFlaggedTMs.HasValue ? r.FirstFlaggedTMs.Value.ToString(inv) : "",
                        r.LastFlaggedTMs.HasValue ? r.LastFlaggedTMs.Value.ToString(inv) : "",
                        CsvEscape(r.FlagReason)));
                }
            }

            // 6. replay_metrics.json
            var onnxMs = pass1.Latencies.Where(x => x.ActiveSolenoidCount > 0).Select(x => x.OnnxMs).OrderBy(x => x).ToArray();
            var tickMs = pass1.Latencies.Select(x => x.TotalTickMs).OrderBy(x => x).ToArray();
            var metrics = new
            {
                total_records = totalRecords,
                total_ticks = pass1.Latencies.Count,
                mode_a_wall_seconds = pass1.WallSeconds,
                mode_a_throughput_rec_per_s = totalRecords / pass1.WallSeconds,
                mode_b_wall_seconds = modeB.WallSeconds,
                deterministic = deterministic,
                mode_b_exact_status_match = modeBExactStatus,
                peak_working_set_mb = pass1.PeakWorkingSetMb,
                managed_memory_mb = pass1.ManagedMemoryMb,
                onnx_batch_ms = new
                {
                    count = onnxMs.Length,
                    mean = onnxMs.Length > 0 ? onnxMs.Average() : 0.0,
                    p50 = Quantile(onnxMs, 0.50),
                    p95 = Quantile(onnxMs, 0.95),
                    p99 = Quantile(onnxMs, 0.99),
                    max = onnxMs.Length > 0 ? onnxMs[^1] : 0.0
                },
                full_tick_ms = new
                {
                    count = tickMs.Length,
                    mean = tickMs.Length > 0 ? tickMs.Average() : 0.0,
                    p50 = Quantile(tickMs, 0.50),
                    p95 = Quantile(tickMs, 0.95),
                    p99 = Quantile(tickMs, 0.99),
                    max = tickMs.Length > 0 ? tickMs[^1] : 0.0
                }
            };
            File.WriteAllText(
                Path.Combine(outDir, "replay_metrics.json"),
                JsonSerializer.Serialize(metrics, new JsonSerializerOptions { WriteIndented = true }));
        }

        private static void PrintLatencySummary(ReplayResult res, int totalRecords)
        {
            var onnxMs = res.Latencies.Where(x => x.ActiveSolenoidCount > 0).Select(x => x.OnnxMs).OrderBy(x => x).ToArray();
            var tickMs = res.Latencies.Select(x => x.TotalTickMs).OrderBy(x => x).ToArray();
            Console.WriteLine("----------------------------------------------------------------------");
            Console.WriteLine("  Measured C# Replay & ONNX Inference Performance");
            Console.WriteLine("----------------------------------------------------------------------");
            Console.WriteLine($"  4h replay wall time : {res.WallSeconds:F2} s ({totalRecords / res.WallSeconds:N0} records/s)");
            Console.WriteLine($"  Peak working set    : {res.PeakWorkingSetMb:F1} MB (Managed: {res.ManagedMemoryMb} MB)");
            Console.WriteLine($"  ONNX batch latency  : mean={onnxMs.Average():F3} ms | p50={Quantile(onnxMs, 0.50):F3} ms | p95={Quantile(onnxMs, 0.95):F3} ms | p99={Quantile(onnxMs, 0.99):F3} ms | max={onnxMs[^1]:F3} ms");
            Console.WriteLine($"  Full 10s tick       : mean={tickMs.Average():F3} ms | p50={Quantile(tickMs, 0.50):F3} ms | p95={Quantile(tickMs, 0.95):F3} ms | p99={Quantile(tickMs, 0.99):F3} ms | max={tickMs[^1]:F3} ms");
            Console.WriteLine("----------------------------------------------------------------------");
        }

        // =========================================================================
        // 8 Streaming Edge-Case Unit Tests
        // =========================================================================
        private static void RunAllEdgeCaseTests(DeploymentConfig cfg)
        {
            Test1_ConveyorStopSurvival(cfg);
            Test2_DelayedSensorHitWithinLateness(cfg);
            Test3_IdenticalTimestampOrdering(cfg);
            Test4_AmbiguousAndRunEndCensoring(cfg);
            Test5_DuplicateIdRejection(cfg);
            Test6_OverlappingWindowNonDoubleCounting(cfg);
            Test7_PendingResetOnClear(cfg);
            Test8_InactivityNeverAdvancesRecovery(cfg);
        }

        private static void Assert(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException($"UNIT TEST FAILED: {message}");
        }

        private static void Test1_ConveyorStopSurvival(DeploymentConfig cfg)
        {
            // 30-minute simulated conveyor stop: pending decision must NOT be pruned or marked 0 during stop,
            // and must match sensor_hit after belt resumes!
            using var pipe = new SolenoidAnomalyPipeline(cfg, new ZeroModelRunner(), maxLatenessMsOverride: 0);
            long t0 = 1_000_000;
            pipe.SubmitEvent(new RawEvent(1, t0, "run_start", text: "2026-01-01T00:00:00Z"));
            pipe.SubmitEvent(new RawEvent(2, t0, "belt_speed", value: 8.0));
            // Decision at t0 + 1s (pos = 8 cups)
            pipe.SubmitDecision(new RawDecision(10, t0 + 1000, "2026-01-01T00:00:00Z", lane: 1, cupIndex: 42, status: 0, outlet: 1, solenoid: 1));
            // Belt stops at t0 + 5s (pos = 40 cups; travel so far = 32 cups < 106)
            pipe.SubmitEvent(new RawEvent(3, t0 + 5000, "belt_speed", value: 0.0));
            pipe.AdvanceTo(t0 + 5000);

            // Advance 30 minutes (1,800,000 ms) while belt is stopped
            pipe.AdvanceTo(t0 + 5000 + 1_800_000);
            var outcome = pipe.FaultLabeler.EjectionOutcomes[0];
            Assert(!outcome.IsSettled && outcome.OutcomeStatus == "pending",
                $"Test1: Expected pending during 30m belt stop, got {outcome.OutcomeStatus}");

            // Belt restarts at t0 + 1_805_000 ms at 8 cups/s; remaining distance = 106 - 32 = 74 cups -> 9.25s = 9250 ms
            pipe.SubmitEvent(new RawEvent(4, t0 + 1_805_000, "belt_speed", value: 8.0));
            pipe.SubmitSensorHit(new RawSensorHit(100, t0 + 1_805_000 + 9250, lane: 1, cupIndex: 42));
            pipe.AdvanceTo(t0 + 1_805_000 + 10000);

            Assert(outcome.EjectionFailureLabel == 1 && outcome.OutcomeStatus == "observed_missed_ejection",
                $"Test1: Expected observed_missed_ejection after restart, got {outcome.OutcomeStatus}");
            Console.WriteLine("  [PASS] Test 1: 30-min conveyor stop survival (no wall-clock pruning)");
        }

        private static void Test2_DelayedSensorHitWithinLateness(DeploymentConfig cfg)
        {
            // Decision at t=1000 (pos=8). Expected sensor hit at pos=114 (t=14250). Completion threshold pos=118 (t=14750).
            // Clock advances to t=15500 BEFORE the late sensor_hit (t=14250) arrives (1250 ms late < 2000 ms max_lateness_ms).
            using var pipe = new SolenoidAnomalyPipeline(cfg, new ZeroModelRunner(), maxLatenessMsOverride: 2000);
            long t0 = 1_000_000;
            pipe.SubmitEvent(new RawEvent(1, t0, "run_start", text: "2026-01-01T00:00:00Z"));
            pipe.SubmitEvent(new RawEvent(2, t0, "belt_speed", value: 8.0));
            pipe.SubmitDecision(new RawDecision(10, t0 + 1000, "2026-01-01T00:00:00Z", lane: 1, cupIndex: 7, status: 0, outlet: 2, solenoid: 2));
            // Advance clock to t0 + 15500 -> watermark = t0 + 13500 < 14750, so decision stays pending!
            pipe.AdvanceTo(t0 + 15500);
            var outcome = pipe.FaultLabeler.EjectionOutcomes[0];
            Assert(!outcome.IsSettled, "Test2: Decision prematurely settled before lateness watermark!");

            // Late sensor_hit arrives with event time t0 + 14250 (> watermark t0 + 13500)
            bool accepted = pipe.SubmitSensorHit(new RawSensorHit(50, t0 + 14250, lane: 1, cupIndex: 7));
            Assert(accepted, "Test2: Late sensor_hit within max_lateness_ms was rejected!");
            pipe.AdvanceTo(t0 + 18000);
            Assert(outcome.EjectionFailureLabel == 1 && outcome.OutcomeStatus == "observed_missed_ejection",
                $"Test2: Expected observed_missed_ejection for late hit, got {outcome.OutcomeStatus}");
            Console.WriteLine("  [PASS] Test 2: Delayed out-of-order sensor_hit within max_lateness_ms");
        }

        private static void Test3_IdenticalTimestampOrdering(DeploymentConfig cfg)
        {
            var buf = new EventTimeReorderBuffer(0);
            long t = 5_000_000;
            // Enqueue in reverse order: SensorHit, Decision, Event at identical timestamp
            buf.TryEnqueue(new RawSensorHit(1, t, 1, 10));
            buf.TryEnqueue(new RawDecision(1, t, "2026-01-01T00:00:00Z", 1, 10, 0, 1, 1));
            buf.TryEnqueue(new RawEvent(1, t, "belt_speed", value: 8.0));
            buf.AdvanceClock(t);
            var ready = buf.DrainReady();
            Assert(ready.Count == 3
                && ready[0].Kind == StreamRecordKind.Event
                && ready[1].Kind == StreamRecordKind.Decision
                && ready[2].Kind == StreamRecordKind.SensorHit,
                "Test3: Identical timestamp ordering violated Event < Decision < SensorHit");
            Console.WriteLine("  [PASS] Test 3: Identical timestamp ordering (Event < Decision < SensorHit)");
        }

        private static void Test4_AmbiguousAndRunEndCensoring(DeploymentConfig cfg)
        {
            using var pipe = new SolenoidAnomalyPipeline(cfg, new ZeroModelRunner(), maxLatenessMsOverride: 0);
            long t0 = 2_000_000;
            pipe.SubmitEvent(new RawEvent(1, t0, "run_start", text: "2026-01-01T00:00:00Z"));
            pipe.SubmitEvent(new RawEvent(2, t0, "belt_speed", value: 8.0));
            // Two decisions on same cup 0.1s apart (0.8 cups apart -> both within +-4.0 cup tolerance of a single sensor_hit)
            pipe.SubmitDecision(new RawDecision(1, t0 + 1000, "2026-01-01T00:00:00Z", 1, 99, 0, 1, 1));
            pipe.SubmitDecision(new RawDecision(2, t0 + 1100, "2026-01-01T00:00:00Z", 1, 99, 0, 1, 1));
            // One unsettled decision right before run end
            pipe.SubmitDecision(new RawDecision(3, t0 + 14000, "2026-01-01T00:00:00Z", 1, 100, 0, 1, 1));
            // Sensor hit at t0 + 14300 -> travel 106.4 and 105.6 cups -> ambiguous!
            pipe.SubmitSensorHit(new RawSensorHit(10, t0 + 14300, 1, 99));
            pipe.AdvanceTo(t0 + 14300);
            pipe.FlushRunEnd(t0 + 15000);

            Assert(pipe.FaultLabeler.Matches[0].MatchStatus == "ambiguous_sensor_hit", "Test4: Expected ambiguous_sensor_hit");
            var o1 = pipe.FaultLabeler.EjectionOutcomes[0];
            var o2 = pipe.FaultLabeler.EjectionOutcomes[1];
            var o3 = pipe.FaultLabeler.EjectionOutcomes[2];
            Assert(o1.OutcomeStatus == "unknown" && o2.OutcomeStatus == "unknown", "Test4: Ambiguous decisions must be unknown");
            Assert(o3.OutcomeStatus == "unknown" && o3.OutcomeReason == "right_censored_incomplete_observation_window",
                $"Test4: Run-end decision must be right-censored unknown, got {o3.OutcomeStatus}/{o3.OutcomeReason}");
            Console.WriteLine("  [PASS] Test 4: Ambiguous matching and run-end right-censoring");
        }

        private static void Test5_DuplicateIdRejection(DeploymentConfig cfg)
        {
            var buf = new EventTimeReorderBuffer(0);
            Assert(buf.TryEnqueue(new RawDecision(42, 1000, "r", 1, 1, 0, 1, 1)), "Test5: First enqueue failed");
            Assert(!buf.TryEnqueue(new RawDecision(42, 1000, "r", 1, 1, 0, 1, 1)), "Test5: Duplicate decision accepted");
            Assert(buf.DuplicateDroppedCount == 1, "Test5: Duplicate counter mismatch");
            Console.WriteLine("  [PASS] Test 5: Duplicate (kind, id) rejection");
        }

        private static void Test6_OverlappingWindowNonDoubleCounting(DeploymentConfig cfg)
        {
            // Verify that a single missed-ejection event appears in inc_observed_miss on ONLY ONE 10s tick
            using var pipe = new SolenoidAnomalyPipeline(cfg, new ZeroModelRunner(), maxLatenessMsOverride: 0, recordUpdateHistory: true);
            long t0 = 3_000_000;
            pipe.SubmitEvent(new RawEvent(1, t0, "run_start", text: "2026-01-01T00:00:00Z"));
            pipe.SubmitEvent(new RawEvent(2, t0, "belt_speed", value: 8.0));
            pipe.SubmitDecision(new RawDecision(1, t0 + 1000, "2026-01-01T00:00:00Z", 1, 5, 0, 1, 1));
            pipe.SubmitSensorHit(new RawSensorHit(1, t0 + 14250, 1, 5));
            pipe.AdvanceTo(t0 + 45000);
            pipe.FlushRunEnd(t0 + 45000);

            int sumIncMiss = pipe.UpdateHistory.Where(u => u.SolenoidId == 1).Sum(u => u.IncObservedMiss);
            Assert(sumIncMiss == 1, $"Test6: Expected sum(inc_observed_miss)==1 across overlapping ticks, got {sumIncMiss}");
            Console.WriteLine("  [PASS] Test 6: Overlapping-window non-double-counting");
        }

        private static void Test7_PendingResetOnClear(DeploymentConfig cfg)
        {
            // Feed a 20s burst of misses (below 30s warning persistence), then clean normal observations -> must NOT confirm WARNING!
            using var pipe = new SolenoidAnomalyPipeline(cfg, new ZeroModelRunner(-0.1), maxLatenessMsOverride: 0);
            long t0 = 4_000_000;
            pipe.SubmitEvent(new RawEvent(1, t0, "run_start", text: "2026-01-01T00:00:00Z"));
            pipe.SubmitEvent(new RawEvent(2, t0, "belt_speed", value: 8.0));

            long decId = 1, hitId = 1;
            // First 20s: 20 decisions, 4 misses (20% miss rate -> raw WARNING/CRITICAL, but only 20s duration < 30s)
            for (int k = 0; k < 20; k++)
            {
                long dt = t0 + 1000 + k * 800;
                int cup = 1 + (k % 2000);
                pipe.SubmitDecision(new RawDecision(decId++, dt, "2026-01-01T00:00:00Z", 1, cup, 0, 1, 1));
                if (k < 4)
                {
                    pipe.SubmitSensorHit(new RawSensorHit(hitId++, dt + 13250, 1, cup));
                }
            }
            // Next 60s: 60 clean decisions (0 misses -> drops miss rate below warning threshold)
            for (int k = 0; k < 60; k++)
            {
                long dt = t0 + 20000 + k * 800;
                int cup = 500 + (k % 1500);
                pipe.SubmitDecision(new RawDecision(decId++, dt, "2026-01-01T00:00:00Z", 1, cup, 0, 1, 1));
            }
            pipe.AdvanceTo(t0 + 100000);
            pipe.FlushRunEnd(t0 + 100000);

            var s1 = pipe.GetSolenoidStatus(1)!;
            Assert(s1.CurrentAnomalyStatus == SolenoidStatus.NORMAL && s1.HistoricalMaxSeverity == SolenoidStatus.NORMAL,
                $"Test7: Short transient burst should reset before confirmation, got current={s1.CurrentAnomalyStatus}, hist={s1.HistoricalMaxSeverity}");
            Console.WriteLine("  [PASS] Test 7: Pending confirmation timer/counter resets on clear");
        }

        private static void Test8_InactivityNeverAdvancesRecovery(DeploymentConfig cfg)
        {
            // Trigger a confirmed WARNING/CRITICAL solenoid, then stop sending requests for 5 minutes -> must NOT recover to NORMAL!
            using var pipe = new SolenoidAnomalyPipeline(cfg, new ZeroModelRunner(0.5), maxLatenessMsOverride: 0);
            long t0 = 5_000_000;
            pipe.SubmitEvent(new RawEvent(1, t0, "run_start", text: "2026-01-01T00:00:00Z"));
            pipe.SubmitEvent(new RawEvent(2, t0, "belt_speed", value: 8.0));

            long decId = 1, hitId = 1;
            // 90 seconds of high misses (50% miss rate -> confirmed CRITICAL)
            for (int k = 0; k < 90; k++)
            {
                long dt = t0 + 1000 + k * 1000;
                int cup = 1 + (k % 2000);
                pipe.SubmitDecision(new RawDecision(decId++, dt, "2026-01-01T00:00:00Z", 1, cup, 0, 1, 1));
                if (k % 2 == 0)
                {
                    pipe.SubmitSensorHit(new RawSensorHit(hitId++, dt + 13250, 1, cup));
                }
            }
            pipe.AdvanceTo(t0 + 120_000);
            var mid = pipe.GetSolenoidStatus(1)!;
            Assert(mid.CurrentAnomalyStatus == SolenoidStatus.CRITICAL || mid.CurrentAnomalyStatus == SolenoidStatus.WARNING,
                $"Test8: Expected active alarm before idle period, got {mid.CurrentAnomalyStatus}");

            // Now 5 minutes of total inactivity on solenoid 1
            pipe.AdvanceTo(t0 + 420_000);
            pipe.FlushRunEnd(t0 + 420_000);
            var end = pipe.GetSolenoidStatus(1)!;
            Assert(end.CurrentAnomalyStatus != SolenoidStatus.NORMAL && !end.RecoveredToNormal,
                $"Test8: Inactivity must NEVER advance recovery to NORMAL (got {end.CurrentAnomalyStatus}, recovered={end.RecoveredToNormal})");
            Console.WriteLine("  [PASS] Test 8: Inactivity never advances recovery to NORMAL");
        }

        private static double Quantile(double[] sorted, double q)
        {
            if (sorted.Length == 0) return 0.0;
            double idx = q * (sorted.Length - 1);
            int lo = (int)Math.Floor(idx);
            int hi = (int)Math.Ceiling(idx);
            if (lo == hi) return sorted[lo];
            return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
        }

        private static string FmtDouble(double v) => double.IsNaN(v) ? "" : v.ToString("R", CultureInfo.InvariantCulture);

        private static string CsvEscape(string s)
        {
            if (s.Contains(',') || s.Contains('"') || s.Contains('\n'))
                return "\"" + s.Replace("\"", "\"\"") + "\"";
            return s;
        }

        private static string ResolveDeployRoot()
        {
            string? dir = AppContext.BaseDirectory;
            for (int i = 0; i < 8 && dir != null; i++)
            {
                if (File.Exists(Path.Combine(dir, "config", "deployment_config.json")))
                {
                    return dir;
                }
                dir = Directory.GetParent(dir)?.FullName;
            }
            string cwdCandidate = Path.Combine(Directory.GetCurrentDirectory(), "Anomaly_Detection_Unity_Deployment");
            if (File.Exists(Path.Combine(cwdCandidate, "config", "deployment_config.json")))
                return cwdCandidate;
            throw new DirectoryNotFoundException("Could not locate Anomaly_Detection_Unity_Deployment root.");
        }
    }
}
