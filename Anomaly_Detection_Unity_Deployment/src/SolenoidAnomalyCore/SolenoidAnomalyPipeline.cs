using System;
using System.Collections.Generic;
using System.Diagnostics;
using SolenoidAnomalyCore.Config;
using SolenoidAnomalyCore.Detection;
using SolenoidAnomalyCore.Features;
using SolenoidAnomalyCore.Inference;
using SolenoidAnomalyCore.Labeling;
using SolenoidAnomalyCore.Models;
using SolenoidAnomalyCore.Preprocessing;

namespace SolenoidAnomalyCore
{
    /// <summary>
    /// End-to-end standalone C# streaming pipeline for Solenoid-Level Anomaly Detection.
    /// Accepts raw `event`, `decision`, and `sensor_hit` streams directly (no Python server,
    /// no intermediate databases) and exposes ranked statuses for all 144 configured solenoids.
    /// </summary>
    public sealed class SolenoidAnomalyPipeline : IDisposable
    {
        private readonly DeploymentConfig _config;
        private readonly IAnomalyModelRunner _modelRunner;
        private readonly bool _ownsRunner;
        private readonly EventTimeReorderBuffer _reorder;
        private readonly MachineStateTracker _machine;
        private readonly OnlineFaultLabeler _labeler;
        private readonly SolenoidFeatureEngine _features;
        private readonly SolenoidDetectorEngine _detectors;
        private readonly long _updateStepMs;

        private readonly Dictionary<int, long> _runGridStartTMs = new Dictionary<int, long>();
        private readonly Dictionary<int, long> _runLastTickTMs = new Dictionary<int, long>();
        private readonly List<TickLatencySample> _latencySamples = new List<TickLatencySample>();
        private readonly List<SolenoidUpdateRecord> _updateHistory = new List<SolenoidUpdateRecord>();
        private readonly bool _recordUpdateHistory;

        private List<SolenoidRankingRecord> _latestRankings = new List<SolenoidRankingRecord>();
        private bool _disposed;

        public DeploymentConfig Config => _config;
        public MachineStateTracker MachineState => _machine;
        public OnlineFaultLabeler FaultLabeler => _labeler;
        public SolenoidFeatureEngine FeatureEngine => _features;
        public EventTimeReorderBuffer ReorderBuffer => _reorder;
        public IReadOnlyList<TickLatencySample> LatencySamples => _latencySamples;
        public IReadOnlyList<SolenoidUpdateRecord> UpdateHistory => _updateHistory;

        public SolenoidAnomalyPipeline(
            DeploymentConfig config,
            IAnomalyModelRunner modelRunner,
            long? maxLatenessMsOverride = null,
            bool recordUpdateHistory = false,
            bool ownsRunner = true)
        {
            _config = config ?? throw new ArgumentNullException(nameof(config));
            _modelRunner = modelRunner ?? throw new ArgumentNullException(nameof(modelRunner));
            _ownsRunner = ownsRunner;
            _recordUpdateHistory = recordUpdateHistory;
            _updateStepMs = config.Streaming.UpdateStepS * 1000L;

            long lateness = maxLatenessMsOverride ?? config.Streaming.DefaultMaxLatenessMs;
            _reorder = new EventTimeReorderBuffer(lateness);
            _machine = new MachineStateTracker();
            _labeler = new OnlineFaultLabeler(config.Machine);
            _features = new SolenoidFeatureEngine(config);
            _detectors = new SolenoidDetectorEngine(config);

            _latestRankings = _detectors.BuildRankings(_features.GetRunTotals, 0);
        }

        public static SolenoidAnomalyPipeline CreateDefault(
            string configPath,
            string onnxModelPath,
            long? maxLatenessMsOverride = null,
            bool recordUpdateHistory = false)
        {
            var cfg = DeploymentConfig.LoadFromFile(configPath);
            var runner = new OnnxRuntimeModelRunner(onnxModelPath, cfg);
            return new SolenoidAnomalyPipeline(cfg, runner, maxLatenessMsOverride, recordUpdateHistory, ownsRunner: true);
        }

        public bool SubmitEvent(RawEvent evt) => _reorder.TryEnqueue(evt);
        public bool SubmitDecision(RawDecision dec) => _reorder.TryEnqueue(dec);
        public bool SubmitSensorHit(RawSensorHit hit) => _reorder.TryEnqueue(hit);

        /// <summary>
        /// Advance event-time clock, drain all ready records up to `WatermarkTMs`, finalize
        /// completed delayed observations, and execute any due 10-second solenoid updates.
        /// </summary>
        public int AdvanceTo(long clockTMs)
        {
            _reorder.AdvanceClock(clockTMs);
            return ProcessEnvelopes(_reorder.DrainReady(), isFlush: false);
        }

        /// <summary>
        /// Flush all remaining buffered records on run end, right-censor unsettled decisions
        /// as `unknown`, and execute the final run-end update tick.
        /// </summary>
        public void FlushRunEnd(long runEndTMs)
        {
            _reorder.AdvanceClock(runEndTMs);
            ProcessEnvelopes(_reorder.FlushAll(), isFlush: true);

            int rid = _machine.CurrentRunId;
            if (rid > 0)
            {
                FinalizeAndRegisterCompleted(rid, runEndTMs);
                _labeler.FlushRunEnd(rid);
                ExecuteDueTicks(rid, runEndTMs, forceFinalTick: true);
                _latestRankings = _detectors.BuildRankings(_features.GetRunTotals, runEndTMs);
            }
        }

        public IReadOnlyList<SolenoidRankingRecord> GetRankings() => _latestRankings;

        public SolenoidRankingRecord? GetSolenoidStatus(int solenoidId)
        {
            for (int i = 0; i < _latestRankings.Count; i++)
            {
                if (_latestRankings[i].SolenoidId == solenoidId)
                {
                    return _latestRankings[i];
                }
            }
            return null;
        }

        private int ProcessEnvelopes(List<StreamEnvelope> ready, bool isFlush)
        {
            int ticksExecuted = 0;
            int i = 0;
            while (i < ready.Count)
            {
                long tMs = ready[i].TMs;

                // 1. Consolidate all simultaneous Events at exact `tMs` (sorted by ascending `id`)
                var sameTEvents = new List<RawEvent>();
                while (i < ready.Count && ready[i].TMs == tMs && ready[i].Kind == StreamRecordKind.Event)
                {
                    sameTEvents.Add(ready[i].Event);
                    i++;
                }
                if (sameTEvents.Count > 0)
                {
                    int prevRunId = _machine.CurrentRunId;
                    int rid = _machine.ApplyEventsAtTimestamp(tMs, sameTEvents);
                    if (rid > 0 && prevRunId > 0 && rid != prevRunId)
                    {
                        FinalizeAndRegisterCompleted(prevRunId, tMs);
                        _labeler.FlushRunEnd(prevRunId);
                    }
                }

                // 2. Process all Decisions at exact `tMs`
                while (i < ready.Count && ready[i].TMs == tMs && ready[i].Kind == StreamRecordKind.Decision)
                {
                    RawDecision dec = ready[i].Decision;
                    int rid = _machine.EnsureRunForDecision(dec.RunStart, dec.TMs);
                    if (!_runGridStartTMs.ContainsKey(rid))
                    {
                        // Match Python `run_bounds_df = MIN(decision.t_ms)` for exact 10s grid alignment
                        _runGridStartTMs[rid] = dec.TMs;
                        _runLastTickTMs[rid] = dec.TMs;
                    }
                    double? pos = _machine.EstimateBeltPositionAt(rid, dec.TMs);
                    var outcome = _labeler.OnDecision(rid, dec, pos);
                    if (outcome != null)
                    {
                        _features.RegisterEjectionRequest(outcome);
                    }
                    i++;
                }

                // 3. Process all SensorHits at exact `tMs`
                while (i < ready.Count && ready[i].TMs == tMs && ready[i].Kind == StreamRecordKind.SensorHit)
                {
                    RawSensorHit hit = ready[i].SensorHit;
                    int rid = _machine.CurrentRunId;
                    if (rid > 0)
                    {
                        double? pos = _machine.EstimateBeltPositionAt(rid, hit.TMs);
                        var match = _labeler.OnSensorHit(rid, hit, pos);
                        if (match.MatchStatus == "observed_missed_ejection" && match.DecisionId.HasValue
                            && _labeler.TryGetEjectionOutcome(match.DecisionId.Value, out var matchedOutcome))
                        {
                            // Register immediately completed positive outcome
                            _features.RegisterCompletedOutcome(matchedOutcome);
                        }
                    }
                    i++;
                }

                // 4. Finalize negative completions up to `tMs` (safe because all hits <= tMs are already processed!)
                int activeRun = _machine.CurrentRunId;
                if (activeRun > 0 && _runGridStartTMs.ContainsKey(activeRun))
                {
                    FinalizeAndRegisterCompleted(activeRun, tMs);
                    ticksExecuted += ExecuteDueTicks(activeRun, tMs, forceFinalTick: false);
                }
            }

            if (!isFlush && _machine.CurrentRunId > 0 && _reorder.WatermarkTMs > 0)
            {
                int rid = _machine.CurrentRunId;
                FinalizeAndRegisterCompleted(rid, _reorder.WatermarkTMs);
                ticksExecuted += ExecuteDueTicks(rid, _reorder.WatermarkTMs, forceFinalTick: false);
            }

            if (ticksExecuted > 0 && _machine.CurrentRunId > 0)
            {
                long clock = _reorder.WatermarkTMs > 0 ? _reorder.WatermarkTMs : _reorder.MaxSeenTMs;
                _latestRankings = _detectors.BuildRankings(_features.GetRunTotals, clock);
            }
            return ticksExecuted;
        }

        private void FinalizeAndRegisterCompleted(int runId, long watermarkTMs)
        {
            var settled = _labeler.FinalizeCompletedUpTo(runId, watermarkTMs, _machine);
            for (int i = 0; i < settled.Count; i++)
            {
                _features.RegisterCompletedOutcome(settled[i]);
            }
        }

        private int ExecuteDueTicks(int runId, long upToTMs, bool forceFinalTick)
        {
            if (!_runGridStartTMs.TryGetValue(runId, out long gridStart)) return 0;
            long lastTick = _runLastTickTMs[runId];
            int count = 0;

            while (lastTick + _updateStepMs <= upToTMs)
            {
                long nextTick = lastTick + _updateStepMs;
                RunSingleTick(runId, gridStart, lastTick, nextTick);
                lastTick = nextTick;
                count++;
            }

            if (forceFinalTick && lastTick < upToTMs)
            {
                RunSingleTick(runId, gridStart, lastTick, upToTMs);
                lastTick = upToTMs;
                count++;
            }

            _runLastTickTMs[runId] = lastTick;
            return count;
        }

        private void RunSingleTick(int runId, long gridStartTMs, long prevTickTMs, long curTickTMs)
        {
            var swTotal = Stopwatch.StartNew();
            List<SolenoidUpdateRecord> updates = _features.ComputeTickFeatures(runId, gridStartTMs, prevTickTMs, curTickTMs);

            var validUpdates = new List<SolenoidUpdateRecord>(updates.Count);
            for (int i = 0; i < updates.Count; i++)
            {
                if (updates[i].IsValid5m) validUpdates.Add(updates[i]);
            }

            var ifMap = new Dictionary<int, double>(validUpdates.Count);
            double onnxMs = 0.0;
            if (validUpdates.Count > 0)
            {
                float[] scaled = _features.BuildScaledBatchForOnnx(validUpdates);
                var swOnnx = Stopwatch.StartNew();
                double[] scores = _modelRunner.ScoreBatch(scaled, validUpdates.Count);
                swOnnx.Stop();
                onnxMs = swOnnx.Elapsed.TotalMilliseconds;
                for (int i = 0; i < validUpdates.Count; i++)
                {
                    ifMap[validUpdates[i].SolenoidId] = scores[i];
                }
            }

            _detectors.ApplyTick(updates, ifMap);
            swTotal.Stop();

            _latencySamples.Add(new TickLatencySample
            {
                UpdateTMs = curTickTMs,
                ActiveSolenoidCount = validUpdates.Count,
                OnnxMs = onnxMs,
                TotalTickMs = swTotal.Elapsed.TotalMilliseconds
            });

            if (_recordUpdateHistory)
            {
                _updateHistory.AddRange(updates);
            }
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                if (_ownsRunner) _modelRunner.Dispose();
                _disposed = true;
            }
        }
    }
}
