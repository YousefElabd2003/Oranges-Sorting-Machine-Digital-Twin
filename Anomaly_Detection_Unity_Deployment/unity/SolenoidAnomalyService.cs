using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using SolenoidAnomalyCore;
using SolenoidAnomalyCore.Models;
using UnityEngine;

namespace SolenoidAnomalyUnity
{
    /// <summary>
    /// Singleton Unity MonoBehaviour hosting the offline <see cref="SolenoidAnomalyPipeline"/>.
    /// Accepts raw sorting-line events from any thread via thread-safe queues and publishes
    /// updated rankings for all 144 configured solenoids on the Unity main thread.
    /// </summary>
    public sealed class SolenoidAnomalyService : MonoBehaviour
    {
        public static SolenoidAnomalyService Instance { get; private set; }

        [Header("Deployment Asset Paths (relative to Application.streamingAssetsPath)")]
        [SerializeField] private string configRelativePath = "SolenoidAD/deployment_config.json";
        [SerializeField] private string modelRelativePath = "SolenoidAD/if_solenoid.onnx";

        [Header("Streaming Settings")]
        [Tooltip("Maximum event-time lateness buffer in milliseconds (default 2000 ms for live streaming).")]
        [SerializeField] private long maxLatenessMs = 2000;

        [Tooltip("Maximum queued records drained per Unity frame to prevent frame spikes.")]
        [SerializeField] private int maxRecordsPerFrame = 2000;

        private readonly ConcurrentQueue<RawEvent> _eventQueue = new ConcurrentQueue<RawEvent>();
        private readonly ConcurrentQueue<RawDecision> _decisionQueue = new ConcurrentQueue<RawDecision>();
        private readonly ConcurrentQueue<RawSensorHit> _sensorHitQueue = new ConcurrentQueue<RawSensorHit>();

        private SolenoidAnomalyPipeline _pipeline;
        private readonly Dictionary<int, SolenoidRankingRecord> _statusById = new Dictionary<int, SolenoidRankingRecord>(144);
        private long _latestClockTMs;
        private bool _initialized;

        /// <summary>
        /// Fired on the Unity main thread whenever a 10-second update tick refreshes solenoid rankings.
        /// </summary>
        public event Action<IReadOnlyList<SolenoidRankingRecord>> OnRankingsUpdated;

        public bool IsInitialized => _initialized;
        public long LatestClockTMs => _latestClockTMs;

        private void Awake()
        {
            if (Instance != null && Instance != this)
            {
                Destroy(gameObject);
                return;
            }
            Instance = this;
            InitializePipeline();
        }

        public void InitializePipeline()
        {
            if (_initialized) return;

            string configPath = Path.Combine(Application.streamingAssetsPath, configRelativePath);
            string modelPath = Path.Combine(Application.streamingAssetsPath, modelRelativePath);

            if (!File.Exists(configPath))
            {
                Debug.LogError($"[SolenoidAnomalyService] Missing config file: {configPath}");
                return;
            }
            if (!File.Exists(modelPath))
            {
                Debug.LogError($"[SolenoidAnomalyService] Missing ONNX model file: {modelPath}");
                return;
            }

            try
            {
                _pipeline = SolenoidAnomalyPipeline.CreateDefault(
                    configPath,
                    modelPath,
                    maxLatenessMsOverride: maxLatenessMs,
                    recordUpdateHistory: false);

                RefreshCacheAndNotify(_pipeline.GetRankings());
                _initialized = true;
                Debug.Log($"[SolenoidAnomalyService] Initialized offline pipeline (ONNX={modelPath}, maxLatenessMs={maxLatenessMs}).");
            }
            catch (Exception ex)
            {
                Debug.LogError($"[SolenoidAnomalyService] Initialization failed: {ex}");
            }
        }

        /// <summary>Thread-safe ingestion of a raw machine event (belt_speed, encoder_fault, run_start, etc.).</summary>
        public void SubmitEvent(RawEvent evt)
        {
            _eventQueue.Enqueue(evt);
        }

        /// <summary>Thread-safe ingestion of a raw camera sorting decision.</summary>
        public void SubmitDecision(RawDecision decision)
        {
            _decisionQueue.Enqueue(decision);
        }

        /// <summary>Thread-safe ingestion of a raw lane-end sensor hit.</summary>
        public void SubmitSensorHit(RawSensorHit hit)
        {
            _sensorHitQueue.Enqueue(hit);
        }

        /// <summary>
        /// Advance event-time clock explicitly during idle periods or simulated replay.
        /// Must be called on the Unity main thread.
        /// </summary>
        public void AdvanceClock(long clockTMs)
        {
            if (!_initialized) return;
            if (clockTMs > _latestClockTMs) _latestClockTMs = clockTMs;

            int ticks = _pipeline.AdvanceTo(_latestClockTMs);
            if (ticks > 0)
            {
                RefreshCacheAndNotify(_pipeline.GetRankings());
            }
        }

        /// <summary>
        /// Flush remaining buffered records at production run end and right-censor unsettled decisions.
        /// Must be called on the Unity main thread.
        /// </summary>
        public void FlushRunEnd(long runEndTMs)
        {
            if (!_initialized) return;
            if (runEndTMs > _latestClockTMs) _latestClockTMs = runEndTMs;

            _pipeline.FlushRunEnd(_latestClockTMs);
            RefreshCacheAndNotify(_pipeline.GetRankings());
        }

        public IReadOnlyList<SolenoidRankingRecord> GetLatestRankings()
        {
            return _initialized ? _pipeline.GetRankings() : Array.Empty<SolenoidRankingRecord>();
        }

        public bool TryGetSolenoidStatus(int solenoidId, out SolenoidRankingRecord record)
        {
            return _statusById.TryGetValue(solenoidId, out record);
        }

        private void Update()
        {
            if (!_initialized) return;

            int drained = 0;
            bool hadInput = false;

            while (drained < maxRecordsPerFrame && _eventQueue.TryDequeue(out RawEvent evt))
            {
                _pipeline.SubmitEvent(evt);
                if (evt.TMs > _latestClockTMs) _latestClockTMs = evt.TMs;
                drained++;
                hadInput = true;
            }

            while (drained < maxRecordsPerFrame && _decisionQueue.TryDequeue(out RawDecision dec))
            {
                _pipeline.SubmitDecision(dec);
                if (dec.TMs > _latestClockTMs) _latestClockTMs = dec.TMs;
                drained++;
                hadInput = true;
            }

            while (drained < maxRecordsPerFrame && _sensorHitQueue.TryDequeue(out RawSensorHit hit))
            {
                _pipeline.SubmitSensorHit(hit);
                if (hit.TMs > _latestClockTMs) _latestClockTMs = hit.TMs;
                drained++;
                hadInput = true;
            }

            if (hadInput)
            {
                int ticks = _pipeline.AdvanceTo(_latestClockTMs);
                if (ticks > 0)
                {
                    RefreshCacheAndNotify(_pipeline.GetRankings());
                }
            }
        }

        private void RefreshCacheAndNotify(IReadOnlyList<SolenoidRankingRecord> rankings)
        {
            for (int i = 0; i < rankings.Count; i++)
            {
                _statusById[rankings[i].SolenoidId] = rankings[i];
            }
            OnRankingsUpdated?.Invoke(rankings);
        }

        private void OnDestroy()
        {
            if (Instance == this) Instance = null;
            _pipeline?.Dispose();
            _pipeline = null;
            _initialized = false;
        }
    }
}
