using System;
using System.Collections.Generic;
using SolenoidAnomalyCore.Models;

namespace SolenoidAnomalyCore.Preprocessing
{
    /// <summary>
    /// Exact online port of `Preprocessing/machine_state.py`:
    /// - Segments production runs via `run_start` / `run_stop` events (and `decision.run_start`).
    /// - Consolidates simultaneous events at the same `(run_id, t_ms)` in ascending `id` order.
    /// - Computes piecewise-constant cumulative belt position (zero movement when `belt_speed_cps == 0`).
    /// - Initializes `encoder_fault_active` to `null` (unknown) until an explicit event arrives.
    /// </summary>
    public sealed class MachineStateTracker
    {
        private sealed class RunContext
        {
            public int RunId;
            public long RunStartTMs;
            public string? RunStartIso;
            public double? BeltSpeedCps;
            public long? BeltSpeedEventTMs;
            public int? EncoderFaultActive;
            public long? EncoderFaultEventTMs;
            public bool InRun;
            public bool RunStopped;
            public double CumCups;
            public long? PrevTMs;
            public readonly List<MachineStatePoint> Timeline = new List<MachineStatePoint>();
        }

        private readonly Dictionary<int, RunContext> _runs = new Dictionary<int, RunContext>();
        private int _currentRunId = 0;

        public int CurrentRunId => _currentRunId;

        public long? GetRunStartTMs(int runId)
        {
            return _runs.TryGetValue(runId, out var ctx) ? ctx.RunStartTMs : (long?)null;
        }

        public IReadOnlyList<MachineStatePoint> GetTimeline(int runId)
        {
            return _runs.TryGetValue(runId, out var ctx)
                ? (IReadOnlyList<MachineStatePoint>)ctx.Timeline
                : Array.Empty<MachineStatePoint>();
        }

        public int EnsureRunForDecision(string runStartIso, long decisionTMs)
        {
            if (_currentRunId > 0 && _runs.TryGetValue(_currentRunId, out var cur))
            {
                if (string.IsNullOrEmpty(cur.RunStartIso))
                {
                    cur.RunStartIso = runStartIso;
                }
                if (string.Equals(cur.RunStartIso, runStartIso, StringComparison.Ordinal))
                {
                    return _currentRunId;
                }
            }

            // Start a new run if decision.run_start changed without an explicit run_start event
            return StartNewRun(decisionTMs, runStartIso);
        }

        private int StartNewRun(long tMs, string? runStartIso)
        {
            _currentRunId++;
            _runs[_currentRunId] = new RunContext
            {
                RunId = _currentRunId,
                RunStartTMs = tMs,
                RunStartIso = runStartIso,
                InRun = true,
                RunStopped = false
            };
            return _currentRunId;
        }

        /// <summary>
        /// Apply a batch of simultaneous events at identical `t_ms` (already sorted by ascending `id`).
        /// Emits one consolidated `MachineStatePoint` per unique `(run_id, t_ms)`.
        /// </summary>
        public int ApplyEventsAtTimestamp(long tMs, IReadOnlyList<RawEvent> eventsAtSameT)
        {
            bool hasRelevant = false;
            bool hasRunStart = false;
            for (int i = 0; i < eventsAtSameT.Count; i++)
            {
                string k = eventsAtSameT[i].Kind;
                if (k == "run_start" || k == "run_stop" || k == "belt_speed" || k == "encoder_fault")
                {
                    hasRelevant = true;
                    if (k == "run_start") hasRunStart = true;
                }
            }
            if (!hasRelevant)
            {
                return _currentRunId;
            }

            if (hasRunStart || _currentRunId == 0)
            {
                // Start a new run if none exists or previous run stopped
                if (_currentRunId == 0 || (_runs.TryGetValue(_currentRunId, out var prevCtx) && prevCtx.RunStopped))
                {
                    StartNewRun(tMs, null);
                }
            }

            RunContext ctx = _runs[_currentRunId];

            // Advance cumulative belt movement over [prev_t_ms, tMs] using PRIOR belt speed only
            if (ctx.PrevTMs.HasValue && ctx.BeltSpeedCps.HasValue && ctx.BeltSpeedCps.Value > 0.0)
            {
                double dtS = (tMs - ctx.PrevTMs.Value) / 1000.0;
                if (dtS > 0.0)
                {
                    ctx.CumCups += ctx.BeltSpeedCps.Value * dtS;
                }
            }

            for (int i = 0; i < eventsAtSameT.Count; i++)
            {
                RawEvent e = eventsAtSameT[i];
                switch (e.Kind)
                {
                    case "run_start":
                        ctx.InRun = true;
                        ctx.RunStopped = false;
                        break;
                    case "run_stop":
                        ctx.InRun = false;
                        ctx.RunStopped = true;
                        break;
                    case "belt_speed":
                        if (e.Value.HasValue)
                        {
                            ctx.BeltSpeedCps = e.Value.Value;
                            ctx.BeltSpeedEventTMs = tMs;
                        }
                        break;
                    case "encoder_fault":
                        if (e.Value.HasValue)
                        {
                            ctx.EncoderFaultActive = (int)Math.Round(e.Value.Value);
                            ctx.EncoderFaultEventTMs = tMs;
                        }
                        break;
                }
            }

            int? beltStopped;
            string mState;
            if (!ctx.BeltSpeedCps.HasValue)
            {
                beltStopped = null;
                mState = ctx.RunStopped ? "stopped" : "unknown";
            }
            else if (ctx.BeltSpeedCps.Value == 0.0 || ctx.RunStopped)
            {
                beltStopped = 1;
                mState = "stopped";
            }
            else if (ctx.InRun && ctx.BeltSpeedCps.Value > 0.0)
            {
                beltStopped = 0;
                mState = "running";
            }
            else
            {
                beltStopped = 0;
                mState = "unknown";
            }

            var pt = new MachineStatePoint
            {
                RunId = ctx.RunId,
                TMs = tMs,
                BeltSpeedCps = ctx.BeltSpeedCps,
                BeltSpeedEventTMs = ctx.BeltSpeedEventTMs,
                EncoderFaultActive = ctx.EncoderFaultActive,
                EncoderFaultEventTMs = ctx.EncoderFaultEventTMs,
                BeltStopped = beltStopped,
                MachineState = mState,
                EstimatedBeltPositionCups = ctx.CumCups
            };

            if (ctx.Timeline.Count > 0 && ctx.Timeline[ctx.Timeline.Count - 1].TMs == tMs)
            {
                ctx.Timeline[ctx.Timeline.Count - 1] = pt;
            }
            else
            {
                ctx.Timeline.Add(pt);
            }
            ctx.PrevTMs = tMs;
            return ctx.RunId;
        }

        /// <summary>
        /// Causal backward alignment (`direction="backward"`, `allow_exact_matches=True`) matching
        /// `Preprocessing/machine_state.py::align_machine_state_backward`.
        /// </summary>
        public double? EstimateBeltPositionAt(int runId, long tMs)
        {
            if (!_runs.TryGetValue(runId, out var ctx) || ctx.Timeline.Count == 0)
            {
                return null;
            }
            int idx = FindLastIndexAtOrBefore(ctx.Timeline, tMs);
            if (idx < 0)
            {
                return null;
            }
            MachineStatePoint st = ctx.Timeline[idx];
            if (!st.BeltSpeedCps.HasValue)
            {
                return null;
            }
            double dtS = (tMs - st.TMs) / 1000.0;
            double adv = st.BeltSpeedCps.Value > 0.0 && dtS > 0.0 ? st.BeltSpeedCps.Value * dtS : 0.0;
            return st.EstimatedBeltPositionCups + adv;
        }

        /// <summary>
        /// Exact port of `Fault_Labeling/labeling.py::compute_observation_completion_times`:
        /// returns the earliest `t_ms &lt;= upToTMs` at which cumulative belt movement reaches `targetPosCups`,
        /// or `null` if not yet reached by `upToTMs`.
        /// </summary>
        public long? ComputePositionCrossingTimeMs(int runId, double targetPosCups, long minTMs, long upToTMs)
        {
            if (!_runs.TryGetValue(runId, out var ctx) || ctx.Timeline.Count == 0)
            {
                return null;
            }

            double? posAtCutoff = EstimateBeltPositionAt(runId, upToTMs);
            if (!posAtCutoff.HasValue || posAtCutoff.Value < targetPosCups)
            {
                return null;
            }

            var tl = ctx.Timeline;
            int lastIdx = FindLastIndexAtOrBefore(tl, upToTMs);
            if (lastIdx < 0)
            {
                return null;
            }

            // Binary search for first index rIdx in [0..lastIdx] with pos >= targetPosCups (like np.searchsorted side='left')
            int lo = 0;
            int hi = lastIdx + 1;
            while (lo < hi)
            {
                int mid = lo + ((hi - lo) >> 1);
                if (tl[mid].EstimatedBeltPositionCups < targetPosCups)
                    lo = mid + 1;
                else
                    hi = mid;
            }

            int rIdx = lo;
            long tComplete;
            if (rIdx == 0)
            {
                tComplete = tl[0].TMs;
            }
            else if (rIdx <= lastIdx)
            {
                MachineStatePoint left = tl[rIdx - 1];
                if (!left.BeltSpeedCps.HasValue || left.BeltSpeedCps.Value <= 0.0)
                {
                    return null;
                }
                long dtMs = (long)Math.Ceiling(((targetPosCups - left.EstimatedBeltPositionCups) / left.BeltSpeedCps.Value) * 1000.0);
                tComplete = left.TMs + dtMs;
                if (tComplete > tl[rIdx].TMs)
                {
                    tComplete = tl[rIdx].TMs;
                }
            }
            else
            {
                // Crossing occurred after tl[lastIdx].TMs and at or before upToTMs
                MachineStatePoint left = tl[lastIdx];
                if (!left.BeltSpeedCps.HasValue || left.BeltSpeedCps.Value <= 0.0)
                {
                    return null;
                }
                long dtMs = (long)Math.Ceiling(((targetPosCups - left.EstimatedBeltPositionCups) / left.BeltSpeedCps.Value) * 1000.0);
                tComplete = left.TMs + dtMs;
                if (tComplete > upToTMs)
                {
                    return null;
                }
            }

            if (tComplete < minTMs)
            {
                tComplete = minTMs;
            }
            return tComplete <= upToTMs ? tComplete : (long?)null;
        }

        private static int FindLastIndexAtOrBefore(List<MachineStatePoint> tl, long tMs)
        {
            int lo = 0;
            int hi = tl.Count - 1;
            int ans = -1;
            while (lo <= hi)
            {
                int mid = lo + ((hi - lo) >> 1);
                if (tl[mid].TMs <= tMs)
                {
                    ans = mid;
                    lo = mid + 1;
                }
                else
                {
                    hi = mid - 1;
                }
            }
            return ans;
        }
    }
}
