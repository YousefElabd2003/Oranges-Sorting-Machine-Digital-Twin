using System;
using System.Collections.Generic;
using SolenoidAnomalyCore.Models;

namespace SolenoidAnomalyCore.Preprocessing
{
    public enum StreamRecordKind
    {
        Event = 0,
        Decision = 1,
        SensorHit = 2
    }

    public readonly struct StreamEnvelope : IComparable<StreamEnvelope>
    {
        public long TMs { get; }
        public StreamRecordKind Kind { get; }
        public long Id { get; }
        public RawEvent Event { get; }
        public RawDecision Decision { get; }
        public RawSensorHit SensorHit { get; }

        public StreamEnvelope(RawEvent evt)
        {
            TMs = evt.TMs;
            Kind = StreamRecordKind.Event;
            Id = evt.Id;
            Event = evt;
            Decision = default;
            SensorHit = default;
        }

        public StreamEnvelope(RawDecision dec)
        {
            TMs = dec.TMs;
            Kind = StreamRecordKind.Decision;
            Id = dec.Id;
            Event = default;
            Decision = dec;
            SensorHit = default;
        }

        public StreamEnvelope(RawSensorHit hit)
        {
            TMs = hit.TMs;
            Kind = StreamRecordKind.SensorHit;
            Id = hit.Id;
            Event = default;
            Decision = default;
            SensorHit = hit;
        }

        public int CompareTo(StreamEnvelope other)
        {
            int c = TMs.CompareTo(other.TMs);
            if (c != 0) return c;
            c = ((int)Kind).CompareTo((int)other.Kind);
            if (c != 0) return c;
            return Id.CompareTo(other.Id);
        }
    }

    /// <summary>
    /// Explicit event-time reorder buffer implementing deduplication, deterministic
    /// `(t_ms, kind_priority, id)` ordering (`Event &lt; Decision &lt; SensorHit`), and
    /// configurable maximum-lateness watermark `W_event = max_seen_t_ms - max_lateness_ms`.
    /// </summary>
    public sealed class EventTimeReorderBuffer
    {
        private readonly long _maxLatenessMs;
        private readonly HashSet<long> _seenEventIds = new HashSet<long>();
        private readonly HashSet<long> _seenDecisionIds = new HashSet<long>();
        private readonly HashSet<long> _seenHitIds = new HashSet<long>();
        private readonly SortedSet<StreamEnvelope> _buffer = new SortedSet<StreamEnvelope>();

        private long _maxSeenTMs = long.MinValue;
        private long _watermarkTMs = long.MinValue;

        public long MaxLatenessMs => _maxLatenessMs;
        public long WatermarkTMs => _watermarkTMs;
        public long MaxSeenTMs => _maxSeenTMs;
        public int BufferedCount => _buffer.Count;
        public long DuplicateDroppedCount { get; private set; }
        public long LateRecordCount { get; private set; }

        public EventTimeReorderBuffer(long maxLatenessMs)
        {
            if (maxLatenessMs < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(maxLatenessMs), "maxLatenessMs must be >= 0.");
            }
            _maxLatenessMs = maxLatenessMs;
        }

        public bool TryEnqueue(RawEvent evt)
        {
            if (!_seenEventIds.Add(evt.Id))
            {
                DuplicateDroppedCount++;
                return false;
            }
            return EnqueueInternal(new StreamEnvelope(evt));
        }

        public bool TryEnqueue(RawDecision dec)
        {
            if (!_seenDecisionIds.Add(dec.Id))
            {
                DuplicateDroppedCount++;
                return false;
            }
            return EnqueueInternal(new StreamEnvelope(dec));
        }

        public bool TryEnqueue(RawSensorHit hit)
        {
            if (!_seenHitIds.Add(hit.Id))
            {
                DuplicateDroppedCount++;
                return false;
            }
            return EnqueueInternal(new StreamEnvelope(hit));
        }

        private bool EnqueueInternal(StreamEnvelope env)
        {
            if (_watermarkTMs != long.MinValue && env.TMs < _watermarkTMs)
            {
                LateRecordCount++;
            }
            if (env.TMs > _maxSeenTMs)
            {
                _maxSeenTMs = env.TMs;
                long nextWm = _maxSeenTMs - _maxLatenessMs;
                if (nextWm > _watermarkTMs)
                {
                    _watermarkTMs = nextWm;
                }
            }
            _buffer.Add(env);
            return true;
        }

        public void AdvanceClock(long clockTMs)
        {
            if (clockTMs > _maxSeenTMs)
            {
                _maxSeenTMs = clockTMs;
                long nextWm = _maxSeenTMs - _maxLatenessMs;
                if (nextWm > _watermarkTMs)
                {
                    _watermarkTMs = nextWm;
                }
            }
        }

        /// <summary>
        /// Drain all records with `t_ms &lt;= WatermarkTMs` in deterministic `(t_ms, kind, id)` order.
        /// </summary>
        public List<StreamEnvelope> DrainReady()
        {
            var ready = new List<StreamEnvelope>();
            if (_watermarkTMs == long.MinValue)
            {
                return ready;
            }
            while (_buffer.Count > 0)
            {
                StreamEnvelope min = _buffer.Min;
                if (min.TMs > _watermarkTMs)
                {
                    break;
                }
                _buffer.Remove(min);
                ready.Add(min);
            }
            return ready;
        }

        /// <summary>
        /// Flush all remaining buffered records (e.g., on run end / shutdown).
        /// </summary>
        public List<StreamEnvelope> FlushAll()
        {
            var all = new List<StreamEnvelope>(_buffer.Count);
            foreach (StreamEnvelope env in _buffer)
            {
                all.Add(env);
            }
            _buffer.Clear();
            if (_maxSeenTMs > _watermarkTMs)
            {
                _watermarkTMs = _maxSeenTMs;
            }
            return all;
        }
    }
}
