using System;
using System.Collections.Generic;

namespace SolenoidAnomalyCore.Models
{
    public enum SolenoidStatus
    {
        INSUFFICIENT_DATA = 0,
        NORMAL = 1,
        WARNING = 2,
        CRITICAL = 3
    }

    public enum EvidenceState
    {
        INSUFFICIENT = 0,
        FRESH = 1,
        NO_NEW_OBS = 2,
        STALE = 3
    }

    public readonly struct RawEvent
    {
        public long Id { get; }
        public long TMs { get; }
        public string Kind { get; }
        public int? Lane { get; }
        public double? Value { get; }
        public string? Text { get; }

        public RawEvent(long id, long tMs, string kind, int? lane = null, double? value = null, string? text = null)
        {
            Id = id;
            TMs = tMs;
            Kind = kind ?? string.Empty;
            Lane = lane;
            Value = value;
            Text = text;
        }
    }

    public readonly struct RawDecision
    {
        public long Id { get; }
        public long TMs { get; }
        public string RunStart { get; }
        public int Lane { get; }
        public int CupIndex { get; }
        public int Status { get; }
        public int Outlet { get; }
        public int? Solenoid { get; }

        public RawDecision(
            long id,
            long tMs,
            string runStart,
            int lane,
            int cupIndex,
            int status,
            int outlet,
            int? solenoid)
        {
            Id = id;
            TMs = tMs;
            RunStart = runStart ?? string.Empty;
            Lane = lane;
            CupIndex = cupIndex;
            Status = status;
            Outlet = outlet;
            Solenoid = solenoid;
        }
    }

    public readonly struct RawSensorHit
    {
        public long Id { get; }
        public long TMs { get; }
        public int Lane { get; }
        public int CupIndex { get; }

        public RawSensorHit(long id, long tMs, int lane, int cupIndex)
        {
            Id = id;
            TMs = tMs;
            Lane = lane;
            CupIndex = cupIndex;
        }
    }

    public sealed class MachineStatePoint
    {
        public int RunId { get; set; }
        public long TMs { get; set; }
        public double? BeltSpeedCps { get; set; }
        public long? BeltSpeedEventTMs { get; set; }
        public int? EncoderFaultActive { get; set; }
        public long? EncoderFaultEventTMs { get; set; }
        public int? BeltStopped { get; set; }
        public string MachineState { get; set; } = "unknown";
        public double EstimatedBeltPositionCups { get; set; }
    }

    public sealed class SensorHitMatchRecord
    {
        public long SensorHitId { get; set; }
        public long? DecisionId { get; set; }
        public int RunId { get; set; }
        public int Lane { get; set; }
        public int CupIndex { get; set; }
        public long SensorTMs { get; set; }
        public long? DecisionTMs { get; set; }
        public int? Outlet { get; set; }
        public int? Solenoid { get; set; }
        public double? TravelDistanceCups { get; set; }
        public double? DistanceResidualCups { get; set; }
        public int CandidateCount { get; set; }
        public string MatchStatus { get; set; } = string.Empty;
        public string MatchReason { get; set; } = string.Empty;
    }

    public sealed class EjectionOutcomeRecord
    {
        public long DecisionId { get; set; }
        public int RunId { get; set; }
        public long DecisionTMs { get; set; }
        public int Lane { get; set; }
        public int CupIndex { get; set; }
        public int Outlet { get; set; }
        public int SolenoidId { get; set; }
        public double? DecisionBeltPosCups { get; set; }
        public long? MatchedSensorHitId { get; set; }
        public int? EjectionFailureLabel { get; set; } // 0, 1, or null (pending/unknown)
        public string OutcomeStatus { get; set; } = "pending";
        public string OutcomeReason { get; set; } = "in_flight";
        public long? ObservableTMs { get; set; }
        public bool ObservationComplete { get; set; }
        public bool IsSettled { get; set; }
        public bool IsAmbiguous { get; set; }
    }

    public sealed class SolenoidUpdateRecord
    {
        public int RunId { get; set; }
        public long UpdateTMs { get; set; }
        public double ElapsedS { get; set; }
        public string Period { get; set; } = "monitoring";
        public int SolenoidId { get; set; }
        public int Lane { get; set; }
        public int Outlet { get; set; }

        public int RequestCount5m { get; set; }
        public int CompletedObs5m { get; set; }
        public int PendingObs5m { get; set; }
        public int UnknownObs5m { get; set; }
        public int ObservedMiss5m { get; set; }

        public double MissRate1m { get; set; } = double.NaN;
        public double MissRate5m { get; set; } = double.NaN;
        public double MissRate15m { get; set; } = double.NaN;
        public int MaxConsecMisses5m { get; set; }
        public double Trend1mVs15m { get; set; } = double.NaN;
        public double PeerMadZscore5m { get; set; } = double.NaN;
        public double RequestFreqPerMin5m { get; set; }
        public bool OperationalAnomalyFlag { get; set; }

        public int IncCompletedObs { get; set; }
        public int IncObservedMiss { get; set; }
        public bool IsValid5m { get; set; }

        public SolenoidStatus RuleRawStatus { get; set; }
        public double CusumFleetS { get; set; } = double.NaN;
        public double CusumSelfS { get; set; } = double.NaN;
        public SolenoidStatus CusumFleetRawStatus { get; set; }
        public SolenoidStatus CusumSelfRawStatus { get; set; }
        public double IfScore { get; set; } = double.NaN;
        public SolenoidStatus IfRawStatus { get; set; }

        public double CombinedScore { get; set; } = double.NaN;
        public SolenoidStatus CurrentAnomalyStatus { get; set; }
        public EvidenceState EvidenceState { get; set; }
    }

    public sealed class SolenoidRankingRecord
    {
        public int Rank { get; set; }
        public int SolenoidId { get; set; }
        public int Lane { get; set; }
        public int Outlet { get; set; }
        public int RequestCount { get; set; }
        public int CompletedObsCount { get; set; }
        public int PendingObsCount { get; set; }
        public int UnknownObsCount { get; set; }
        public int ObservedMissCount { get; set; }
        public double? MissedEjectionRate { get; set; }
        public double? AnomalyScore { get; set; }
        public SolenoidStatus CurrentAnomalyStatus { get; set; }
        public SolenoidStatus HistoricalMaxSeverity { get; set; }
        public int HistoricalAlarmEpisodes { get; set; }
        public bool RecoveredToNormal { get; set; }
        public EvidenceState CurrentEvidenceState { get; set; }
        public int MaxConsecMisses { get; set; }
        public double? PctValidUpdatesFlagged { get; set; }
        public int OperationalAnomalyUpdates { get; set; }
        public bool OperationalAnomalyFlag { get; set; }
        public SolenoidStatus RulePersistedStatus { get; set; }
        public SolenoidStatus CusumFleetPersistedStatus { get; set; }
        public SolenoidStatus CusumSelfPersistedStatus { get; set; }
        public SolenoidStatus IfPersistedStatus { get; set; }
        public double? IfScore { get; set; }
        public double? CusumFleetMax { get; set; }
        public double? CusumSelfMax { get; set; }
        public long? FirstValid5mTMs { get; set; }
        public long? FirstFlaggedTMs { get; set; }
        public long? LastFlaggedTMs { get; set; }
        public string FlagReason { get; set; } = string.Empty;
    }

    public sealed class TickLatencySample
    {
        public long UpdateTMs { get; set; }
        public int ActiveSolenoidCount { get; set; }
        public double OnnxMs { get; set; }
        public double TotalTickMs { get; set; }
    }
}
