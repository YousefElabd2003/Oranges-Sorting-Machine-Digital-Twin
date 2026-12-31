using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace SolenoidAnomalyCore.Config
{
    public sealed class DeploymentConfig
    {
        [JsonPropertyName("pipeline_version")] public string PipelineVersion { get; set; } = "solenoid_ad_v3.0";
        [JsonPropertyName("random_state")] public int RandomState { get; set; } = 42;
        [JsonPropertyName("machine")] public MachineSection Machine { get; set; } = new MachineSection();
        [JsonPropertyName("streaming")] public StreamingSection Streaming { get; set; } = new StreamingSection();
        [JsonPropertyName("gating")] public GatingSection Gating { get; set; } = new GatingSection();
        [JsonPropertyName("preprocessing")] public PreprocessingSection Preprocessing { get; set; } = new PreprocessingSection();
        [JsonPropertyName("rule_based")] public RuleBasedSection RuleBased { get; set; } = new RuleBasedSection();
        [JsonPropertyName("cusum")] public CusumSection Cusum { get; set; } = new CusumSection();
        [JsonPropertyName("isolation_forest")] public IsolationForestSection IsolationForest { get; set; } = new IsolationForestSection();
        [JsonPropertyName("fusion_and_persistence")] public FusionPersistenceSection FusionAndPersistence { get; set; } = new FusionPersistenceSection();
        [JsonPropertyName("recovery")] public RecoverySection Recovery { get; set; } = new RecoverySection();

        public static DeploymentConfig LoadFromFile(string path)
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException($"Deployment config not found: {path}", path);
            }
            string json = File.ReadAllText(path);
            var cfg = JsonSerializer.Deserialize<DeploymentConfig>(json);
            if (cfg == null)
            {
                throw new InvalidOperationException($"Failed to deserialize deployment config: {path}");
            }
            return cfg;
        }
    }

    public sealed class MachineSection
    {
        [JsonPropertyName("n_lanes")] public int NLanes { get; set; } = 6;
        [JsonPropertyName("outlets_per_lane")] public int OutletsPerLane { get; set; } = 24;
        [JsonPropertyName("total_solenoids")] public int TotalSolenoids { get; set; } = 144;
        [JsonPropertyName("cup_index_min")] public int CupIndexMin { get; set; } = 1;
        [JsonPropertyName("cup_index_max")] public int CupIndexMax { get; set; } = 2047;
        [JsonPropertyName("nominal_belt_speed_cps")] public double NominalBeltSpeedCps { get; set; } = 8.0;
        [JsonPropertyName("decision_offset_cups")] public int DecisionOffsetCups { get; set; } = 4;
        [JsonPropertyName("lane_end_sensor_offset_cups")] public int LaneEndSensorOffsetCups { get; set; } = 110;
        [JsonPropertyName("expected_decision_to_sensor_cups")] public double ExpectedDecisionToSensorCups { get; set; } = 106.0;
        [JsonPropertyName("distance_tolerance_cups")] public double DistanceToleranceCups { get; set; } = 4.0;
        [JsonPropertyName("pruning_safety_margin_cups")] public double PruningSafetyMarginCups { get; set; } = 10.0;
    }

    public sealed class StreamingSection
    {
        [JsonPropertyName("default_max_lateness_ms")] public long DefaultMaxLatenessMs { get; set; } = 2000;
        [JsonPropertyName("update_step_s")] public int UpdateStepS { get; set; } = 10;
        [JsonPropertyName("window_short_s")] public int WindowShortS { get; set; } = 60;
        [JsonPropertyName("window_primary_s")] public int WindowPrimaryS { get; set; } = 300;
        [JsonPropertyName("window_long_s")] public int WindowLongS { get; set; } = 900;
        [JsonPropertyName("reference_period_s")] public double ReferencePeriodS { get; set; } = 3600.0;
    }

    public sealed class GatingSection
    {
        [JsonPropertyName("min_obs_1m")] public int MinObs1m { get; set; } = 5;
        [JsonPropertyName("min_obs_5m")] public int MinObs5m { get; set; } = 20;
        [JsonPropertyName("min_obs_15m")] public int MinObs15m { get; set; } = 40;
        [JsonPropertyName("min_total_obs")] public int MinTotalObs { get; set; } = 50;
        [JsonPropertyName("min_history_bins")] public int MinHistoryBins { get; set; } = 2;
        [JsonPropertyName("min_mad_floor")] public double MinMadFloor { get; set; } = 0.005;
        [JsonPropertyName("mad_p_floor")] public double MadPFloor { get; set; } = 0.005;
        [JsonPropertyName("operational_freq_z_thresh")] public double OperationalFreqZThresh { get; set; } = 4.0;
    }

    public sealed class PreprocessingSection
    {
        [JsonPropertyName("peer_features")] public List<string> PeerFeatures { get; set; } = new List<string>();
        [JsonPropertyName("medians")] public List<double> Medians { get; set; } = new List<double>();
        [JsonPropertyName("scaler_center")] public List<double> ScalerCenter { get; set; } = new List<double>();
        [JsonPropertyName("scaler_scale")] public List<double> ScalerScale { get; set; } = new List<double>();
        [JsonPropertyName("single_pass_in_csharp")] public bool SinglePassInCSharp { get; set; } = true;
    }

    public sealed class RuleBasedSection
    {
        [JsonPropertyName("warn_rate")] public double WarnRate { get; set; } = 0.05;
        [JsonPropertyName("warn_wilson_lb")] public double WarnWilsonLb { get; set; } = 0.02;
        [JsonPropertyName("crit_rate")] public double CritRate { get; set; } = 0.20;
        [JsonPropertyName("crit_wilson_lb")] public double CritWilsonLb { get; set; } = 0.10;
    }

    public sealed class CusumSection
    {
        [JsonPropertyName("fleet_mu_prior")] public double FleetMuPrior { get; set; } = 0.01;
        [JsonPropertyName("mu_floor")] public double MuFloor { get; set; } = 0.01;
        [JsonPropertyName("self_baseline_max_mu")] public double SelfBaselineMaxMu { get; set; } = 0.05;
        [JsonPropertyName("slack_k")] public double SlackK { get; set; } = 0.03;
        [JsonPropertyName("warn_h")] public double WarnH { get; set; } = 5.0;
        [JsonPropertyName("crit_h")] public double CritH { get; set; } = 10.0;
        [JsonPropertyName("cap")] public double Cap { get; set; } = 25.0;
    }

    public sealed class IsolationForestSection
    {
        [JsonPropertyName("onnx_model_file")] public string OnnxModelFile { get; set; } = "if_solenoid.onnx";
        [JsonPropertyName("onnx_input_name")] public string OnnxInputName { get; set; } = "float_input";
        [JsonPropertyName("onnx_score_output_name")] public string OnnxScoreOutputName { get; set; } = "scores";
        [JsonPropertyName("sklearn_offset")] public double SklearnOffset { get; set; } = -0.5;
        [JsonPropertyName("score_transform")] public string ScoreTransform { get; set; } = "negate_scores";
        [JsonPropertyName("thresholds")] public ThresholdTriplet Thresholds { get; set; } = new ThresholdTriplet();
    }

    public sealed class ThresholdTriplet
    {
        [JsonPropertyName("base")] public double Base { get; set; }
        [JsonPropertyName("warn")] public double Warn { get; set; }
        [JsonPropertyName("crit")] public double Crit { get; set; }
    }

    public sealed class FusionPersistenceSection
    {
        [JsonPropertyName("weight_rule")] public double WeightRule { get; set; } = 1.0 / 3.0;
        [JsonPropertyName("weight_cusum")] public double WeightCusum { get; set; } = 1.0 / 3.0;
        [JsonPropertyName("weight_if")] public double WeightIf { get; set; } = 1.0 / 3.0;
        [JsonPropertyName("persist_duration_s")] public double PersistDurationS { get; set; } = 60.0;
        [JsonPropertyName("persist_min_distinct_obs")] public int PersistMinDistinctObs { get; set; } = 15;
        [JsonPropertyName("persist_min_distinct_misses_warn")] public int PersistMinDistinctMissesWarn { get; set; } = 2;
        [JsonPropertyName("persist_min_distinct_misses_crit")] public int PersistMinDistinctMissesCrit { get; set; } = 3;
        [JsonPropertyName("fusion_crit_min_rate_5m")] public double FusionCritMinRate5m { get; set; } = 0.05;
    }

    public sealed class RecoverySection
    {
        [JsonPropertyName("duration_s")] public double DurationS { get; set; } = 180.0;
        [JsonPropertyName("min_distinct_obs")] public int MinDistinctObs { get; set; } = 60;
        [JsonPropertyName("rate_thresh")] public double RateThresh { get; set; } = 0.02;
        [JsonPropertyName("stale_evidence_s")] public double StaleEvidenceS { get; set; } = 180.0;
    }
}
