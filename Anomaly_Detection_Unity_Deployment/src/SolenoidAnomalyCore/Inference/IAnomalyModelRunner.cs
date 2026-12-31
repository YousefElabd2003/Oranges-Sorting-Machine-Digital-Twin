using System;

namespace SolenoidAnomalyCore.Inference
{
    /// <summary>
    /// Runtime-agnostic inference interface for scoring scaled `[batchSize, nFeatures]` solenoid vectors.
    /// Higher returned score ALWAYS means more anomalous (`-decision_function(X)`).
    /// </summary>
    public interface IAnomalyModelRunner : IDisposable
    {
        int FeatureCount { get; }

        /// <summary>
        /// Score `batchSize` already-imputed, already-scaled feature rows stored in row-major `scaledBatch`.
        /// </summary>
        double[] ScoreBatch(float[] scaledBatch, int batchSize);
    }
}
