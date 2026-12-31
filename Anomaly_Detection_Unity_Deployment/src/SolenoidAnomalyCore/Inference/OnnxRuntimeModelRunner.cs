using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SolenoidAnomalyCore.Config;

namespace SolenoidAnomalyCore.Inference
{
    /// <summary>
    /// Offline ONNX Runtime C# runner supporting `ai.onnx.ml` (`TreeEnsembleRegressor`)
    /// exported from the existing trained IsolationForest without any Python backend.
    /// </summary>
    public sealed class OnnxRuntimeModelRunner : IAnomalyModelRunner
    {
        private readonly InferenceSession _session;
        private readonly string _inputName;
        private readonly string _scoreOutputName;
        private readonly string _scoreTransform;
        private readonly double _sklearnOffset;
        private readonly int _featureCount;
        private readonly string[] _outputNames;
        private bool _disposed;

        public int FeatureCount => _featureCount;

        public OnnxRuntimeModelRunner(string onnxModelPath, DeploymentConfig config)
        {
            if (!File.Exists(onnxModelPath))
            {
                throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}", onnxModelPath);
            }

            var opts = new SessionOptions
            {
                IntraOpNumThreads = 1,
                InterOpNumThreads = 1,
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
            };
            _session = new InferenceSession(onnxModelPath, opts);
            _inputName = string.IsNullOrEmpty(config.IsolationForest.OnnxInputName)
                ? _session.InputMetadata.Keys.First()
                : config.IsolationForest.OnnxInputName;
            _scoreOutputName = string.IsNullOrEmpty(config.IsolationForest.OnnxScoreOutputName)
                ? _session.OutputMetadata.Keys.Last()
                : config.IsolationForest.OnnxScoreOutputName;
            _scoreTransform = config.IsolationForest.ScoreTransform ?? "negate_scores";
            _sklearnOffset = config.IsolationForest.SklearnOffset;
            _featureCount = config.Preprocessing.PeerFeatures.Count;
            _outputNames = new[] { _scoreOutputName };
        }

        public double[] ScoreBatch(float[] scaledBatch, int batchSize)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(OnnxRuntimeModelRunner));
            if (batchSize <= 0) return Array.Empty<double>();
            if (scaledBatch.Length != batchSize * _featureCount)
            {
                throw new ArgumentException($"Expected {batchSize * _featureCount} floats, got {scaledBatch.Length}.");
            }

            var tensor = new DenseTensor<float>(scaledBatch, new[] { batchSize, _featureCount });
            var inputs = new List<NamedOnnxValue>(1)
            {
                NamedOnnxValue.CreateFromTensor(_inputName, tensor)
            };

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs, _outputNames);
            var outTensor = results[0].AsTensor<float>();
            var scores = new double[batchSize];
            int idx = 0;
            bool addOffset = string.Equals(_scoreTransform, "negate_scores_plus_offset", StringComparison.OrdinalIgnoreCase);

            foreach (float raw in outTensor)
            {
                if (idx >= batchSize) break;
                double val = raw;
                scores[idx++] = addOffset ? -(val - _sklearnOffset) : -val;
            }
            return scores;
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                _session.Dispose();
                _disposed = true;
            }
        }
    }
}
