using System.Collections.Generic;
using SolenoidAnomalyCore.Models;
using UnityEngine;

namespace SolenoidAnomalyUnity
{
    /// <summary>
    /// Attaches to a 3D solenoid GameObject in the Unity Digital Twin scene.
    /// Maps the object to a canonical solenoid ID (1..144) or (lane, outlet) pair,
    /// dynamically updates its color via <see cref="MaterialPropertyBlock"/> (zero material leaks),
    /// and exposes the latest anomaly metrics and human-readable flag reason.
    /// </summary>
    [RequireComponent(typeof(Renderer))]
    public sealed class SolenoidVisualBinding : MonoBehaviour
    {
        [Header("Solenoid Identity")]
        [Tooltip("If true, solenoidId is computed as (lane - 1) * 24 + outlet.")]
        [SerializeField] private bool useLaneAndOutlet = false;
        [Range(1, 144)] [SerializeField] private int solenoidId = 1;
        [Range(1, 6)] [SerializeField] private int lane = 1;
        [Range(1, 24)] [SerializeField] private int outlet = 1;

        [Header("Shader Color Property")]
        [SerializeField] private string colorPropertyName = "_BaseColor";
        [SerializeField] private string fallbackColorPropertyName = "_Color";

        [Header("Status Colors (Consistent Project Palette)")]
        [SerializeField] private Color normalColor = new Color(0.051f, 0.580f, 0.533f, 1f);            // #0D9488
        [SerializeField] private Color warningColor = new Color(0.851f, 0.467f, 0.024f, 1f);           // #D97706
        [SerializeField] private Color criticalColor = new Color(0.863f, 0.149f, 0.149f, 1f);          // #DC2626
        [SerializeField] private Color insufficientDataColor = new Color(0.580f, 0.639f, 0.722f, 1f);  // #94A3B8

        private Renderer _renderer;
        private MaterialPropertyBlock _propBlock;
        private int _colorPropId;
        private SolenoidRankingRecord _latest;

        public int SolenoidId => useLaneAndOutlet ? ((lane - 1) * 24 + outlet) : solenoidId;
        public SolenoidRankingRecord LatestStatus => _latest;
        public string LatestFlagReason => _latest?.FlagReason ?? "No data received yet";

        private void Awake()
        {
            _renderer = GetComponent<Renderer>();
            _propBlock = new MaterialPropertyBlock();

            if (_renderer.sharedMaterial != null && _renderer.sharedMaterial.HasProperty(colorPropertyName))
            {
                _colorPropId = Shader.PropertyToID(colorPropertyName);
            }
            else
            {
                _colorPropId = Shader.PropertyToID(fallbackColorPropertyName);
            }

            ApplyColor(insufficientDataColor);
        }

        private void OnEnable()
        {
            if (SolenoidAnomalyService.Instance != null)
            {
                SolenoidAnomalyService.Instance.OnRankingsUpdated += HandleRankingsUpdated;
                if (SolenoidAnomalyService.Instance.TryGetSolenoidStatus(SolenoidId, out var existing))
                {
                    ApplyRecord(existing);
                }
            }
        }

        private void OnDisable()
        {
            if (SolenoidAnomalyService.Instance != null)
            {
                SolenoidAnomalyService.Instance.OnRankingsUpdated -= HandleRankingsUpdated;
            }
        }

        private void HandleRankingsUpdated(IReadOnlyList<SolenoidRankingRecord> rankings)
        {
            int targetId = SolenoidId;
            for (int i = 0; i < rankings.Count; i++)
            {
                if (rankings[i].SolenoidId == targetId)
                {
                    ApplyRecord(rankings[i]);
                    return;
                }
            }
        }

        private void ApplyRecord(SolenoidRankingRecord record)
        {
            _latest = record;
            Color c = record.CurrentAnomalyStatus switch
            {
                SolenoidStatus.CRITICAL => criticalColor,
                SolenoidStatus.WARNING => warningColor,
                SolenoidStatus.NORMAL => normalColor,
                _ => insufficientDataColor
            };
            ApplyColor(c);
        }

        private void ApplyColor(Color color)
        {
            if (_renderer == null) return;
            _renderer.GetPropertyBlock(_propBlock);
            _propBlock.SetColor(_colorPropId, color);
            _renderer.SetPropertyBlock(_propBlock);
        }
    }
}
