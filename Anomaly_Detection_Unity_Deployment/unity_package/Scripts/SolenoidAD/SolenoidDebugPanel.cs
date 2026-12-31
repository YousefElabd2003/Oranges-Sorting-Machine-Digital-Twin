using System.Collections.Generic;
using SolenoidAnomalyCore.Models;
using UnityEngine;

namespace SolenoidAnomalyUnity
{
    /// <summary>
    /// Minimal on-screen IMGUI debug panel for Unity Editor / standalone builds.
    /// Lists currently flagged solenoids (CRITICAL / WARNING), operational load outliers,
    /// missed-ejection rates, scores, and human-readable flag reasons without requiring UI Toolkit assets.
    /// </summary>
    public sealed class SolenoidDebugPanel : MonoBehaviour
    {
        [SerializeField] private bool showPanel = true;
        [SerializeField] private KeyCode toggleKey = KeyCode.F8;
        [SerializeField] private Rect panelRect = new Rect(16, 16, 560, 380);
        [SerializeField] private int maxRowsToShow = 12;

        private Vector2 _scrollPos;
        private IReadOnlyList<SolenoidRankingRecord> _rankings;

        private void OnEnable()
        {
            if (SolenoidAnomalyService.Instance != null)
            {
                SolenoidAnomalyService.Instance.OnRankingsUpdated += HandleUpdated;
                _rankings = SolenoidAnomalyService.Instance.GetLatestRankings();
            }
        }

        private void OnDisable()
        {
            if (SolenoidAnomalyService.Instance != null)
            {
                SolenoidAnomalyService.Instance.OnRankingsUpdated -= HandleUpdated;
            }
        }

        private void HandleUpdated(IReadOnlyList<SolenoidRankingRecord> rankings)
        {
            _rankings = rankings;
        }

        private void Update()
        {
            if (Input.GetKeyDown(toggleKey))
            {
                showPanel = !showPanel;
            }
        }

        private void OnGUI()
        {
            if (!showPanel) return;

            GUILayout.BeginArea(panelRect, "Solenoid Anomaly Detection (Offline ONNX)", GUI.skin.window);

            if (_rankings == null || _rankings.Count == 0)
            {
                GUILayout.Label("Waiting for pipeline initialization...");
                GUILayout.EndArea();
                return;
            }

            int crit = 0, warn = 0, norm = 0, insuff = 0, opOutliers = 0;
            for (int i = 0; i < _rankings.Count; i++)
            {
                switch (_rankings[i].CurrentAnomalyStatus)
                {
                    case SolenoidStatus.CRITICAL: crit++; break;
                    case SolenoidStatus.WARNING: warn++; break;
                    case SolenoidStatus.NORMAL: norm++; break;
                    default: insuff++; break;
                }
                if (_rankings[i].OperationalAnomalyFlag) opOutliers++;
            }

            GUILayout.Label(
                $"CRITICAL: {crit}   WARNING: {warn}   NORMAL: {norm}   INSUFFICIENT_DATA: {insuff}   |   Op. Outliers: {opOutliers}");
            GUILayout.Space(6);

            _scrollPos = GUILayout.BeginScrollView(_scrollPos);
            int shown = 0;
            for (int i = 0; i < _rankings.Count && shown < maxRowsToShow; i++)
            {
                SolenoidRankingRecord r = _rankings[i];
                if (r.CurrentAnomalyStatus == SolenoidStatus.NORMAL && !r.OperationalAnomalyFlag && shown >= 5)
                {
                    continue;
                }

                string rateStr = r.MissedEjectionRate.HasValue ? $"{r.MissedEjectionRate.Value * 100.0:F2}%" : "N/A";
                string scoreStr = r.AnomalyScore.HasValue ? $"{r.AnomalyScore.Value:F3}" : "N/A";
                string opTag = r.OperationalAnomalyFlag ? " [OP_LOAD]" : string.Empty;

                GUILayout.BeginVertical("box");
                GUILayout.Label(
                    $"#{r.Rank} S{r.SolenoidId:000} (L{r.Lane}/O{r.Outlet:00}) — {r.CurrentAnomalyStatus}{opTag} | " +
                    $"Miss: {r.ObservedMissCount}/{r.CompletedObsCount} ({rateStr}) | Score: {scoreStr}");
                GUILayout.Label($"Reason: {r.FlagReason}");
                GUILayout.EndVertical();
                shown++;
            }
            GUILayout.EndScrollView();

            GUILayout.EndArea();
        }
    }
}
