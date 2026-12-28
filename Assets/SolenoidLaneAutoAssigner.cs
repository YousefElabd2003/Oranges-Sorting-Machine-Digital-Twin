using System.Text.RegularExpressions;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

[ExecuteAlways]
public class SolenoidLaneAutoAssigner : MonoBehaviour
{
    [Header("Batch Overrides for All Solenoids")]
    public float overrideHitForce = 3.5f;

    void OnEnable()
    {
        AssignAll();
    }

    [ContextMenu("Assign All Solenoids Now")]
    public void AssignAll()
    {
        soleniod[] allSolenoids = GetComponentsInChildren<soleniod>(true);
        int assignedCount = 0;

        foreach (soleniod sol in allSolenoids)
        {
            string targetName = sol.gameObject.name;
            Match match = Regex.Match(targetName, @"L(\d+)S(\d+)", RegexOptions.IgnoreCase);

            if (!match.Success && sol.transform.parent != null)
            {
                match = Regex.Match(sol.transform.parent.name, @"L(\d+)S(\d+)", RegexOptions.IgnoreCase);
            }

            if (match.Success &&
                int.TryParse(match.Groups[1].Value, out int laneNum) &&
                int.TryParse(match.Groups[2].Value, out int outletNum))
            {
                sol.assignedLane = laneNum;
                sol.assignedOutlet = outletNum;
                sol.requireAiGrade = true;
                sol.hitForce = overrideHitForce;
                assignedCount++;

#if UNITY_EDITOR
                if (!Application.isPlaying)
                {
                    EditorUtility.SetDirty(sol);
                }
#endif
            }
        }

        Debug.Log($"[Solenoid Auto-Assign] Updated {assignedCount}/{allSolenoids.Length} solenoids (Hit Force = {overrideHitForce}) under '{gameObject.name}'.");
    }
}
