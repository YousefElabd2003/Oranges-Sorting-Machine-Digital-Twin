using UnityEngine;

public class LaneCameraTrigger : MonoBehaviour
{
    [Tooltip("0 for Lane 1, 1 for Lane 2, ..., 5 for Lane 6")]
    [Range(0, 5)]
    public int laneIndex = 0;

    [Tooltip("Drag the parent Scanner object here")]
    public MultiLaneCameraRecorder recorder;

    private void OnTriggerEnter(Collider other)
    {
        if (other.attachedRigidbody != null && recorder != null)
        {
            recorder.CaptureFrame(laneIndex, other.transform.position);
        }
    }
}
