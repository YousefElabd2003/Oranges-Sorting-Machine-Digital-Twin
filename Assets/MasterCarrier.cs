using UnityEngine;

[RequireComponent(typeof(Rigidbody))]
public class MasterCarrierMover : MonoBehaviour
{
    [Header("Conveyor Settings")]
    public float beltSpeed = 0.45f;
    public float cupPitchMeters = 0.12f; // Set to 0.12f for 120mm pitch cups, or 0.0762f for 3-inch pitch
    public Vector3 localMoveDirection = Vector3.right; // +X along the lane

    private Rigidbody rb;
    private Vector3 startLocalPos;
    private float cycleOffset = 0f;

    void Start()
    {
        rb = GetComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.interpolation = RigidbodyInterpolation.Interpolate; // Smooths motion between FixedUpdate ticks
        startLocalPos = transform.localPosition;
    }

    void FixedUpdate()
    {
        float step = beltSpeed * Time.fixedDeltaTime;
        cycleOffset += step;
        Vector3 dir = localMoveDirection.normalized;

        if (cycleOffset >= cupPitchMeters)
        {
            // Teleport back cleanly by 1 pitch without Physics.SyncTransforms()
            cycleOffset -= cupPitchMeters;
            Vector3 snapTarget = GetWorldTarget(dir * cycleOffset);
            rb.position = snapTarget;
            return;
        }

        rb.MovePosition(GetWorldTarget(dir * cycleOffset));
    }

    private Vector3 GetWorldTarget(Vector3 localOffset)
    {
        Vector3 localPos = startLocalPos + localOffset;
        return transform.parent != null
            ? transform.parent.TransformPoint(localPos)
            : localPos;
    }
}
