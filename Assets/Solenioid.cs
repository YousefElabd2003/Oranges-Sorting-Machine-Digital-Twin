using System.Collections;
using UnityEngine;

public class soleniod : MonoBehaviour
{
    [Header("AI Sorting Outlet Assignment")]
    [Tooltip("Which lane (1 to 6) this solenoid belongs to")]
    [Range(1, 6)]
    public int assignedLane = 1;

    [Tooltip("Which outlet (1 to 24) this solenoid represents")]
    [Range(1, 24)]
    public int assignedOutlet = 1;

    [Tooltip("If true, only fires when the fruit's GradedFruitTag matches assignedLane and assignedOutlet")]
    public bool requireAiGrade = true;

    [Header("Sensor Filter")]
    [Tooltip("Set your orange sphere's Tag here so rollers don't trigger the solenoid")]
    public string fruitTag = "Fruit";

    [Header("Plunger Movement")]
    public Transform plungerTransform;
    public Vector3 moveAxis = new Vector3(-1f, 0f, 0f);
    public float strokeDistance = 0.05f;
    public float extendSpeed = 12.0f;
    public float returnSpeed = 5.0f;
    public float holdTime = 0.06f;

    [Header("Instant Sphere Hit (Physics Impulse)")]
    [Tooltip("Local direction to launch the orange (Up + Sideways toward outlet)")]
    public Vector3 hitDirection = new Vector3(0f, 1.2f, 1f);
    public float hitForce = 3.5f;
    public bool resetSidewaysVelocity = true;

    private Vector3 retractedLocalPos;
    private bool isFiring = false;

    private void Start()
    {
        if (plungerTransform == null)
        {
            Transform child = transform.Find("Solenoid_Plunger");
            if (child == null && transform.parent != null)
                child = transform.parent.Find("Solenoid_Plunger");

            plungerTransform = child != null ? child : transform;
        }

        retractedLocalPos = plungerTransform.localPosition;
    }

    private void OnTriggerEnter(Collider other)
    {
        // 1. Ignore moving rollers/conveyor parts; only react to the fruit sphere
        if (!string.IsNullOrEmpty(fruitTag) && !other.CompareTag(fruitTag))
            return;

        // 2. Check AI decision from GradedFruitTag (must match both Lane and Outlet)
        if (requireAiGrade)
        {
            GradedFruitTag tag = other.GetComponentInParent<GradedFruitTag>();
            if (tag == null || !tag.isFinalized || tag.laneNumber != assignedLane || tag.targetOutlet != assignedOutlet)
                return;

            // Mark as diverted so downstream solenoids don't double-hit this fruit
            tag.targetOutlet = -1;
        }

        HitSphere(other.attachedRigidbody);

        if (!isFiring && plungerTransform != null)
            StartCoroutine(FirePlungerRoutine());
    }

    private void HitSphere(Rigidbody sphereRb)
    {
        if (sphereRb == null) return;

        if (resetSidewaysVelocity)
            sphereRb.linearVelocity = new Vector3(0f, sphereRb.linearVelocity.y, 0f);

        Vector3 worldHitDir = transform.TransformDirection(hitDirection.normalized);
        sphereRb.AddForce(worldHitDir * hitForce, ForceMode.Impulse);
    }

    private IEnumerator FirePlungerRoutine()
    {
        isFiring = true;
        Vector3 extendedLocalPos = retractedLocalPos + moveAxis.normalized * strokeDistance;

        // Snap upward instantly
        while (Vector3.Distance(plungerTransform.localPosition, extendedLocalPos) > 0.001f)
        {
            plungerTransform.localPosition = Vector3.MoveTowards(
                plungerTransform.localPosition,
                extendedLocalPos,
                extendSpeed * Time.deltaTime
            );
            yield return null;
        }

        // Brief hold at top of stroke
        yield return new WaitForSeconds(holdTime);

        // Spring-return retract
        while (Vector3.Distance(plungerTransform.localPosition, retractedLocalPos) > 0.001f)
        {
            plungerTransform.localPosition = Vector3.MoveTowards(
                plungerTransform.localPosition,
                retractedLocalPos,
                returnSpeed * Time.deltaTime
            );
            yield return null;
        }

        plungerTransform.localPosition = retractedLocalPos;
        isFiring = false;
    }
}
