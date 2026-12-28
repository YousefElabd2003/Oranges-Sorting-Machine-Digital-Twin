using UnityEngine;

[RequireComponent(typeof(Rigidbody), typeof(BoxCollider))]
public class FeederConveyor : MonoBehaviour
{
    [Header("Feeder Belt Settings")]
    [Tooltip("Linear speed of the feeder belt in meters per second.")]
    public float beltSpeed = 1.5f;

    [Tooltip("Local axis pointing toward the singulator lanes (e.g., Vector3.forward or Vector3.right).")]
    public Vector3 localMoveDirection = Vector3.forward;

    [Tooltip("Controls how fast the oranges spin forward (1.0 = matches belt surface speed).")]
    public float forwardRollFactor = 1.0f;

    [Header("Optional Belt Texture Scroll")]
    public MeshRenderer beltRenderer;
    public float textureScrollSpeed = 0.5f;

    private Rigidbody rb;
    private Material beltMaterial;
    private Vector2 uvOffset;

    private void Awake()
    {
        rb = GetComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.useGravity = false;

        if (beltRenderer != null)
        {
            beltMaterial = beltRenderer.material;
        }
    }

    private void OnCollisionStay(Collision collision)
    {
        Rigidbody fruitRb = collision.rigidbody;
        if (fruitRb == null || fruitRb.isKinematic) return;

        // 1. World direction along the feeder belt
        Vector3 worldDir = transform.TransformDirection(localMoveDirection).normalized;

        // 2. Move fruit horizontally at exact beltSpeed while keeping gravity (Y velocity) intact
        Vector3 currentVel = fruitRb.linearVelocity;
        Vector3 targetHorizontal = worldDir * beltSpeed;
        fruitRb.linearVelocity = new Vector3(targetHorizontal.x, currentVel.y, targetHorizontal.z);

        // 3. Spin fruit forward around the horizontal axis perpendicular to travel
        Vector3 forwardRollAxis = Vector3.Cross(Vector3.up, worldDir);
        float radius = collision.collider.bounds.extents.y;

        if (radius > 0.001f)
        {
            // Angular speed (rad/s) = linear speed / radius
            float targetAngularSpeed = (beltSpeed / radius) * forwardRollFactor;
            fruitRb.angularVelocity = forwardRollAxis * targetAngularSpeed;
        }
    }

    private void Update()
    {
        if (beltMaterial != null)
        {
            uvOffset.y += beltSpeed * textureScrollSpeed * Time.deltaTime;
            beltMaterial.mainTextureOffset = uvOffset;
        }
    }
}
