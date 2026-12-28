using UnityEngine;

[ExecuteAlways]
[RequireComponent(typeof(MeshFilter), typeof(MeshRenderer))]
public class CurvedArchBanner : MonoBehaviour
{
    [Header("Curve Dimensions (Match Your Arch)")]
    [Tooltip("Radius of the curve (adjust to sit 0.01 units above your white Arch)")]
    public float radius = 2.6f;

    [Tooltip("How many degrees around the top peak of the arch the logo wraps")]
    [Range(15f, 150f)]
    public float arcAngleDegrees = 65f;

    [Tooltip("Width of the banner along the arch depth")]
    public float bannerDepth = 1.1f;

    [Range(8, 64)]
    public int segments = 32;

    void OnEnable()
    {
        BuildCurvedBanner();
    }

    void OnValidate()
    {
        BuildCurvedBanner();
    }

    public void BuildCurvedBanner()
    {
        Mesh mesh = new Mesh { name = "CurvedArchBannerMesh" };

        int vertCount = (segments + 1) * 2;
        Vector3[] vertices = new Vector3[vertCount];
        Vector2[] uvs = new Vector2[vertCount];
        int[] triangles = new int[segments * 6];

        float halfAngleRad = (arcAngleDegrees * 0.5f) * Mathf.Deg2Rad;
        float halfDepth = bannerDepth * 0.5f;

        for (int i = 0; i <= segments; i++)
        {
            float t = (float)i / segments; // 0 (left) to 1 (right)
            float angle = Mathf.Lerp(-halfAngleRad, halfAngleRad, t);

            float x = Mathf.Sin(angle) * radius;
            float y = Mathf.Cos(angle) * radius;

            // Front and back vertices along the top curve
            vertices[i * 2] = new Vector3(x, y, -halfDepth);
            vertices[i * 2 + 1] = new Vector3(x, y, halfDepth);

            // Clean 0..1 UVs so "FRUITFUL SOLUTIONS" reads left-to-right across the curve
            uvs[i * 2] = new Vector2(t, 0f);
            uvs[i * 2 + 1] = new Vector2(t, 1f);

            if (i < segments)
            {
                int baseIdx = i * 2;
                int triIdx = i * 6;

                triangles[triIdx] = baseIdx;
                triangles[triIdx + 1] = baseIdx + 1;
                triangles[triIdx + 2] = baseIdx + 2;

                triangles[triIdx + 3] = baseIdx + 2;
                triangles[triIdx + 4] = baseIdx + 1;
                triangles[triIdx + 5] = baseIdx + 3;
            }
        }

        mesh.vertices = vertices;
        mesh.uv = uvs;
        mesh.triangles = triangles;
        mesh.RecalculateNormals();

        GetComponent<MeshFilter>().sharedMesh = mesh;
    }
}
