using System.Collections;
using UnityEngine;

public class MultiLaneSphereSpawner : MonoBehaviour
{
    [Header("Spawn Setup")]
    [Tooltip("Prefab with a SphereCollider and non-kinematic Rigidbody.")]
    public GameObject spherePrefab;

    [Tooltip("Place 6 empty GameObjects at the start of each lane.")]
    public Transform[] laneSpawnPoints;

    [Header("Timing & Variation")]
    public float spawnInterval = 1.5f;
    public bool spawnAllLanesAtOnce = false;
    public bool randomizeInterval = true;
    public Vector2 intervalRange = new Vector2(0.8f, 2.0f);

    [Header("Size Variation (Optional)")]
    public bool randomizeScale = true;
    public Vector2 scaleRange = new Vector2(0.85f, 1.15f);

    [Header("Cleanup")]
    [Tooltip("Automatically destroy spawned spheres after X seconds (0 = never).")]
    public float autoDestroyAfter = 15f;

    private int currentLaneIndex = 0;

    void Start()
    {
        if (spherePrefab == null || laneSpawnPoints == null || laneSpawnPoints.Length == 0)
        {
            Debug.LogWarning("Assign the Sphere Prefab and all 6 Lane Spawn Points in the Inspector.");
            return;
        }

        StartCoroutine(SpawnRoutine());
    }

    IEnumerator SpawnRoutine()
    {
        while (true)
        {
            if (spawnAllLanesAtOnce)
            {
                for (int i = 0; i < laneSpawnPoints.Length; i++)
                {
                    SpawnAtLane(i);
                }
            }
            else
            {
                // Pick a random lane or cycle sequentially
                int lane = Random.Range(0, laneSpawnPoints.Length);
                SpawnAtLane(lane);
                currentLaneIndex = (currentLaneIndex + 1) % laneSpawnPoints.Length;
            }

            float waitTime = randomizeInterval
                ? Random.Range(intervalRange.x, intervalRange.y)
                : spawnInterval;

            yield return new WaitForSeconds(waitTime);
        }
    }

    void SpawnAtLane(int index)
    {
        Transform point = laneSpawnPoints[index];
        if (point == null) return;

        GameObject sphere = Instantiate(spherePrefab, point.position, point.rotation);

        if (randomizeScale)
        {
            float scale = Random.Range(scaleRange.x, scaleRange.y);
            sphere.transform.localScale *= scale;
        }

        if (autoDestroyAfter > 0f)
        {
            Destroy(sphere, autoDestroyAfter);
        }
    }
}
