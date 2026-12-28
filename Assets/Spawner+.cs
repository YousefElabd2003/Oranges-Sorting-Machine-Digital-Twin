using System.Collections;
using UnityEngine;

public class NewMonoBehaviourScript3 : MonoBehaviour
{
    [Header("Spawn Setup")]
    public GameObject spherePrefab;
    public Transform[] laneSpawnPoints;

    [Header("Timing & Variation")]
    public float spawnInterval = 1.5f;
    public bool spawnAllLanesAtOnce = false;
    public bool randomizeInterval = true;
    public Vector2 intervalRange = new Vector2(0.8f, 2.0f);

    [Header("Orange Attributes & Visuals")]
    [Tooltip("Applies randomized hue, blemish, diameter_mm, rot, cracks, and matching scale.")]
    public bool randomizeOrangeAttributes = true;

    [Header("Cleanup")]
    public float autoDestroyAfter = 200000f;

    private MaterialPropertyBlock propBlock;
    private int currentLaneIndex = 0;

    private void Start()
    {
        propBlock = new MaterialPropertyBlock();
        StartCoroutine(SpawnLoop());
    }

    private IEnumerator SpawnLoop()
    {
        while (true)
        {
            if (spherePrefab != null && laneSpawnPoints != null && laneSpawnPoints.Length > 0)
            {
                if (spawnAllLanesAtOnce)
                {
                    for (int i = 0; i < laneSpawnPoints.Length; i++)
                    {
                        if (laneSpawnPoints[i] != null)
                            SpawnInLane(laneSpawnPoints[i]);
                    }
                }
                else
                {
                    Transform lane = laneSpawnPoints[currentLaneIndex];
                    if (lane != null)
                        SpawnInLane(lane);

                    currentLaneIndex = (currentLaneIndex + 1) % laneSpawnPoints.Length;
                }
            }

            float waitTime = randomizeInterval
                ? Random.Range(intervalRange.x, intervalRange.y)
                : spawnInterval;

            yield return new WaitForSeconds(waitTime);
        }
    }

    private void SpawnInLane(Transform spawnPoint)
    {
        GameObject obj = Instantiate(spherePrefab, spawnPoint.position, Random.rotation);

        if (randomizeOrangeAttributes)
        {
            ApplyOrangeAttributes(obj);
        }

        if (autoDestroyAfter > 0f)
        {
            Destroy(obj, autoDestroyAfter);
        }
    }

    private void ApplyOrangeAttributes(GameObject sphereObj)
    {
        if (propBlock == null) propBlock = new MaterialPropertyBlock();

        MeshRenderer mr = sphereObj.GetComponent<MeshRenderer>();
        OrangeAttributes attr = sphereObj.GetComponent<OrangeAttributes>();

        if (mr != null && attr != null)
        {
            attr.RandomizeAndApply(mr, propBlock);
        }
        else
        {
            Debug.LogWarning("Spawned sphere is missing MeshRenderer or OrangeAttributes!", sphereObj);
        }
    }
}
