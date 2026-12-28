using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using UnityEngine;

public class CameraFrustumScanner : MonoBehaviour
{
    [System.Serializable]
    public class LaneCameraRig
    {
        public string laneName = "Lane_1";
        public Camera camera;
        public RenderTexture renderTexture;
    }

    [Header("6-Lane Camera Hardware")]
    public LaneCameraRig[] lanes = new LaneCameraRig[6];

    [Header("Framing (Calibrated for 5.7x Spheres)")]
    public int rawCropSize = 320;
    public int outputImageSize = 64;

    [Header("Multi-View Capture (3 Photos Per Orange)")]
    [Range(1, 3)]
    public int photosPerOrange = 3;

    [Header("Simulation Speed (Set 0.5 for Slow-Mo, 1.0 for Normal)")]
    [Range(0.2f, 5f)]
    public float captureTimeScale = 0.5f;

    [Header("Visual Verification")]
    public bool logEveryScan = true;
    public bool saveImagesToDisk = true;

    private Texture2D fullFrame;
    private Texture2D rawPatch;
    private Texture2D resizedOutput;
    private string outputFolder;
    private int frameCounter = 0;

    // Tracks bitmask of which zones (bit 0, 1, 2) have been captured for each fruit ID
    private Dictionary<int, int> fruitZoneMask = new Dictionary<int, int>();
    private Dictionary<int, string> fruitShortLabel = new Dictionary<int, string>();
    private int nextFruitNumber = 1;
    private bool[] laneRenderedThisStep = new bool[6];

    // Stores recent capture positions so we can draw colored dots in Scene view where each photo fired
    private struct ScanMarker
    {
        public Vector3 pos;
        public int viewIdx;
        public float expireTime;
    }
    private List<ScanMarker> recentMarkers = new List<ScanMarker>();

    void Start()
    {
        if (lanes == null || lanes.Length == 0 || lanes[0].renderTexture == null)
        {
            Debug.LogError("[Scanner] Assign all 6 Lane Cameras and RT1..RT6 in the Inspector!");
            enabled = false;
            return;
        }

        Time.timeScale = captureTimeScale;

        int w = lanes[0].renderTexture.width;
        int h = lanes[0].renderTexture.height;

        fullFrame = new Texture2D(w, h, TextureFormat.RGB24, false);
        rawPatch = new Texture2D(rawCropSize, rawCropSize, TextureFormat.RGB24, false);
        resizedOutput = new Texture2D(outputImageSize, outputImageSize, TextureFormat.RGB24, false);

        outputFolder = Path.Combine(Application.dataPath, "../SixLaneRawCaptures");
        if (saveImagesToDisk)
            Directory.CreateDirectory(outputFolder);

        for (int i = 0; i < lanes.Length; i++)
        {
            if (lanes[i].camera != null && lanes[i].renderTexture != null)
            {
                lanes[i].camera.targetTexture = lanes[i].renderTexture;
                lanes[i].camera.enabled = false;
            }
        }

        Debug.Log($"[Scanner Verification] Started at {captureTimeScale}x speed | Target: {photosPerOrange} scans per orange.");
    }

    void FixedUpdate()
    {
        OrangeAttributes[] fruits = FindObjectsByType<OrangeAttributes>(FindObjectsSortMode.None);

        for (int i = 0; i < laneRenderedThisStep.Length; i++)
            laneRenderedThisStep[i] = false;

        int targetMask = (1 << photosPerOrange) - 1;

        foreach (OrangeAttributes fruit in fruits)
        {
            if (fruit == null) continue;
            int id = fruit.gameObject.GetInstanceID();

            if (!fruitShortLabel.ContainsKey(id))
            {
                fruitShortLabel[id] = $"Fruit #{nextFruitNumber++}";
            }

            fruitZoneMask.TryGetValue(id, out int mask);
            if (mask == targetMask) continue;

            Vector3 worldPos = fruit.transform.position;

            for (int laneIdx = 0; laneIdx < lanes.Length; laneIdx++)
            {
                LaneCameraRig rig = lanes[laneIdx];
                if (rig.camera == null || rig.renderTexture == null) continue;

                Vector3 vp = rig.camera.WorldToViewportPoint(worldPos);

                if (vp.z > 0f &&
                    vp.x >= 0.05f && vp.x <= 0.95f &&
                    vp.y >= 0.05f && vp.y <= 0.95f)
                {
                    float normalizedProgress = Mathf.InverseLerp(0.05f, 0.95f, vp.x);
                    int zoneIdx = Mathf.Clamp(Mathf.FloorToInt(normalizedProgress * photosPerOrange), 0, photosPerOrange - 1);

                    int zoneBit = 1 << zoneIdx;
                    if ((mask & zoneBit) == 0)
                    {
                        int newMask = mask | zoneBit;
                        fruitZoneMask[id] = newMask;

                        int countSoFar = CountBits(newMask);
                        if (logEveryScan)
                        {
                            string status = (countSoFar == photosPerOrange) ? "COMPLETE (3/3)" : $"{countSoFar}/{photosPerOrange}";
                            Debug.Log($"[Scan] Lane {laneIdx + 1} | {fruitShortLabel[id]} -> View {zoneIdx + 1} captured ({status})");
                        }

                        // Record visual marker in Scene view for 1.5 seconds
                        recentMarkers.Add(new ScanMarker
                        {
                            pos = worldPos + Vector3.up * 0.25f,
                            viewIdx = zoneIdx,
                            expireTime = Time.unscaledTime + 1.5f
                        });

                        if (saveImagesToDisk)
                        {
                            CaptureCenteredCrop(laneIdx, zoneIdx, rig, vp);
                        }
                    }
                    break;
                }
            }
        }
    }

    private void CaptureCenteredCrop(int laneIdx, int viewIdx, LaneCameraRig rig, Vector3 vp)
    {
        if (!laneRenderedThisStep[laneIdx])
        {
            rig.camera.Render();
            RenderTexture.active = rig.renderTexture;
            fullFrame.ReadPixels(new Rect(0, 0, rig.renderTexture.width, rig.renderTexture.height), 0, 0);
            fullFrame.Apply();
            RenderTexture.active = null;
            laneRenderedThisStep[laneIdx] = true;
        }

        int centerX = Mathf.RoundToInt(vp.x * rig.renderTexture.width);
        int centerY = Mathf.RoundToInt(vp.y * rig.renderTexture.height);

        int half = rawCropSize / 2;
        int startX = Mathf.Clamp(centerX - half, 0, rig.renderTexture.width - rawCropSize);
        int startY = Mathf.Clamp(centerY - half, 0, rig.renderTexture.height - rawCropSize);

        rawPatch.SetPixels(fullFrame.GetPixels(startX, startY, rawCropSize, rawCropSize));
        rawPatch.Apply();

        RenderTexture rtSmall = RenderTexture.GetTemporary(outputImageSize, outputImageSize, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        Graphics.Blit(rawPatch, rtSmall);
        RenderTexture.active = rtSmall;
        resizedOutput.ReadPixels(new Rect(0, 0, outputImageSize, outputImageSize), 0, 0);
        resizedOutput.Apply();
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rtSmall);

        byte[] pngBytes = resizedOutput.EncodeToPNG();
        string fullPath = Path.Combine(outputFolder, $"L{laneIdx + 1}_v{viewIdx + 1}_{frameCounter++:D6}.png");
        Task.Run(() => File.WriteAllBytes(fullPath, pngBytes));
    }

    // Draws the 3 scan zones and live colored flash spheres in the Unity Scene View
    void OnDrawGizmos()
    {
        if (lanes == null) return;

        for (int i = 0; i < lanes.Length; i++)
        {
            Camera cam = lanes[i].camera;
            if (cam == null) continue;

            // Project the 3 zone boundaries onto the belt height (y = 0)
            Plane beltPlane = new Plane(Vector3.up, Vector3.zero);
            float[] splits = { 0.05f, 0.35f, 0.65f, 0.95f };
            Color[] zoneColors = { Color.cyan, Color.yellow, Color.green };

            for (int z = 0; z < 3; z++)
            {
                Gizmos.color = zoneColors[z];
                Vector3 p1 = RaycastToBelt(cam, new Vector3(splits[z], 0.5f, 0f), beltPlane);
                Vector3 p2 = RaycastToBelt(cam, new Vector3(splits[z + 1], 0.5f, 0f), beltPlane);
                Gizmos.DrawLine(p1, p2);
                Gizmos.DrawWireSphere((p1 + p2) * 0.5f, 0.04f);
            }
        }

        // Draw flash markers where photos just triggered
        Color[] markerColors = { Color.cyan, Color.yellow, Color.green };
        for (int i = recentMarkers.Count - 1; i >= 0; i--)
        {
            if (Time.unscaledTime > recentMarkers[i].expireTime)
            {
                recentMarkers.RemoveAt(i);
                continue;
            }
            Gizmos.color = markerColors[Mathf.Clamp(recentMarkers[i].viewIdx, 0, 2)];
            Gizmos.DrawSphere(recentMarkers[i].pos, 0.08f);
        }
    }

    private Vector3 RaycastToBelt(Camera cam, Vector3 vp, Plane plane)
    {
        Ray r = cam.ViewportPointToRay(vp);
        return plane.Raycast(r, out float dist) ? r.GetPoint(dist) : cam.transform.position;
    }

    private int CountBits(int n)
    {
        int c = 0;
        while (n != 0) { c += n & 1; n >>= 1; }
        return c;
    }

    void OnDestroy()
    {
        Time.timeScale = 1f;

        if (fruitZoneMask.Count > 0)
        {
            int full3 = 0, partial = 0;
            int targetMask = (1 << photosPerOrange) - 1;
            foreach (var kv in fruitZoneMask)
            {
                if (kv.Value == targetMask) full3++;
                else partial++;
            }
            Debug.Log($"[Scanner Summary] Total fruits seen: {fruitZoneMask.Count} | Complete (3/3 scans): {full3} | Partial (<3 scans): {partial}");
        }
    }
}
