using System.Collections.Generic;
using UnityEngine;
using Unity.InferenceEngine;


public class SixLaneSentisGrader : MonoBehaviour
{
    [System.Serializable]
    public class LaneCameraRig
    {
        public string laneName = "Lane_1";
        public Camera camera;
        public RenderTexture renderTexture;
    }

    [Header("AI Model")]
    [Tooltip("Drag your six_lane_grader.onnx file here")]
    public ModelAsset modelAsset;

    [Header("6-Lane Camera Hardware")]
    public LaneCameraRig[] lanes = new LaneCameraRig[6];

    [Header("Framing & Sizing Calibration")]
    [Tooltip("Must match CameraFrustumScanner (320 for 1024x1024 RT)")]
    public int rawCropSize = 320;
    private const int MODEL_SIZE = 64;

    [Tooltip("Calibrates pixel radius in the 64x64 crop to real-world mm")]
    public float mmPerPixel = 2.95f;

    [Header("Multi-View Inference")]
    [Range(1, 3)]
    public int viewsPerOrange = 3;
    public bool logFinalDecisions = true;

    // Exact alphabetical class order exported by Colab ImageFolder:
    // 0: Export_Hue45Plus, 1: Export_HueUnder45, 2: Local, 3: Reject
    private readonly string[] classNames = new string[]
    {
        "Export_Hue45Plus",
        "Export_HueUnder45",
        "Local",
        "Reject"
    };

    private class FruitInspectionState
    {
        public int zoneMask = 0;
        public int laneIndex = 0;
        public int worstGradePriority = 0; // 0=Export, 1=Local, 2=Reject
        public int bestExportClass = 1;    // 0=Export_Hue45Plus, 1=Export_HueUnder45
        public List<float> radiusSamples = new List<float>(3);
    }

    private Worker worker;
    private Texture2D fullFrame;
    private Texture2D rawPatch;
    private Texture2D cropTex;
    private float[] tensorBuffer;
    private TensorShape inputShape;

    private Dictionary<int, FruitInspectionState> activeInspections = new Dictionary<int, FruitInspectionState>();
    private bool[] laneRenderedThisStep = new bool[6];

    // Load-balancing toggles for duplicate outlets (13, 14, 24)
    private bool toggleOutlet13 = false;
    private bool toggleOutlet14 = false;
    private bool toggleOutlet24 = false;

    void Start()
    {
        if (modelAsset == null || lanes == null || lanes.Length == 0 || lanes[0].renderTexture == null)
        {
            Debug.LogError("[6-Lane Sentis] Assign ModelAsset, all 6 Lane Cameras, and RT1..RT6!");
            enabled = false;
            return;
        }

        Model runtimeModel = ModelLoader.Load(modelAsset);
        worker = new Worker(runtimeModel, BackendType.GPUCompute);

        int w = lanes[0].renderTexture.width;
        int h = lanes[0].renderTexture.height;

        fullFrame = new Texture2D(w, h, TextureFormat.RGB24, false);
        rawPatch = new Texture2D(rawCropSize, rawCropSize, TextureFormat.RGB24, false);
        cropTex = new Texture2D(MODEL_SIZE, MODEL_SIZE, TextureFormat.RGB24, false);

        inputShape = new TensorShape(1, 3, MODEL_SIZE, MODEL_SIZE);
        tensorBuffer = new float[1 * 3 * MODEL_SIZE * MODEL_SIZE];

        for (int i = 0; i < lanes.Length; i++)
        {
            if (lanes[i].camera != null && lanes[i].renderTexture != null)
            {
                lanes[i].camera.targetTexture = lanes[i].renderTexture;
                lanes[i].camera.enabled = false;
            }
        }

        Debug.Log("[6-Lane Sentis] Live multi-view AI grader initialized and ready!");
    }
    void FixedUpdate()
    {
        OrangeAttributes[] fruits = FindObjectsByType<OrangeAttributes>(FindObjectsSortMode.None);

        for (int i = 0; i < laneRenderedThisStep.Length; i++)
            laneRenderedThisStep[i] = false;

        int targetMask = (1 << viewsPerOrange) - 1;

        foreach (OrangeAttributes fruit in fruits)
        {
            if (fruit == null) continue;
            int id = fruit.gameObject.GetInstanceID();

            if (!activeInspections.TryGetValue(id, out FruitInspectionState state))
            {
                state = new FruitInspectionState();
                activeInspections[id] = state;
            }

            if (state.zoneMask == targetMask) continue;

            Vector3 worldPos = fruit.transform.position;

            for (int laneIdx = 0; laneIdx < lanes.Length; laneIdx++)
            {
                LaneCameraRig rig = lanes[laneIdx];
                if (rig.camera == null || rig.renderTexture == null) continue;

                Vector3 vp = rig.camera.WorldToViewportPoint(worldPos);

                // Anti-clamping viewport window [0.18 .. 0.82] ensures full circle capture on all 3 views
                if (vp.z > 0f &&
                    vp.x >= 0.18f && vp.x <= 0.82f &&
                    vp.y >= 0.10f && vp.y <= 0.90f)
                {
                    float progress = Mathf.InverseLerp(0.18f, 0.82f, vp.x);
                    int zoneIdx = Mathf.Clamp(Mathf.FloorToInt(progress * viewsPerOrange), 0, viewsPerOrange - 1);
                    int zoneBit = 1 << zoneIdx;

                    if ((state.zoneMask & zoneBit) == 0)
                    {
                        state.zoneMask |= zoneBit;
                        state.laneIndex = laneIdx;

                        InspectSingleView(laneIdx, rig, vp, state);

                        if (state.zoneMask == targetMask)
                        {
                            FinalizeFruitDecision(fruit.gameObject, state);
                        }
                    }
                    break;
                }
            }
        }
    }

    private void InspectSingleView(int laneIdx, LaneCameraRig rig, Vector3 vp, FruitInspectionState state)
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

        RenderTexture rt64 = RenderTexture.GetTemporary(MODEL_SIZE, MODEL_SIZE, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        Graphics.Blit(rawPatch, rt64);
        RenderTexture.active = rt64;
        cropTex.ReadPixels(new Rect(0, 0, MODEL_SIZE, MODEL_SIZE), 0, 0);
        cropTex.Apply();
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt64);

        // Isolate fruit circle (masking out conveyor rollers just like Colab) & measure pixel radius
        Color32[] pixels32 = cropTex.GetPixels32();
        float measuredRadiusPx = IsolateFruitAndFillTensor(pixels32);
        state.radiusSamples.Add(measuredRadiusPx);

        // Run Sentis ONNX inference
        using (Tensor<float> inputTensor = new Tensor<float>(inputShape, tensorBuffer))
        {
            worker.Schedule(inputTensor);
            Tensor<float> outputTensor = worker.PeekOutput() as Tensor<float>;
            float[] scores = outputTensor.DownloadToArray();

            int predIdx = 0;
            float best = scores[0];
            for (int i = 1; i < scores.Length; i++)
            {
                if (scores[i] > best)
                {
                    best = scores[i];
                    predIdx = i;
                }
            }

            // Worst-case pooling across the 3 rolling views:
            // Reject (3) overrides Local (2), which overrides Export (0 or 1)
            if (predIdx == 3)
            {
                state.worstGradePriority = 2; // Reject
            }
            else if (predIdx == 2 && state.worstGradePriority < 2)
            {
                state.worstGradePriority = 1; // Local
            }
            else if ((predIdx == 0 || predIdx == 1) && state.worstGradePriority == 0)
            {
                state.bestExportClass = predIdx;
            }
        }
    }
    private float IsolateFruitAndFillTensor(Color32[] pixels32)
    {
        float sumX = 0f, sumY = 0f;
        int count = 0;
        int minX = MODEL_SIZE, maxX = 0, minY = MODEL_SIZE, maxY = 0;
        int darkCount = 0;

        for (int y = 0; y < MODEL_SIZE; y++)
        {
            int srcRow = (MODEL_SIZE - 1 - y) * MODEL_SIZE; // Top-left origin
            for (int x = 0; x < MODEL_SIZE; x++)
            {
                Color32 c = pixels32[srcRow + x];
                Color.RGBToHSV(c, out _, out float s, out float v);

                if (v < 0.22f) darkCount++;

                if (s >= 0.36f && v > 0.10f)
                {
                    sumX += x;
                    sumY += y;
                    count++;
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                }
            }
        }

        bool isFullBlackRot = (darkCount / (float)(MODEL_SIZE * MODEL_SIZE)) >= 0.22f;
        float cx = MODEL_SIZE * 0.5f;
        float cy = MODEL_SIZE * 0.5f;
        float radius = 20f;

        if (!isFullBlackRot && count >= 60)
        {
            cx = sumX / count;
            cy = sumY / count;
            float rx = (maxX - minX) * 0.5f;
            float ry = (maxY - minY) * 0.5f;
            radius = Mathf.Max(rx, ry, 9f);
        }

        // Fill NCHW tensorBuffer, masking conveyor pixels outside the fruit circle to neutral gray (115/255)
        int channelStride = MODEL_SIZE * MODEL_SIZE;
        float keepRadiusSq = Mathf.Pow(Mathf.Max(radius - 1f, 8f), 2f);
        const float grayNorm = 115f / 255f;

        for (int y = 0; y < MODEL_SIZE; y++)
        {
            int srcRow = (MODEL_SIZE - 1 - y) * MODEL_SIZE;
            int dstRow = y * MODEL_SIZE;
            float dy = y - cy;

            for (int x = 0; x < MODEL_SIZE; x++)
            {
                int idx = dstRow + x;
                float dx = x - cx;

                if (isFullBlackRot || (dx * dx + dy * dy) <= keepRadiusSq)
                {
                    Color32 c = pixels32[srcRow + x];
                    tensorBuffer[idx] = c.r / 255f;
                    tensorBuffer[channelStride + idx] = c.g / 255f;
                    tensorBuffer[2 * channelStride + idx] = c.b / 255f;
                }
                else
                {
                    tensorBuffer[idx] = grayNorm;
                    tensorBuffer[channelStride + idx] = grayNorm;
                    tensorBuffer[2 * channelStride + idx] = grayNorm;
                }
            }
        }

        return radius;
    }
    private void FinalizeFruitDecision(GameObject fruitObj, FruitInspectionState state)
    {
        float avgRadiusPx = 0f;
        for (int i = 0; i < state.radiusSamples.Count; i++)
            avgRadiusPx += state.radiusSamples[i];
        avgRadiusPx /= Mathf.Max(state.radiusSamples.Count, 1);

        float diameterMm = (avgRadiusPx * 2f) * mmPerPixel;

        int finalClassIdx = (state.worstGradePriority == 2) ? 3 :
                            (state.worstGradePriority == 1) ? 2 : state.bestExportClass;

        string gradeName = classNames[finalClassIdx];
        int targetOutlet = Compute4hScenarioOutlet(finalClassIdx, diameterMm);

        GradedFruitTag tag = fruitObj.GetComponent<GradedFruitTag>();
        if (tag == null) tag = fruitObj.AddComponent<GradedFruitTag>();

        tag.laneNumber = state.laneIndex + 1;
        tag.visualGrade = gradeName;
        tag.measuredDiameterMm = diameterMm;
        tag.targetOutlet = targetOutlet;
        tag.isFinalized = true;

        fruitObj.name = $"L{tag.laneNumber}_{gradeName}_{diameterMm:F0}mm_Out{targetOutlet}";

        if (logFinalDecisions)
        {
            Debug.Log($"[AI Decision] Lane {tag.laneNumber} | Grade: {gradeName} | Diam: {diameterMm:F1} mm -> Outlet #{targetOutlet}");
        }
    }

    private int Compute4hScenarioOutlet(int classIdx, float diamMm)
    {
        // 1. Reject (class 3) or out-of-bounds diameter (<52.0 mm or >=90.0 mm) -> Alternate Outlets 23 & 24
        if (classIdx == 3 || diamMm < 52.0f || diamMm >= 90.0f)
        {
            toggleOutlet24 = !toggleOutlet24;
            return toggleOutlet24 ? 24 : 23;
        }

        // 2. Determine 6 Diameter Brackets
        int sizeIdx = 0; // 0=Small, 1=Med-Small, 2=Medium, 3=Med-Large, 4=Large, 5=Extra Large
        if (diamMm < 58.0f) sizeIdx = 0;
        else if (diamMm < 64.0f) sizeIdx = 1;
        else if (diamMm < 70.0f) sizeIdx = 2;
        else if (diamMm < 76.0f) sizeIdx = 3;
        else if (diamMm < 82.0f) sizeIdx = 4;
        else sizeIdx = 5;

        // 3. Local (class 2) -> Outlets 15..20
        if (classIdx == 2)
        {
            return 15 + sizeIdx;
        }

        // 4. Export_HueUnder45 (class 1) -> Outlets 1, 3, 5, 7, 9, 11 + Duplicate Outlets 13 & 14
        if (classIdx == 1)
        {
            if (sizeIdx == 2) // Medium -> alternate Outlet 5 & Outlet 14
            {
                toggleOutlet14 = !toggleOutlet14;
                return toggleOutlet14 ? 14 : 5;
            }
            if (sizeIdx == 3) // Med-Large -> alternate Outlet 7 & Outlet 13
            {
                toggleOutlet13 = !toggleOutlet13;
                return toggleOutlet13 ? 13 : 7;
            }
            return 1 + (sizeIdx * 2); // 1, 3, 9, 11
        }

        // 5. Export_Hue45Plus (class 0) -> Outlets 2, 4, 6, 8, 10, 12
        return 2 + (sizeIdx * 2);
    }

    void OnDestroy()
    {
        worker?.Dispose();
    }
}
