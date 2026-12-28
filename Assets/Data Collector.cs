using System.IO;
using UnityEngine;

public class MultiLaneCameraRecorder : MonoBehaviour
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
    public int rawCropSize = 192;
    public int outputImageSize = 64;

    private Texture2D fullFrame;
    private Texture2D rawPatch;
    private Texture2D resizedOutput;
    private string outputFolder;
    private int frameCounter = 0;

    void Start()
    {
        int w = lanes[0].renderTexture.width;
        int h = lanes[0].renderTexture.height;

        fullFrame = new Texture2D(w, h, TextureFormat.RGB24, false);
        rawPatch = new Texture2D(rawCropSize, rawCropSize, TextureFormat.RGB24, false);
        resizedOutput = new Texture2D(outputImageSize, outputImageSize, TextureFormat.RGB24, false);

        outputFolder = Path.Combine(Application.dataPath, "../SixLaneRawCaptures");
        Directory.CreateDirectory(outputFolder);

        for (int i = 0; i < lanes.Length; i++)
        {
            if (lanes[i].camera != null && lanes[i].renderTexture != null)
                lanes[i].camera.targetTexture = lanes[i].renderTexture;
        }

        Debug.Log($"[Camera Recorder] Saving raw unlabeled camera crops to: {outputFolder}");
    }

    public void CaptureFrame(int laneIndex, Vector3 worldPos)
    {
        if (laneIndex < 0 || laneIndex >= lanes.Length) return;
        LaneCameraRig rig = lanes[laneIndex];
        if (rig.camera == null || rig.renderTexture == null) return;

        rig.camera.Render();

        Vector3 vp = rig.camera.WorldToViewportPoint(worldPos);
        int centerX = Mathf.RoundToInt(vp.x * rig.renderTexture.width);
        int centerY = Mathf.RoundToInt(vp.y * rig.renderTexture.height);

        int half = rawCropSize / 2;
        int startX = Mathf.Clamp(centerX - half, 0, rig.renderTexture.width - rawCropSize);
        int startY = Mathf.Clamp(centerY - half, 0, rig.renderTexture.height - rawCropSize);

        RenderTexture.active = rig.renderTexture;
        fullFrame.ReadPixels(new Rect(0, 0, rig.renderTexture.width, rig.renderTexture.height), 0, 0);
        fullFrame.Apply();
        RenderTexture.active = null;

        rawPatch.SetPixels(fullFrame.GetPixels(startX, startY, rawCropSize, rawCropSize));
        rawPatch.Apply();

        RenderTexture rtSmall = RenderTexture.GetTemporary(outputImageSize, outputImageSize, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        Graphics.Blit(rawPatch, rtSmall);
        RenderTexture.active = rtSmall;
        resizedOutput.ReadPixels(new Rect(0, 0, outputImageSize, outputImageSize), 0, 0);
        resizedOutput.Apply();
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rtSmall);

        string fileName = $"L{laneIndex + 1}_frame_{frameCounter++:D6}.png";
        File.WriteAllBytes(Path.Combine(outputFolder, fileName), resizedOutput.EncodeToPNG());
    }
}
