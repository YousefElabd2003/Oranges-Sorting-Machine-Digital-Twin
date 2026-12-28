using UnityEngine;

public class OrangeAttributes : MonoBehaviour
{
    public float hue = 33f;           // 0..120 (0=red, 33=orange, 58=yellow, 120=green)
    public float blemish = 0.02f;     // 0.0..1.0
    public float diameterMm = 70f;    // 50..92 mm
    public bool hasMouldRot = false;
    public bool hasSkinCracks = false;

    [Header("Scene Scale Calibration")]
    public float sceneScalePerMm = 0.0057f; // 70mm -> 0.4 Unity scale

    public void RandomizeAndApply(MeshRenderer mr, MaterialPropertyBlock block)
    {
        hue = Random.Range(15f, 115f);
        blemish = Mathf.Pow(Random.value, 2.5f);
        diameterMm = Random.Range(50f, 92f);
        hasMouldRot = Random.value < 0.04f;
        hasSkinCracks = Random.value < 0.04f;

        transform.localScale = Vector3.one * (diameterMm * sceneScalePerMm);

        float unityH = Mathf.Lerp(0.04f, 0.33f, Mathf.InverseLerp(0f, 120f, hue));
        Color peelColor = Color.HSVToRGB(unityH, 0.9f, 0.92f);

        mr.GetPropertyBlock(block);
        block.SetColor("_BaseColor", peelColor);
        block.SetFloat("_DefectAmount", hasMouldRot ? 0.95f : blemish);
        block.SetFloat("_Seed", Random.Range(0f, 1000f));
        mr.SetPropertyBlock(block);
    }
}
