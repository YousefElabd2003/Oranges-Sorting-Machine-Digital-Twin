using UnityEngine;

public class GradedFruitTag : MonoBehaviour
{
    public int laneNumber;          // 1 to 6
    public string visualGrade;      // Export_HueUnder45, Export_Hue45Plus, Local, Reject
    public float measuredDiameterMm;
    public int targetOutlet;        // 1 to 24 (matching 4h-Scenairo)
    public bool isFinalized;        // True once all 3 rolling views are combined
}
