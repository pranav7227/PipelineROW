"""
scripts/analyze_real_indian_plates.py
Executes live Gemini multimodal analysis on real Sentinel-2 satellite imagery
for the two Indian pipeline corridors with a 1-month interval:
1. IOCL Rewari - Ghaseda Section (14.94 km, Haryana): 2023-11-05 vs 2023-12-05
2. IHB Viramgam - Jakhwada Section (6.67 km, Gujarat): 2023-11-18 vs 2023-12-18
"""

import os
import sys
import json
from pathlib import Path
import google.generativeai as genai
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT_GEMINI = ROOT / "outputs" / "phase2" / "gemini"
OUT_GEMINI.mkdir(parents=True, exist_ok=True)

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Set GEMINI_API_KEY before running this script.")
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel(
    "gemini-3.8-flash",
    generation_config={"response_mime_type": "application/json"}
)


def analyze_plate(plate_path: Path, pair_id: str, corridor_name: str, section_len_km: float, state: str):
    print(f"\nProcessing real satellite analysis for: {pair_id}...")
    img = Image.open(plate_path)
    # Thumbnail to fit token budget and optimize latency
    img.thumbnail((1600, 1200))

    prompt = f"""You are a Senior Remote Sensing Scientist analyzing a 1-month interval Sentinel-2 satellite observation plate for Pipeline Right-of-Way (ROW) monitoring in India.

### INDIAN PIPELINE CORRIDOR METADATA:
- Pipeline Corridor: {corridor_name}
- Pipeline Section Length: {section_len_km} km
- State: {state}, India
- Satellite Data: Sentinel-2 L2A (10m GSD, 4 Bands: Blue, Green, Red, Near-Infrared B08)
- Temporal Interval: Exactly 30 days (1-Month Interval)

### VISUAL PANELS PROVIDED:
Top Row (Earlier Month): Natural RGB | False-Colour CIR (Red=NIR) | NDVI Map
Bottom Row (Later Month - 1 Month Gap): Natural RGB | False-Colour CIR (Red=NIR) | NDVI Map

### ANALYTICAL TASKS:
1. Landscape Overview: Describe the agricultural and infrastructure mosaic (field parcels, village settlements, roads, canals).
2. 1-Month Changes: Evaluate what changed between the two dates across visible RGB, CIR, and NDVI.
   - Crucially distinguish normal Rabi winter crop emergence (wheat/mustard greening) from physical ground excavation.
3. Pipeline ROW Integrity:
   - Check for unauthorized brick kilns, deep excavation trenches, new road cuts, or structural encroachments threatening the pipeline corridor.
   - State clear conclusions and uncertainty.

Respond ONLY with valid JSON matching:
{{
  "pair_id": "{pair_id}",
  "corridor": "{corridor_name}",
  "section_length_km": {section_len_km},
  "state": "{state}",
  "satellite_sensor": "Sentinel-2 L2A (10m GSD)",
  "temporal_interval": "1 Month (30 Days)",
  "landscape_overview": "Description of regional agrarian topography and infrastructure",
  "unchanged_regions": [
    "List of permanent features and stable infrastructure"
  ],
  "observed_changes": [
    {{
      "change_id": "CHG-01",
      "category": "agricultural_cycle | seasonal_vegetation | soil_moisture_change | surface_disturbance | infrastructure",
      "approximate_region": "Descriptive region",
      "supporting_visual_evidence": "Specific evidence comparing RGB, CIR, and NDVI across the 1-month gap",
      "possible_explanation": "Agrarian or physical cause (e.g. Rabi crop emergence, tilling)",
      "is_physical_disturbance": false,
      "uncertainty": "Low | Moderate | High"
    }}
  ],
  "pipeline_row_assessment": {{
    "encroachment_detected": false,
    "risk_level": "low | medium | high",
    "summary": "Definitive assessment of pipeline ROW safety across this 1-month observation period"
  }},
  "limitations": [
    "10m GSD cannot resolve sub-meter individual marker posts or hand-dug narrow trenches"
  ]
}}
"""
    response = model.generate_content([prompt, img])
    parsed = json.loads(response.text.strip())

    out_file = OUT_GEMINI / f"{pair_id}_gemini_analysis.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2)

    print(f"  Successfully saved live analysis to: {out_file}")
    return parsed


def main():
    # 1. Rewari (Haryana)
    plate_rewari = ROOT / "outputs" / "phase2" / "visualisations" / "IOCL_Rewari_Ghaseda_2023-11-05_vs_2023-12-05" / "IOCL_Rewari_Ghaseda_2023-11-05_vs_2023-12-05_comparison_plate.png"
    if plate_rewari.exists():
        analyze_plate(
            plate_path=plate_rewari,
            pair_id="IOCL_Rewari_Ghaseda_2023-11-05_vs_2023-12-05",
            corridor_name="IOCL Mathura-Panipat Pipeline (Rewari-Ghaseda Section)",
            section_len_km=14.94,
            state="Haryana"
        )

    # 2. Viramgam (Gujarat)
    plate_viramgam = ROOT / "outputs" / "phase2" / "visualisations" / "IHB_Viramgam_Jakhwada_2023-11-18_vs_2023-12-18" / "IHB_Viramgam_Jakhwada_2023-11-18_vs_2023-12-18_comparison_plate.png"
    if plate_viramgam.exists():
        analyze_plate(
            plate_path=plate_viramgam,
            pair_id="IHB_Viramgam_Jakhwada_2023-11-18_vs_2023-12-18",
            corridor_name="IHB Kandla-Gorakhpur LPG Pipeline (Viramgam-Jakhwada Section)",
            section_len_km=6.67,
            state="Gujarat"
        )


if __name__ == "__main__":
    main()
