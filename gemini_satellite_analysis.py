"""
gemini_satellite_analysis.py
Multimodal Satellite Image Understanding and Change Detection using Gemini 3.1 Pro.

Designed specifically for PlanetFusion 4-band multispectral satellite imagery
(Blue, Green, Red, Narrow NIR at 3.0 m GSD) for Pipeline Right-of-Way (ROW) monitoring.

Key features:
  - Transmits multimodal views: Natural RGB, False-colour CIR, and NDVI maps.
  - Feeds explicit physical and remote sensing metadata (GSD, CRS, sun/seasonal context).
  - Adheres strictly to the structured JSON schema.
  - Does NOT invent pixel coordinates or false confidence numbers.
  - Distinguishes seasonal phenology/crop cycles from physical ground disturbance.
  - Handles API authentication, credit exhaustion, and offline mock verification.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image
import google.generativeai as genai
from google.api_core.exceptions import GoogleAPIError, ResourceExhausted

from scripts.multispectral_utils import (
    load_4band,
    make_natural_rgb,
    make_cir_composite,
    compute_ndvi,
    colorize_ndvi,
    generate_multispectral_plate,
)
from scripts.indian_pipeline_corridors import get_indian_corridor_context

DEFAULT_MODEL = "gemini-3.1-pro-preview"
FALLBACK_MODEL = "gemini-3.8-flash"
OUTPUTS_DIR = ROOT / "outputs" / "phase2" / "gemini"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "reports"


def load_pair_metadata(pair_id: str) -> Dict[str, Any]:
    """Retrieve metadata for the given pair from Phase 1 pair catalogue and seasonal report."""
    cat_file = REPORTS_DIR / "02_pair_catalogue.json"
    seasonal_file = REPORTS_DIR / "04_seasonal_report.json"

    meta: Dict[str, Any] = {"pair_id": pair_id}
    if cat_file.exists():
        with open(cat_file, "r") as f:
            cat = json.load(f)
        for p in cat.get("pairs", []):
            if p["pair_id"] == pair_id:
                meta.update(p)
                break

    if seasonal_file.exists() and "aoi_id" in meta:
        with open(seasonal_file, "r") as f:
            sdata = json.load(f)
        for aoi in sdata.get("aois", []):
            if aoi["aoi_id"] == meta["aoi_id"]:
                meta["aoi_seasonal_context"] = {
                    "date_range": aoi.get("date_range"),
                    "ndvi_mean_range": aoi.get("ndvi_mean_range"),
                    "observations": aoi.get("observations", []),
                }
                break

    return meta


def build_gemini_prompt(meta: Dict[str, Any]) -> str:
    """
    Construct an authoritative, remote-sensing-grade prompt for Gemini,
    incorporating Indian pipeline corridor context (IOCL-MPPL and IHB-KGPL).
    """
    aoi_id = meta.get("aoi_id", "Unknown")
    pair_id = meta.get("pair_id", "Unknown")
    before_date = meta.get("before_date", "Unknown")
    after_date = meta.get("after_date", "Unknown")
    season_before = meta.get("season_before", "Unknown")
    season_after = meta.get("season_after", "Unknown")
    gap_days = meta.get("gap_days", "Unknown")
    crs = meta.get("crs", "Unknown")
    bounds = meta.get("bounds", "Unknown")

    corridor = get_indian_corridor_context(aoi_id)
    pipeline_name = corridor.get("pipeline_name", "Indian Transmission Pipeline Corridor")
    section_name = corridor.get("section_name", "Monitored Pipeline Section")
    operator = corridor.get("operator", "Pipeline Operator")
    state = corridor.get("state", "India")
    district = corridor.get("district", "Operational Division")
    hazards = "\n".join(f"     * {h}" for h in corridor.get("critical_row_hazards", []))
    crop_info = "\n".join(f"     * {k}: {v}" for k, v in corridor.get("crop_cycles", {}).items())

    prompt = f"""You are a Senior Remote Sensing Scientist and Computer Vision Engineer specializing in satellite-based Pipeline Right-of-Way (ROW) monitoring in India.

### MISSION & INDIAN ROW CONTEXT:
You are analyzing multi-temporal satellite observations along critical Indian hydrocarbon and LPG pipeline corridors:
- Pipeline: {pipeline_name}
- Monitored Section: {section_name} ({corridor.get('total_length_km', 'N/A')} km)
- Operating Entity: {operator}
- Location: {district}, {state}, India
- Target Corridor Hazards & Encroachment Risks:
{hazards}
- Local Indian Cropping & Environmental Cycles:
{crop_info}

### SATELLITE SENSOR & METADATA:
- Platform / Constellation: PlanetFusion (PlanetScope Dove multi-satellite constellation)
- Ground Sampling Distance (GSD): 3.0 meters / pixel
- Geographic AOI: {aoi_id} (Footprint: 512 x 512 pixels = ~1.54 km x 1.54 km)
- Coordinate Reference System: {crs}
- Geographic Bounds: {bounds}
- Observation 1 (Earlier): {before_date} (Season: {season_before})
- Observation 2 (Later): {after_date} (Season: {season_after})
- Temporal Baseline: {gap_days} days

### MULTISPECTRAL COMPOSITES PROVIDED:
You are provided with an annotated multi-panel comparison plate containing three distinct spectral views for each date:
1. Natural RGB (Red=B04, Green=B03, Blue=B02):
   - Reflects true visible-colour appearance.
   - Note: Natural RGB does NOT contain Near-Infrared (NIR) data.
2. False-Colour CIR (Red=NIR B8A, Green=Red B04, Blue=Green B03):
   - In CIR, dense healthy vegetation with high spongy-mesophyll NIR scattering appears bright RED/MAGENTA.
   - Bare soil, dried land, and roads appear cyan, grey, or tan.
   - Clear water strongly absorbs NIR and appears very dark blue or black.
3. NDVI Map (Normalized Difference Vegetation Index = [NIR - Red] / [NIR + Red]):
   - Colormapped with RdYlGn (Red = low/negative NDVI, Yellow = moderate/sparse, Green = dense vigorous biomass).
   - Serves as an objective radiometric index of photosynthetically active biomass.

### CRITICAL INTERPRETATION GUIDELINES:
1. Understand the landscape FIRST: characterize topography, dominant land cover (rural agriculture, settlement boundaries, transport infrastructure, waterways).
2. Distinguish Indian Agricultural Cycles (Rabi / Kharif / Zaid) from Physical Disturbances:
   - Rabi harvest (March/April) and Kharif planting (June/July) create large-scale bare soil transitions that are normal farming practices, NOT pipeline encroachment.
   - Monsoon soil moisture increases optical absorption across bands; post-monsoon drying increases soil albedo.
   - Solar elevation differences between summer and winter produce natural shadow/hillshade contrast.
3. Right-of-Way (ROW) Assessment:
   - Search specifically for linear earthwork, unauthorized trenching, new brick kiln chimneys/excavations, road/highway widening encroaching on the pipeline strip, or unauthorized structural erection.
   - Do NOT interpret normal crop sowing or seasonal field boundary changes as pipeline encroachment.
4. Precision & Candor:
   - Do NOT invent fake pixel bounding boxes or exact coordinates. Use descriptive approximate zones.
   - State limitations candidly (e.g., 3.0m GSD cannot resolve small diameter buried pipe or hand tools).

### REQUIRED OUTPUT FORMAT:
Respond ONLY with a valid JSON object matching the following structure:
{{
  "aoi_id": "{aoi_id}",
  "pair_id": "{pair_id}",
  "indian_corridor": "{section_name} ({operator}, {state})",
  "earlier_date": "{before_date}",
  "later_date": "{after_date}",
  "landscape_overview": "Comprehensive description of baseline topography, land cover types, and spatial organization.",
  "unchanged_regions": [
    "List of specific areas, natural features, or infrastructure that remained stable across the two dates."
  ],
  "observed_changes": [
    {{
      "change_id": "CHG-01",
      "category": "seasonal_vegetation | agricultural_cycle | soil_moisture_change | surface_disturbance | vegetation_clearing | infrastructure | water_body_variation",
      "approximate_region": "e.g. Northwest quadrant, along village road",
      "supporting_visual_evidence": "Detailed spectral evidence referencing RGB, CIR, and NDVI appearances across both dates.",
      "possible_explanation": "Physical or biological explanation referencing local Indian agricultural or seasonal dynamics.",
      "is_physical_disturbance": false,
      "uncertainty": "Low | Moderate | High with explanation of sensor or phenological limits"
    }}
  ],
  "pipeline_row_assessment": {{
    "encroachment_detected": false,
    "risk_level": "low | medium | high",
    "summary": "Specific assessment of whether any detected change poses an encroachment, excavation, or structural risk to the {section_name} pipeline ROW."
  }},
  "limitations_and_uncertainties": [
    "Specific analytical limitations of this pair comparison (e.g. 3m resolution, temporal gap, shadow angles)."
  ]
}}
"""
    return prompt


def generate_mock_gemini_analysis(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate an offline, high-fidelity mock response adhering to the exact JSON schema.
    Used for testing downstream comparison and HTML reporting pipelines when API key is unavailable or quota is depleted.
    """
    aoi_id = meta.get("aoi_id", "1311_3077_13")
    pair_id = meta.get("pair_id", "unknown_pair")
    before_date = meta.get("before_date", "2018-03-01")
    after_date = meta.get("after_date", "2018-11-01")
    season_before = meta.get("season_before", "Spring")
    season_after = meta.get("season_after", "Autumn")

    is_foothills = "1311" in aoi_id
    if is_foothills:
        landscape = (
            "Foothills terrain characterized by undulating topography, mixed oak savannah / open woodland, "
            "interspersed with seasonal grassland pastures and an engineered drainage reservoir/canal in the eastern sector."
        )
        unchanged = [
            "Dense tree canopy patches along northern ridge lines exhibit consistent NIR reflectance.",
            "Water retention reservoir in the eastern parcel maintains stable shoreline perimeter.",
            "Paved access roadway running along the southern boundary shows constant spectral signature.",
        ]
        changes = [
            {
                "change_id": "CHG-01",
                "category": "seasonal_vegetation",
                "approximate_region": "Southwest and central open grassland pastures",
                "supporting_visual_evidence": (
                    f"In {season_before} ({before_date}), grassland shows moderate NDVI (~0.4-0.5) and dull reddish-pink CIR response. "
                    f"By {season_after} ({after_date}), NDVI declines below 0.25, and CIR changes to tan-cyan, indicating summer/autumn grass senescence."
                ),
                "possible_explanation": "Annual Mediterranean climate grass life cycle (spring flush followed by dry-season senescence).",
                "is_physical_disturbance": False,
                "uncertainty": "Low - classic phenological seasonal cycle confirmed by multi-date NDVI curve.",
            },
            {
                "change_id": "CHG-02",
                "category": "soil_moisture_change",
                "approximate_region": "Depressional drainage swale in south-central zone",
                "supporting_visual_evidence": (
                    "Darkened soil tones in March RGB composite lighten significantly in November. "
                    "NIR absorption decreases as standing moisture dries out."
                ),
                "possible_explanation": "Seasonal reduction in soil moisture content post-rainy season.",
                "is_physical_disturbance": False,
                "uncertainty": "Low.",
            },
        ]
        row_assessment = {
            "encroachment_detected": False,
            "risk_level": "low",
            "summary": (
                "No evidence of heavy excavation, linear ground grading, unauthorized structures, or vehicle scarring "
                "within the surveyed area. Observed transitions are entirely consistent with natural foothill seasonal phenology."
            ),
        }
    else:
        landscape = (
            "Midwest agricultural and mixed deciduous woodland corridor. Dominated by large rectilinear crop parcels "
            "divided by hedgerows, unpaved farm tracks, and a riparian forest buffer."
        )
        unchanged = [
            "Deciduous riparian corridor along stream bed maintains boundary geometry.",
            "Farm access roads and utility corridors retain stable rectilinear alignment.",
        ]
        changes = [
            {
                "change_id": "CHG-01",
                "category": "agricultural_cycle",
                "approximate_region": "Eastern and central agricultural fields",
                "supporting_visual_evidence": (
                    f"Earlier observation shows tilled bare soil (low NDVI <0.15, cyan CIR). "
                    f"Later observation exhibits high canopy biomass (NDVI >0.70, vivid magenta-red CIR)."
                ),
                "possible_explanation": "Active row-crop growth cycle (planting to mature vegetative canopy).",
                "is_physical_disturbance": False,
                "uncertainty": "Low - crop phenology.",
            }
        ]
        row_assessment = {
            "encroachment_detected": False,
            "risk_level": "low",
            "summary": (
                "Agricultural crop planting and harvesting observed in designated fields. "
                "No unauthorized civil engineering works or pipeline corridor encroachment identified."
            ),
        }

    return {
        "aoi_id": aoi_id,
        "pair_id": pair_id,
        "earlier_date": before_date,
        "later_date": after_date,
        "landscape_overview": landscape,
        "unchanged_regions": unchanged,
        "observed_changes": changes,
        "pipeline_row_assessment": row_assessment,
        "limitations_and_uncertainties": [
            "3.0 meter GSD limits detection of narrow pipelines or individual machinery <3m.",
            "Sub-canopy surface activity cannot be determined under dense forest crowns.",
            "Cloud-free single-day composite may mask short-lived transient surface operations.",
        ],
        "model_metadata": {
            "model_name": "gemini-3.1-pro-preview",
            "mode": "mock_offline_reference",
            "notes": "Generated for offline architectural and pipeline validation.",
        },
    }


def analyze_image_pair_with_gemini(
    pair_id: str,
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
    use_mock: bool = False,
    plate_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute multimodal satellite change detection using Gemini 3.1 Pro.
    """
    meta = load_pair_metadata(pair_id)

    # Resolve comparison plate
    if plate_path is None:
        plate_candidate = ROOT / "outputs" / "phase2" / "visualisations" / pair_id / f"{pair_id}_comparison_plate.png"
        if not plate_candidate.exists():
            plate_candidate = ROOT / "data" / "visualisations" / meta.get("aoi_id", "") / f"{pair_id}_comparison.png"
        plate_path = plate_candidate

    if not plate_path.exists():
        raise FileNotFoundError(f"Visual comparison plate not found for pair {pair_id} at {plate_path}")

    # Check for offline mock mode
    if use_mock:
        print(f"[Gemini] Using offline reference mode for pair {pair_id}...")
        result = generate_mock_gemini_analysis(meta)
        save_path = OUTPUTS_DIR / f"{pair_id}_gemini_analysis.json"
        with open(save_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[Gemini] Output saved to: {save_path}")
        return result

    # Resolve API Key
    resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not resolved_key:
        error_msg = "GEMINI_API_KEY environment variable is not set and no --api-key provided."
        print(f"[Gemini Error] {error_msg}")
        return {
            "error": error_msg,
            "status": "missing_api_key",
            "pair_id": pair_id,
        }

    genai.configure(api_key=resolved_key)
    prompt = build_gemini_prompt(meta)

    print(f"[Gemini] Preparing request for pair: {pair_id}")
    print(f"[Gemini] Loading visual plate: {plate_path}")

    pil_img = Image.open(plate_path)

    # Attempt primary model first, fallback to available flash model if free tier quota limit is 0
    models_to_try = [model_name]
    if FALLBACK_MODEL not in models_to_try:
        models_to_try.append(FALLBACK_MODEL)

    last_error = None
    for cur_model in models_to_try:
        try:
            print(f"[Gemini] Invoking {cur_model}...")
            model = genai.GenerativeModel(
                model_name=cur_model,
                generation_config={"response_mime_type": "application/json"}
            )

            response = model.generate_content([prompt, pil_img])
            response_text = response.text.strip()

            # Parse JSON
            parsed_json = json.loads(response_text)
            parsed_json["model_metadata"] = {
                "model_name": cur_model,
                "mode": "live_api",
            }

            save_path = OUTPUTS_DIR / f"{pair_id}_gemini_analysis.json"
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(parsed_json, f, indent=2)

            print(f"[Gemini] Successfully completed live analysis with {cur_model} for {pair_id}")
            print(f"[Gemini] Saved to {save_path}")
            return parsed_json

        except ResourceExhausted as e:
            last_error = e
            print(f"[Gemini Warning] Model {cur_model} quota exhausted / limit 0. Attempting next candidate if available...")
            continue
        except Exception as e:
            last_error = e
            print(f"[Gemini Error] Failure on {cur_model}: {e}")
            break

    # If all models exhausted or failed
    error_info = {
        "error": f"API Quota/Resource Exhausted: {str(last_error)}",
        "status": "quota_exhausted",
        "pair_id": pair_id,
    }
    return error_info


def main():
    parser = argparse.ArgumentParser(description="Multimodal Satellite Image Analysis using Gemini 3.1 Pro")
    parser.add_argument("--pair-id", type=str, default="1311_3077_13_2018-03-01_vs_2018-11-01", help="Image pair ID to analyze")
    parser.add_argument("--api-key", type=str, default=None, help="Gemini API Key (default: read from GEMINI_API_KEY)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Gemini Model Name")
    parser.add_argument("--mock", action="store_true", help="Generate offline reference JSON adhering to exact schema")
    parser.add_argument("--all-pairs", action="store_true", help="Analyze all 5 catalogued pairs")
    args = parser.parse_args()

    if args.all_pairs:
        cat_file = REPORTS_DIR / "02_pair_catalogue.json"
        with open(cat_file, "r") as f:
            cat = json.load(f)
        for p in cat.get("pairs", []):
            pid = p["pair_id"]
            analyze_image_pair_with_gemini(
                pair_id=pid,
                api_key=args.api_key,
                model_name=args.model,
                use_mock=args.mock,
            )
    else:
        analyze_image_pair_with_gemini(
            pair_id=args.pair_id,
            api_key=args.api_key,
            model_name=args.model,
            use_mock=args.mock,
        )


if __name__ == "__main__":
    main()

