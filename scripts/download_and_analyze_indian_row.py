"""
scripts/download_and_analyze_indian_row.py
End-to-End Pipeline for Ingesting Real Satellite Imagery for Indian Pipeline Right-of-Way (ROW).

Acquires real 4-band multispectral Sentinel-2 imagery (Blue, Green, Red, NIR at 10m GSD)
over exact Indian pipeline sections with a 1-month temporal interval:

1. IOCL Northern Region Pipeline (Rewari - Ghaseda Section, 14.94 km, Haryana):
   - Bounding Box: [76.58, 28.18, 76.71, 28.29]
   - Observation 1: 2023-11-05
   - Observation 2: 2023-12-05 (Exactly 30 days / 1-month interval)

2. IHB Kandla-Gorakhpur LPG Pipeline (Viramgam - Jakhwada Section, 6.67 km, Gujarat):
   - Bounding Box: [72.04, 23.13, 72.13, 23.20]
   - Observation 1: 2023-11-18
   - Observation 2: 2023-12-18 (Exactly 30 days / 1-month interval)

Generates:
  - 4-band GeoTIFFs (B02, B03, B04, B08)
  - Natural RGB, False-Colour CIR, and NDVI maps
  - 6-panel multimodal comparison plates
  - Live Gemini analysis and structured JSON reports
"""

import os
import sys
import json
import time
import urllib.request
from pathlib import Path
from typing import Dict, Any, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.transform import from_bounds as transform_from_bounds
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from scripts.multispectral_utils import (
    percentile_stretch,
    make_natural_rgb,
    make_cir_composite,
    compute_ndvi,
    colorize_ndvi,
)
from scripts.indian_pipeline_corridors import INDIAN_PIPELINE_CORRIDORS
import gemini_satellite_analysis as gem_engine

DATA_DIR = ROOT / "data" / "indian_corridors"
RAW_DIR = DATA_DIR / "raw"
VIS_DIR = ROOT / "outputs" / "phase2" / "visualisations"
GEMINI_OUT = ROOT / "outputs" / "phase2" / "gemini"
HTML_OUT = ROOT / "outputs" / "phase2"

for d in [DATA_DIR, RAW_DIR, VIS_DIR, GEMINI_OUT]:
    d.mkdir(parents=True, exist_ok=True)

STAC_URL = "https://earth-search.aws.element84.com/v1/search"


def query_stac_scene(bbox: list, date_str: str) -> Dict[str, str]:
    """Query STAC API for Sentinel-2 COG asset links on a specific date."""
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "datetime": f"{date_str}T00:00:00Z/{date_str}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 15}},
        "limit": 1
    }
    req = urllib.request.Request(
        STAC_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode())
        features = data.get("features", [])
        if not features:
            raise ValueError(f"No Sentinel-2 scene found for bbox {bbox} on {date_str}")
        feat = features[0]
        assets = feat["assets"]
        return {
            "blue": assets["blue"]["href"],
            "green": assets["green"]["href"],
            "red": assets["red"]["href"],
            "nir": assets["nir"]["href"],  # B08 (10m)
            "scene_id": feat["id"],
            "datetime": feat["properties"]["datetime"],
            "cloud_cover": feat["properties"]["eo:cloud_cover"],
        }


def stream_windowed_4band(asset_dict: Dict[str, str], bbox: list, out_tif: Path) -> Path:
    """
    Stream only the bounding box window directly from AWS Cloud-Optimized GeoTIFFs (COGs)
    and write a local 4-band GeoTIFF.
    """
    print(f"  Streaming window for bbox {bbox} from AWS COGs...")
    band_urls = [asset_dict["blue"], asset_dict["green"], asset_dict["red"], asset_dict["nir"]]

    # Inspect first band for projection and window calculation
    with rasterio.open(band_urls[0]) as ref_src:
        crs = ref_src.crs
        trans = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xmin, ymin = trans.transform(bbox[0], bbox[1])
        xmax, ymax = trans.transform(bbox[2], bbox[3])
        win = from_bounds(xmin, ymin, xmax, ymax, ref_src.transform)
        h = int(round(win.height))
        w = int(round(win.width))
        out_transform = rasterio.windows.transform(win, ref_src.transform)

    # Allocate 4-band array
    arr_4band = np.zeros((4, h, w), dtype=np.uint16)

    for idx, url in enumerate(band_urls):
        with rasterio.open(url) as src:
            data = src.read(1, window=win)
            # Match exact shape in case of rounding
            h_actual = min(h, data.shape[0])
            w_actual = min(w, data.shape[1])
            arr_4band[idx, :h_actual, :w_actual] = data[:h_actual, :w_actual]

    # Write local GeoTIFF
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 4,
        "dtype": "uint16",
        "crs": crs,
        "transform": out_transform,
        "compress": "deflate",
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(arr_4band)

    print(f"  Saved 4-band GeoTIFF ({h}x{w} px, 4 bands) to: {out_tif}")
    return out_tif


def generate_indian_visual_plate(
    before_tif: Path,
    after_tif: Path,
    pair_id: str,
    before_date: str,
    after_date: str,
    title: str,
    out_png: Path
) -> Path:
    """Generate 6-panel composite plate for vision LLM inference."""
    with rasterio.open(before_tif) as s1, rasterio.open(after_tif) as s2:
        b1 = s1.read().astype(np.float32)
        b2 = s2.read().astype(np.float32)

    # Interpolate to same shape if off by 1-2 pixels
    if b1.shape != b2.shape:
        min_h = min(b1.shape[1], b2.shape[1])
        min_w = min(b1.shape[2], b2.shape[2])
        b1 = b1[:, :min_h, :min_w]
        b2 = b2[:, :min_h, :min_w]

    rgb1 = make_natural_rgb(b1)
    cir1 = make_cir_composite(b1)
    ndvi1 = compute_ndvi(b1)

    rgb2 = make_natural_rgb(b2)
    cir2 = make_cir_composite(b2)
    ndvi2 = compute_ndvi(b2)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)

    # Row 1: Earlier (Month 1)
    axes[0, 0].imshow(rgb1)
    axes[0, 0].set_title(f"Earlier ({before_date})\nNatural RGB (Red:B4, Green:B3, Blue:B2)", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cir1)
    axes[0, 1].set_title(f"Earlier ({before_date})\nFalse-Colour CIR (Red:NIR, Green:Red, Blue:Green)", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    im_ndvi0 = axes[0, 2].imshow(ndvi1, cmap="RdYlGn", vmin=-0.2, vmax=0.9)
    axes[0, 2].set_title(f"Earlier ({before_date})\nNDVI: (NIR-Red)/(NIR+Red)", fontsize=11, fontweight="bold")
    axes[0, 2].axis("off")
    cbar0 = fig.colorbar(im_ndvi0, ax=axes[0, 2], fraction=0.046, pad=0.04)
    cbar0.ax.tick_params(labelsize=8)

    # Row 2: Later (Month 2 - 1-Month Interval)
    axes[1, 0].imshow(rgb2)
    axes[1, 0].set_title(f"Later ({after_date}) [1-Month Interval]\nNatural RGB (Red:B4, Green:B3, Blue:B2)", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cir2)
    axes[1, 1].set_title(f"Later ({after_date}) [1-Month Interval]\nFalse-Colour CIR (Red:NIR, Green:Red, Blue:Green)", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    im_ndvi1 = axes[1, 2].imshow(ndvi2, cmap="RdYlGn", vmin=-0.2, vmax=0.9)
    axes[1, 2].set_title(f"Later ({after_date}) [1-Month Interval]\nNDVI: (NIR-Red)/(NIR+Red)", fontsize=11, fontweight="bold")
    axes[1, 2].axis("off")
    cbar1 = fig.colorbar(im_ndvi1, ax=axes[1, 2], fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=8)

    fig.suptitle(f"Real Satellite ROW Monitoring (India) — 1-Month Interval\n{title} (Sentinel-2 L2A 10m GSD)", fontsize=13, fontweight="bold", y=1.02)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Generated comparison plate: {out_png}")
    return out_png


def process_corridor(
    corridor_key: str,
    d1: str,
    d2: str,
    pair_id: str,
    api_key: str
) -> dict:
    """Download real imagery, generate plates, and execute live Gemini analysis."""
    info = INDIAN_PIPELINE_CORRIDORS[corridor_key]
    bbox = [info["start_point"]["lon"], info["start_point"]["lat"], info["end_point"]["lon"], info["end_point"]["lat"]]
    # Expand bbox slightly for contextual buffer (~0.04 deg)
    pad = 0.03
    min_lon = min(bbox[0], bbox[2]) - pad
    max_lon = max(bbox[0], bbox[2]) + pad
    min_lat = min(bbox[1], bbox[3]) - pad
    max_lat = max(bbox[1], bbox[3]) + pad
    padded_bbox = [round(min_lon, 3), round(min_lat, 3), round(max_lon, 3), round(max_lat, 3)]

    print(f"\n{'='*70}")
    print(f"PROCESSING REAL INDIAN ROW CORRIDOR: {info['pipeline_name']}")
    print(f"Section: {info['section_name']} ({info['total_length_km']} km)")
    print(f"Dates (1-Month Interval): {d1} -> {d2}")
    print(f"Padded BBox: {padded_bbox}")
    print(f"{'='*70}")

    # 1. Query STAC for both dates
    scene1 = query_stac_scene(padded_bbox, d1)
    scene2 = query_stac_scene(padded_bbox, d2)
    print(f"  Date 1 ({d1}): Scene {scene1['scene_id']} (Cloud: {scene1['cloud_cover']:.1f}%)")
    print(f"  Date 2 ({d2}): Scene {scene2['scene_id']} (Cloud: {scene2['cloud_cover']:.1f}%)")

    # 2. Window-stream COGs to local GeoTIFF
    tif1 = RAW_DIR / f"{pair_id}_{d1}_4band.tif"
    tif2 = RAW_DIR / f"{pair_id}_{d2}_4band.tif"

    if not tif1.exists():
        stream_windowed_4band(scene1, padded_bbox, tif1)
    else:
        print(f"  Using cached {tif1}")

    if not tif2.exists():
        stream_windowed_4band(scene2, padded_bbox, tif2)
    else:
        print(f"  Using cached {tif2}")

    # 3. Generate 6-panel plate
    plate_path = VIS_DIR / pair_id / f"{pair_id}_comparison_plate.png"
    generate_indian_visual_plate(
        before_tif=tif1,
        after_tif=tif2,
        pair_id=pair_id,
        before_date=d1,
        after_date=d2,
        title=f"{info['pipeline_name']} | {info['section_name']}",
        out_png=plate_path
    )

    # 4. Prepare metadata for Gemini
    meta = {
        "aoi_id": info["mapped_satellite_aoi"],
        "pair_id": pair_id,
        "before_date": d1,
        "after_date": d2,
        "season_before": "Post-Monsoon (Late Kharif)",
        "season_after": "Early Winter (Active Rabi)",
        "gap_days": 30,
        "crs": "EPSG:32643",
        "bounds": padded_bbox,
    }

    # 5. Run Live Gemini Analysis
    print(f"\n  Running live Gemini multimodal analysis on real satellite imagery...")
    analysis = gem_engine.analyze_image_pair_with_gemini(
        pair_id=pair_id,
        api_key=api_key,
        model_name="gemini-3.8-flash",
        plate_path=plate_path
    )
    print(f"  Gemini analysis completed for {pair_id}!")
    return analysis


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running this script.")

    # 1. IOCL Rewari-Ghaseda (Haryana): 2023-11-05 to 2023-12-05 (Exactly 30 days / 1 month)
    res_rewari = process_corridor(
        corridor_key="IOCL_REWARI_GHASEDA",
        d1="2023-11-05",
        d2="2023-12-05",
        pair_id="IOCL_Rewari_Ghaseda_2023-11-05_vs_2023-12-05",
        api_key=api_key
    )

    # 2. IHB Viramgam-Jakhwada (Gujarat): 2023-11-18 to 2023-12-18 (Exactly 30 days / 1 month)
    res_viramgam = process_corridor(
        corridor_key="IHB_VIRAMGAM_JAKHWADA",
        d1="2023-11-18",
        d2="2023-12-18",
        pair_id="IHB_Viramgam_Jakhwada_2023-11-18_vs_2023-12-18",
        api_key=api_key
    )

    print("\n" + "="*70)
    print("REAL INDIAN SATELLITE ROW ANALYSIS COMPLETE FOR BOTH CORRIDORS!")
    print("="*70)


if __name__ == "__main__":
    main()

