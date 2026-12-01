"""
scripts/generate_phase2_visuals.py
Generates the full set of required visual assets for Phase 2:
  1. Earlier Natural RGB image
  2. Later Natural RGB image
  3. Earlier CIR false-colour image
  4. Later CIR false-colour image
  5. Earlier NDVI image (RdYlGn colormapped)
  6. Later NDVI image (RdYlGn colormapped)
  7. Side-by-side multi-view comparison plate (2x3 grid)

Processes both full AOI pairs and selected representative tiles.
"""

import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from scripts.multispectral_utils import (
    load_4band,
    make_natural_rgb,
    make_cir_composite,
    compute_ndvi,
    colorize_ndvi,
    generate_multispectral_plate,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
OUTPUTS_VIS_DIR = ROOT / "outputs" / "phase2" / "visualisations"
OUTPUTS_VIS_DIR.mkdir(parents=True, exist_ok=True)


def save_rgb_image(arr_rgb, out_path: Path):
    """Save an RGB float array [0, 1] as an 8-bit PNG."""
    uint8_img = (arr_rgb * 255.0).clip(0, 255).astype("uint8")
    Image.fromarray(uint8_img).save(out_path)


def generate_pair_visual_assets(
    before_tif: Path,
    after_tif: Path,
    pair_id: str,
    before_date: str,
    after_date: str,
    aoi_id: str = "",
    out_dir: Path = OUTPUTS_VIS_DIR,
) -> dict:
    """
    Generate all 7 visual assets for a given image pair.
    Returns dictionary with file paths of each asset.
    """
    out_dir = Path(out_dir)
    pair_vis_dir = out_dir / pair_id
    pair_vis_dir.mkdir(parents=True, exist_ok=True)

    arr_before, _ = load_4band(before_tif)
    arr_after, _ = load_4band(after_tif)

    rgb_before = make_natural_rgb(arr_before)
    cir_before = make_cir_composite(arr_before)
    ndvi_before = compute_ndvi(arr_before)
    ndvi_rgb_before = colorize_ndvi(ndvi_before)

    rgb_after = make_natural_rgb(arr_after)
    cir_after = make_cir_composite(arr_after)
    ndvi_after = compute_ndvi(arr_after)
    ndvi_rgb_after = colorize_ndvi(ndvi_after)

    paths = {
        "earlier_rgb": pair_vis_dir / f"{pair_id}_earlier_rgb.png",
        "later_rgb": pair_vis_dir / f"{pair_id}_later_rgb.png",
        "earlier_cir": pair_vis_dir / f"{pair_id}_earlier_cir.png",
        "later_cir": pair_vis_dir / f"{pair_id}_later_cir.png",
        "earlier_ndvi": pair_vis_dir / f"{pair_id}_earlier_ndvi.png",
        "later_ndvi": pair_vis_dir / f"{pair_id}_later_ndvi.png",
        "comparison_plate": pair_vis_dir / f"{pair_id}_comparison_plate.png",
    }

    save_rgb_image(rgb_before, paths["earlier_rgb"])
    save_rgb_image(rgb_after, paths["later_rgb"])
    save_rgb_image(cir_before, paths["earlier_cir"])
    save_rgb_image(cir_after, paths["later_cir"])
    save_rgb_image(ndvi_rgb_before, paths["earlier_ndvi"])
    save_rgb_image(ndvi_rgb_after, paths["later_ndvi"])

    generate_multispectral_plate(
        before_tif=before_tif,
        after_tif=after_tif,
        output_png=paths["comparison_plate"],
        pair_id=pair_id,
        before_date=before_date,
        after_date=after_date,
        aoi_id=aoi_id,
    )

    return {k: str(v) for k, v in paths.items()}


def generate_all_catalogued_visuals():
    """Generate visual assets for all 5 pairs in the catalogue."""
    cat_file = REPORTS_DIR / "02_pair_catalogue.json"
    if not cat_file.exists():
        print(f"Error: Catalogue not found at {cat_file}")
        return {}

    with open(cat_file, "r") as f:
        catalog = json.load(f)

    manifest = {}
    for p in catalog.get("pairs", []):
        pair_id = p["pair_id"]
        before_tif = Path(p["tif_before"])
        after_tif = Path(p["tif_after"])
        aoi_id = p["aoi_id"]
        before_date = p["before_date"]
        after_date = p["after_date"]

        print(f"Generating visual assets for: {pair_id}...")
        assets = generate_pair_visual_assets(
            before_tif=before_tif,
            after_tif=after_tif,
            pair_id=pair_id,
            before_date=before_date,
            after_date=after_date,
            aoi_id=aoi_id,
        )
        manifest[pair_id] = assets

    manifest_path = OUTPUTS_VIS_DIR / "visual_assets_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"All pair visuals generated and indexed in: {manifest_path}")
    return manifest


if __name__ == "__main__":
    generate_all_catalogued_visuals()
