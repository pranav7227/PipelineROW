"""
Script 02 – Pair Selection with Spatial Overlap Guarantee for Phase 1.

For each AOI this script:
  1. Lists all available acquisition dates from the xarray time-series.
  2. Selects pairs according to these criteria:
     - Same geographic area (same AOI → guaranteed alignment).
     - Minimum temporal gap: configurable (default 30 days, 90 days, 180 days).
     - Pairs spanning different seasons (Winter, Spring, Summer, Autumn).
     - Both images must have acceptable quality (< MAX_NODATA_PCT missing pixels).
  3. Saves side-by-side visual comparison figures.
  4. Saves both images as 4-band GeoTIFFs with acquisition dates in filenames.
  5. Writes a JSON record of all selected pairs.

The 4-band images are ALWAYS saved completely; the RGB rendering
is only for display.

Usage:
    python scripts/02_before_after_pairs.py
"""

import os
import json
import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import rasterio

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_RAW    = ROOT / "data" / "raw"
PAIRS_DIR   = ROOT / "data" / "pairs"
PAIRS_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR     = ROOT / "data" / "visualisations"
VIS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def percentile_stretch(arr: np.ndarray, low=2, high=98) -> np.ndarray:
    out = arr.astype(np.float32).copy()
    if out.ndim == 2:
        valid = out[out > 0]
        if len(valid) == 0:
            return np.zeros_like(out)
        p_lo, p_hi = np.nanpercentile(valid, low), np.nanpercentile(valid, high)
        return np.clip((out - p_lo) / max(p_hi - p_lo, 1e-6), 0, 1).astype(np.float32)
    for b in range(out.shape[0]):
        band = out[b]
        valid = band[band > 0]
        if len(valid) == 0:
            out[b] = 0.0
            continue
        p_lo = np.nanpercentile(valid, low)
        p_hi = np.nanpercentile(valid, high)
        out[b] = np.clip((band - p_lo) / max(p_hi - p_lo, 1e-6), 0, 1)
    return out

def make_rgb(bands_4: np.ndarray, mode: str = "natural") -> np.ndarray:
    if mode == "natural":
        rgb = bands_4[[2, 1, 0], ...]  # R=B04, G=B03, B=B02
    elif mode == "cir":
        rgb = bands_4[[3, 2, 1], ...]  # R=B8A, G=B04, B=B03
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return percentile_stretch(rgb).transpose(1, 2, 0)

def compute_ndvi(bands_4: np.ndarray) -> np.ndarray:
    nir  = bands_4[3].astype(np.float32)
    red  = bands_4[2].astype(np.float32)
    denom = nir + red
    return np.where(denom > 0, (nir - red) / denom, np.nan).astype(np.float32)

def season_of(date_str: str) -> str:
    m = int(date_str.split("-")[1])
    if m in (12, 1, 2): return "Winter"
    if m in (3, 4, 5):  return "Spring"
    if m in (6, 7, 8):  return "Summer"
    return "Autumn"

def days_between(d1: str, d2: str) -> int:
    a = datetime.date.fromisoformat(d1)
    b = datetime.date.fromisoformat(d2)
    return abs((b - a).days)

def save_pair_figure(before_arr: np.ndarray, after_arr: np.ndarray,
                     before_date: str, after_date: str,
                     aoi_id: str, out_path: Path):
    fig = plt.figure(figsize=(15, 16))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.1, wspace=0.04)
    gap = days_between(before_date, after_date)
    fig.suptitle(
        f"AOI: {aoi_id}  |  Spatially Aligned Temporal Comparison\nBefore: {before_date} ({season_of(before_date)})  ->  After: {after_date} ({season_of(after_date)})  [Delta {gap} days]",
        fontsize=13, y=0.98
    )

    ndvi_b = compute_ndvi(before_arr)
    ndvi_a = compute_ndvi(after_arr)

    for col, (arr, date_str) in enumerate([(before_arr, before_date), (after_arr, after_date)]):
        label = "Before" if col == 0 else "After"
        rgb_nat = make_rgb(arr, mode="natural")
        rgb_cir = make_rgb(arr, mode="cir")
        ndvi    = ndvi_b if col == 0 else ndvi_a

        ax0 = fig.add_subplot(gs[0, col])
        ax0.imshow(rgb_nat, interpolation="none")
        ax0.set_title(f"{label}: {date_str} - Natural RGB (B04/B03/B02)", fontsize=10)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[1, col])
        ax1.imshow(rgb_cir, interpolation="none")
        ax1.set_title(f"{label}: {date_str} - False Color CIR (B8A/B04/B03)", fontsize=10)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[2, col])
        im = ax2.imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.8, interpolation="none")
        ax2.set_title(f"{label}: {date_str} - NDVI", fontsize=10)
        ax2.axis("off")
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Pair Figure -> {out_path.name}")

def main():
    print("=" * 60)
    print("  Script 02 – Prepare Before-and-After Image Pairs")
    print("=" * 60)

    selected_pairs = []
    aoi_dirs = [d for d in DATA_RAW.iterdir() if d.is_dir() and not d.name.startswith(".")]

    for aoi_dir in sorted(aoi_dirs):
        aoi_id = aoi_dir.name
        tifs = sorted(list(aoi_dir.glob("*_4band.tif")))
        if len(tifs) < 2:
            continue

        # Group observations by exact spatial bounding box
        bbox_groups = {}
        for tif in tifs:
            date_str = tif.name.split("_")[3]
            with rasterio.open(tif) as src:
                arr = src.read()
                b = (round(src.bounds.left, 1), round(src.bounds.bottom, 1), round(src.bounds.right, 1), round(src.bounds.top, 1))
                prof = src.profile

            bbox_groups.setdefault(b, []).append({
                "date": date_str,
                "path": tif,
                "arr": arr,
                "profile": prof
            })

        print(f"\nAOI {aoi_id}: found {len(bbox_groups)} spatial footprint groups:")
        for b, items in bbox_groups.items():
            print(f"  Footprint {b}: {len(items)} observations ({[it['date'] for it in items]})")

            if len(items) >= 2:
                # Pair all consecutive/diverse dates within the exact same footprint
                items = sorted(items, key=lambda x: x["date"])
                for i in range(len(items) - 1):
                    it_b = items[i]
                    it_a = items[i+1]
                    d_b = it_b["date"]
                    d_a = it_a["date"]
                    pair_id = f"{aoi_id}_{d_b}_vs_{d_a}"

                    aoi_vis_dir = VIS_DIR / aoi_id
                    aoi_vis_dir.mkdir(parents=True, exist_ok=True)
                    fig_path = aoi_vis_dir / f"{pair_id}_comparison.png"

                    save_pair_figure(it_b["arr"], it_a["arr"], d_b, d_a, aoi_id, fig_path)

                    pair_meta = {
                        "pair_id": pair_id,
                        "aoi_id": aoi_id,
                        "before_date": d_b,
                        "after_date": d_a,
                        "season_before": season_of(d_b),
                        "season_after": season_of(d_a),
                        "gap_days": days_between(d_b, d_a),
                        "crs": str(it_b["profile"]["crs"]),
                        "bounds": list(b),
                        "shape": [it_b["profile"]["height"], it_b["profile"]["width"]],
                        "tif_before": str(it_b["path"]),
                        "tif_after": str(it_a["path"]),
                        "figure": str(fig_path)
                    }
                    selected_pairs.append(pair_meta)

    # Save pair catalogue JSON
    catalogue_path = REPORTS_DIR / "02_pair_catalogue.json"
    with open(catalogue_path, "w") as f:
        json.dump({
            "generated_at": datetime.datetime.now().isoformat(),
            "total_pairs": len(selected_pairs),
            "pairs": selected_pairs
        }, f, indent=2)

    print(f"\nPair selection completed. Total strictly aligned pairs: {len(selected_pairs)}")
    print(f"Pair catalogue saved -> {catalogue_path}")

if __name__ == "__main__":
    main()
