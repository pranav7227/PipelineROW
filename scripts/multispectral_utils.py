"""
scripts/multispectral_utils.py
Multispectral satellite image processing utilities for Phase 2.

Handles 4-band PlanetFusion GeoTIFF imagery:
  - Band 1: Blue (B02, 455-515 nm)
  - Band 2: Green (B03, 500-590 nm)
  - Band 3: Red (B04, 590-670 nm)
  - Band 4: Narrow NIR (B8A, 845-885 nm)

Generates:
  - Natural RGB composites (Red=B04, Green=B03, Blue=B02)
  - False-colour CIR composites (Red=NIR, Green=Red, Blue=Green)
  - NDVI maps (NIR - Red) / (NIR + Red)
  - Side-by-side multi-view comparison plates for Vision-Language Models
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
import rasterio

# Land cover palette from Phase 1
LC_PALETTE = {
    0: ("#808080", "Impervious"),
    1: ("#FFD700", "Agriculture"),
    2: ("#228B22", "Forest / Vegetation"),
    3: ("#40E0D0", "Wetlands"),
    4: ("#D2B48C", "Bare soil"),
    5: ("#1E90FF", "Water"),
    6: ("#FFFFFF", "Snow / Ice"),
    255: ("#000000", "No data"),
}

BAND_INFO = {
    1: {"name": "Blue (B02)", "wavelength": "455-515 nm", "role": "Atmospheric scattering, water penetration"},
    2: {"name": "Green (B03)", "wavelength": "500-590 nm", "role": "Vegetation peak reflectance"},
    3: {"name": "Red (B04)", "wavelength": "590-670 nm", "role": "Chlorophyll absorption, soil contrast"},
    4: {"name": "Narrow NIR (B8A)", "wavelength": "845-885 nm", "role": "Canopy cellular structure, water absorption"},
}


def load_4band(tif_path: str | Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Load a 4-band GeoTIFF and return (float32 array shape (4, H, W), profile dict).
    """
    tif_path = Path(tif_path)
    if not tif_path.exists():
        raise FileNotFoundError(f"GeoTIFF file not found: {tif_path}")

    with rasterio.open(tif_path) as src:
        arr = src.read()  # (bands, H, W)
        profile = src.profile.copy()
        if profile.get("count", 0) != 4 and arr.shape[0] != 4:
            raise ValueError(f"Expected 4 bands, got {arr.shape[0]} in {tif_path}")

    return arr.astype(np.float32), profile


def percentile_stretch(arr: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """
    Apply robust percentile linear stretch to [0, 1] per band.
    """
    out = arr.astype(np.float32).copy()
    if out.ndim == 2:
        valid = out[np.isfinite(out) & (out > 0)]
        if valid.size == 0:
            return np.zeros_like(out)
        p_lo = np.percentile(valid, low)
        p_hi = np.percentile(valid, high)
        if p_hi > p_lo:
            return np.clip((out - p_lo) / (p_hi - p_lo), 0.0, 1.0)
        return np.zeros_like(out)

    for b in range(out.shape[0]):
        band = out[b]
        valid = band[np.isfinite(band) & (band > 0)]
        if valid.size > 0:
            p_lo = np.percentile(valid, low)
            p_hi = np.percentile(valid, high)
            if p_hi > p_lo:
                out[b] = np.clip((band - p_lo) / (p_hi - p_lo), 0.0, 1.0)
            else:
                out[b] = 0.0
        else:
            out[b] = 0.0
    return out


def make_natural_rgb(bands_4: np.ndarray) -> np.ndarray:
    """
    Create Natural RGB composite (H, W, 3) in [0, 1].
    Red = B04 (band idx 2), Green = B03 (band idx 1), Blue = B02 (band idx 0).
    Note: Does NOT contain NIR.
    """
    rgb = bands_4[[2, 1, 0], :, :]
    stretched = percentile_stretch(rgb)
    return stretched.transpose(1, 2, 0)


def make_cir_composite(bands_4: np.ndarray) -> np.ndarray:
    """
    Create False-colour CIR (Colour-Infrared) composite (H, W, 3) in [0, 1].
    Red = Narrow NIR (B8A, band idx 3) -> Vigorous vegetation appears bright red/magenta
    Green = Red (B04, band idx 2) -> Bare soil/urban appears cyan/greenish-grey
    Blue = Green (B03, band idx 1) -> Water absorbs NIR and appears dark blue/black
    """
    cir = bands_4[[3, 2, 1], :, :]
    stretched = percentile_stretch(cir)
    return stretched.transpose(1, 2, 0)


def compute_ndvi(bands_4: np.ndarray) -> np.ndarray:
    """
    Compute Normalized Difference Vegetation Index:
    NDVI = (NIR - Red) / (NIR + Red)
    Returns (H, W) float32 in [-1, 1], NaN where denominator <= 0.
    """
    nir = bands_4[3].astype(np.float32)
    red = bands_4[2].astype(np.float32)
    denom = nir + red
    with np.errstate(divide='ignore', invalid='ignore'):
        ndvi = np.where(denom > 0, (nir - red) / denom, np.nan)
    return np.clip(ndvi, -1.0, 1.0)


def colorize_ndvi(ndvi: np.ndarray, cmap_name: str = "RdYlGn") -> np.ndarray:
    """
    Convert 2D float NDVI array into an RGB image (H, W, 3) in [0, 1] using standard RdYlGn colormap.
    Values normalized between [-0.2, 0.9].
    """
    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=-0.2, vmax=0.9, clip=True)
    rgba = cmap(norm(ndvi))
    return rgba[:, :, :3]


def generate_multispectral_plate(
    before_tif: str | Path,
    after_tif: str | Path,
    output_png: str | Path,
    pair_id: str,
    before_date: str,
    after_date: str,
    aoi_id: str = "",
    title_extra: str = "",
) -> Path:
    """
    Generate a 2x3 comprehensive visual plate for Vision LLMs and human inspection:
    Top Row: Earlier Date  [Natural RGB | False-colour CIR | NDVI Map]
    Bottom Row: Later Date [Natural RGB | False-colour CIR | NDVI Map]

    Annotates:
      - Band assignments for each view
      - Acquisition dates
      - Scale and resolution (3.0 m GSD)
      - Distinct visual markers
    """
    output_png = Path(output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)

    arr_before, _ = load_4band(before_tif)
    arr_after, _ = load_4band(after_tif)

    rgb_before = make_natural_rgb(arr_before)
    cir_before = make_cir_composite(arr_before)
    ndvi_before = compute_ndvi(arr_before)

    rgb_after = make_natural_rgb(arr_after)
    cir_after = make_cir_composite(arr_after)
    ndvi_after = compute_ndvi(arr_after)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)

    # Top row: Earlier
    axes[0, 0].imshow(rgb_before)
    axes[0, 0].set_title(f"Earlier ({before_date})\nNatural RGB (Red:B4, Green:B3, Blue:B2)", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cir_before)
    axes[0, 1].set_title(f"Earlier ({before_date})\nFalse-Colour CIR (Red:NIR, Green:Red, Blue:Green)", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")

    im_ndvi0 = axes[0, 2].imshow(ndvi_before, cmap="RdYlGn", vmin=-0.2, vmax=0.9)
    axes[0, 2].set_title(f"Earlier ({before_date})\nNDVI: (NIR-Red)/(NIR+Red)", fontsize=11, fontweight="bold")
    axes[0, 2].axis("off")
    cbar0 = fig.colorbar(im_ndvi0, ax=axes[0, 2], fraction=0.046, pad=0.04)
    cbar0.ax.tick_params(labelsize=8)

    # Bottom row: Later
    axes[1, 0].imshow(rgb_after)
    axes[1, 0].set_title(f"Later ({after_date})\nNatural RGB (Red:B4, Green:B3, Blue:B2)", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(cir_after)
    axes[1, 1].set_title(f"Later ({after_date})\nFalse-Colour CIR (Red:NIR, Green:Red, Blue:Green)", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    im_ndvi1 = axes[1, 2].imshow(ndvi_after, cmap="RdYlGn", vmin=-0.2, vmax=0.9)
    axes[1, 2].set_title(f"Later ({after_date})\nNDVI: (NIR-Red)/(NIR+Red)", fontsize=11, fontweight="bold")
    axes[1, 2].axis("off")
    cbar1 = fig.colorbar(im_ndvi1, ax=axes[1, 2], fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=8)

    # Global title & caption
    heading = f"Pipeline ROW Monitoring – Multimodal Multi-Spectral Comparison\nAOI: {aoi_id} | Pair: {pair_id} {title_extra}"
    fig.suptitle(heading, fontsize=13, fontweight="bold", y=1.02)

    plt.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_png


def compute_label_transitions(
    label_before_path: str | Path,
    label_after_path: str | Path
) -> Dict[str, Any]:
    """
    Compare semantic land-cover labels (classes 0-6) between two dates.
    Returns transition statistics and dominant land-cover changes.
    """
    p_before = Path(label_before_path)
    p_after = Path(label_after_path)

    if not p_before.exists() or not p_after.exists():
        return {"status": "labels_not_found"}

    with rasterio.open(p_before) as s1, rasterio.open(p_after) as s2:
        m1 = s1.read(1)
        m2 = s2.read(1)

    if m1.shape != m2.shape:
        return {"status": "shape_mismatch"}

    total_pixels = int(m1.size)
    unchanged_pixels = int(np.sum(m1 == m2))
    changed_pixels = total_pixels - unchanged_pixels

    # Count transitions
    transitions = {}
    for c1 in np.unique(m1):
        for c2 in np.unique(m2):
            count = int(np.sum((m1 == c1) & (m2 == c2)))
            if count > 0 and c1 != c2:
                name1 = LC_PALETTE.get(c1, (None, f"Class {c1}"))[1]
                name2 = LC_PALETTE.get(c2, (None, f"Class {c2}"))[1]
                key = f"{name1} -> {name2}"
                pct = round(100.0 * count / total_pixels, 2)
                transitions[key] = {"pixel_count": count, "percentage": pct}

    return {
        "status": "success",
        "total_pixels": total_pixels,
        "unchanged_pct": round(100.0 * unchanged_pixels / total_pixels, 2),
        "changed_pct": round(100.0 * changed_pixels / total_pixels, 2),
        "transitions": dict(sorted(transitions.items(), key=lambda x: x[1]["pixel_count"], reverse=True)),
    }

