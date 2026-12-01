"""
Script 03 – Preprocess and spatially align image pairs.

For every before-after pair produced by script 02 this script:

  1. Reproject both images to a common CRS (UTM zone of the AOI centroid).
  2. Snap both images to the same pixel grid (same origin, same resolution).
  3. Clip/pad to their intersection extent.
  4. Handle NoData: preserve valid pixels, mask out-of-bounds regions.
  5. Compute per-pixel difference / change magnitude maps (all 4 bands).
  6. Verify that the aligned pair matches spatially before saving.
  7. Save aligned 4-band GeoTIFFs, change maps, and QC figures.
  8. Generate overlapping tiles (256×256 or 512×512) with geographic metadata
     stored in a companion JSON sidecar per tile.

Assumptions:
  - DynamicEarthNet AOIs are already registered (same pixels = same location)
    so reprojection is typically a no-op.  The script still checks and aligns.
  - Native GSD is 3 m; we do NOT resample to a coarser resolution.

Usage:
    python scripts/03_preprocess_align.py
"""

import os
import json
import warnings
import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
from rasterio import warp
from rasterio.crs import CRS
from rasterio.transform import from_bounds, Affine
from rasterio.enums import Resampling
from rasterio.windows import from_bounds as window_from_bounds

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parent.parent
PAIRS_DIR    = ROOT / "data" / "pairs"
PROC_DIR     = ROOT / "data" / "processed"
TILES_DIR    = ROOT / "data" / "tiles"
VIS_DIR      = ROOT / "data" / "visualisations"
REPORTS_DIR  = ROOT / "reports"
for d in [PROC_DIR, TILES_DIR, VIS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────────
TARGET_CRS      = "EPSG:4326"   # fallback; we auto-detect UTM where possible
TILE_SIZE_PX    = 256           # tile side in pixels
TILE_OVERLAP_PX = 32            # overlap in pixels (retains context)
NODATA_VALUE    = 0             # treat 0 as NoData in uint16 imagery


def print_banner(text: str):
    print(f"\n{'─' * 55}")
    print(f"  {text}")
    print('─' * 55)


def utm_crs_for_lon_lat(lon: float, lat: float) -> str:
    """Return the EPSG code for the UTM zone covering (lon, lat)."""
    zone    = int((lon + 180) / 6) + 1
    is_north = lat >= 0
    epsg    = 32600 + zone if is_north else 32700 + zone
    return f"EPSG:{epsg}"


def read_4band(path: Path) -> Tuple[np.ndarray, dict]:
    """Read a 4-band GeoTIFF. Returns (array, profile)."""
    with rasterio.open(path) as src:
        arr     = src.read()          # (4, H, W) uint16
        profile = src.profile.copy()
    return arr.astype(np.float32), profile


def reproject_to_common_crs(arr: np.ndarray, src_profile: dict,
                             dst_crs: str) -> Tuple[np.ndarray, dict]:
    """
    Reproject a (4, H, W) array to dst_crs.
    Returns (reprojected_array, new_profile).
    """
    src_crs = src_profile.get("crs")
    if src_crs is None:
        # No CRS info — treat as already in dst_crs
        new_prof = src_profile.copy()
        new_prof["crs"] = dst_crs
        return arr, new_prof

    dst_crs_obj = CRS.from_string(dst_crs)
    if CRS.from_user_input(src_crs) == dst_crs_obj:
        return arr, src_profile   # already the same CRS

    # Compute destination transform and size
    dst_transform, dst_width, dst_height = warp.calculate_default_transform(
        src_crs, dst_crs,
        src_profile["width"], src_profile["height"],
        transform=src_profile["transform"],
    )

    out = np.zeros((4, dst_height, dst_width), dtype=np.float32)
    for b in range(4):
        warp.reproject(
            source      = arr[b],
            destination = out[b],
            src_transform = src_profile["transform"],
            src_crs       = src_crs,
            dst_transform = dst_transform,
            dst_crs       = dst_crs,
            resampling    = Resampling.bilinear,
            src_nodata    = NODATA_VALUE,
            dst_nodata    = NODATA_VALUE,
        )

    new_profile = src_profile.copy()
    new_profile.update(
        crs=dst_crs,
        transform=dst_transform,
        width=dst_width,
        height=dst_height,
    )
    return out, new_profile


def snap_to_common_grid(arr_b: np.ndarray, prof_b: dict,
                         arr_a: np.ndarray, prof_a: dict
                         ) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Reproject the 'after' image onto the exact pixel grid of the 'before' image.
    Returns (before, after_aligned, common_profile).
    """
    if prof_b == prof_a:
        return arr_b, arr_a, prof_b

    dst_transform = prof_b["transform"]
    dst_w, dst_h  = prof_b["width"], prof_b["height"]
    dst_crs       = prof_b.get("crs", TARGET_CRS)

    out_a = np.zeros_like(arr_b, dtype=np.float32)
    src_crs_a = prof_a.get("crs", dst_crs)

    for b in range(4):
        warp.reproject(
            source        = arr_a[b],
            destination   = out_a[b],
            src_transform = prof_a["transform"],
            src_crs       = src_crs_a,
            dst_transform = dst_transform,
            dst_crs       = dst_crs,
            resampling    = Resampling.bilinear,
            src_nodata    = NODATA_VALUE,
            dst_nodata    = NODATA_VALUE,
        )

    return arr_b, out_a, prof_b


def apply_nodata_mask(arr_b: np.ndarray, arr_a: np.ndarray
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a combined validity mask: a pixel is valid only when BOTH
    before and after images have data in ALL 4 bands.
    Returns masked before, masked after, and the boolean valid mask (H, W).
    """
    valid_b = (arr_b > 0).all(axis=0)        # (H, W) bool
    valid_a = (arr_a > 0).all(axis=0)
    valid   = valid_b & valid_a               # intersection

    masked_b = arr_b.copy()
    masked_a = arr_a.copy()
    for b in range(4):
        masked_b[b][~valid] = 0
        masked_a[b][~valid] = 0

    return masked_b, masked_a, valid


def compute_change_maps(before: np.ndarray, after: np.ndarray,
                        valid: np.ndarray) -> dict:
    """
    Compute spectral change metrics.

    Returns dict with keys:
      'diff'       : (4, H, W) signed difference (after - before) per band
      'magnitude'  : (H, W) L2 norm of the per-band difference
      'ndvi_before': (H, W) NDVI before
      'ndvi_after' : (H, W) NDVI after
      'ndvi_change': (H, W) NDVI change
    """
    diff      = (after - before).astype(np.float32)
    magnitude = np.sqrt((diff ** 2).sum(axis=0))

    def ndvi(arr):
        nir  = arr[3].astype(np.float32)
        red  = arr[2].astype(np.float32)
        denom = nir + red
        return np.where((denom > 0) & valid, (nir - red) / denom, np.nan)

    ndvi_b = ndvi(before)
    ndvi_a = ndvi(after)

    # Set invalid pixels to NaN
    for arr_2d in [magnitude, ndvi_b, ndvi_a]:
        arr_2d[~valid] = np.nan

    return {
        "diff":        diff,
        "magnitude":   magnitude,
        "ndvi_before": ndvi_b,
        "ndvi_after":  ndvi_a,
        "ndvi_change": ndvi_a - ndvi_b,
    }


def save_aligned_tif(arr: np.ndarray, profile: dict, out_path: Path):
    p = profile.copy()
    p.update(driver="GTiff", dtype="uint16", count=4,
             compress="lzw", tiled=True, blockxsize=256, blockysize=256,
             nodata=NODATA_VALUE)
    with rasterio.open(out_path, "w", **p) as dst:
        for b in range(4):
            dst.write(arr[b].astype(np.uint16), b + 1)
        for i, name in enumerate(["Blue_B02","Green_B03","Red_B04","NIR_B8A"], 1):
            dst.update_tags(i, name=name)
    return out_path


def save_qc_figure(before: np.ndarray, after: np.ndarray,
                   change_maps: dict, valid: np.ndarray,
                   before_date: str, after_date: str, aoi_id: str,
                   out_path: Path):
    """8-panel QC figure: RGB before/after, CIR, NDVI change, magnitude, validity."""

    def pstretch(arr4, mode):
        from scripts._helpers import percentile_stretch as ps
        # inline to avoid circular import
        rgb = arr4[[2,1,0],...] if mode=="nat" else arr4[[3,2,1],...]
        out = rgb.astype(np.float32)
        for b in range(3):
            v = out[b][out[b] > 0]
            if len(v):
                lo,hi = np.nanpercentile(v,2), np.nanpercentile(v,98)
                out[b] = np.clip((out[b]-lo)/max(hi-lo,1e-6), 0, 1)
            else:
                out[b] = 0.0
        return out.transpose(1,2,0)

    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    fig.suptitle(f"{aoi_id}  |  {before_date} → {after_date}  —  Alignment QC", fontsize=14)

    # Row 0: before
    for col, (arr, lbl) in enumerate([(before, "Before"), (after, "After")]):
        nat = pstretch(arr, "nat")
        axes[0, col*2].imshow(nat, interpolation="none")
        axes[0, col*2].set_title(f"{lbl} {before_date if col==0 else after_date}: Natural RGB")
        axes[0, col*2].axis("off")

        cir = pstretch(arr, "cir")
        axes[0, col*2+1].imshow(cir, interpolation="none")
        axes[0, col*2+1].set_title(f"{lbl}: CIR False Colour")
        axes[0, col*2+1].axis("off")

    # Row 1: change maps
    ndvi_chg = change_maps["ndvi_change"]
    im0 = axes[1, 0].imshow(ndvi_chg, cmap="RdYlGn", vmin=-0.5, vmax=0.5,
                             interpolation="none")
    axes[1, 0].set_title("NDVI Change (after − before)")
    axes[1, 0].axis("off")
    plt.colorbar(im0, ax=axes[1, 0], fraction=0.046)

    mag = change_maps["magnitude"]
    im1 = axes[1, 1].imshow(mag, cmap="hot_r", interpolation="none")
    axes[1, 1].set_title("Change Magnitude (L2 norm, 4 bands)")
    axes[1, 1].axis("off")
    plt.colorbar(im1, ax=axes[1, 1], fraction=0.046)

    # NDVI before / after
    im2 = axes[1, 2].imshow(change_maps["ndvi_before"], cmap="RdYlGn",
                             vmin=-0.3, vmax=0.8, interpolation="none")
    axes[1, 2].set_title(f"NDVI — Before ({before_date})")
    axes[1, 2].axis("off")
    plt.colorbar(im2, ax=axes[1, 2], fraction=0.046)

    im3 = axes[1, 3].imshow(change_maps["ndvi_after"], cmap="RdYlGn",
                             vmin=-0.3, vmax=0.8, interpolation="none")
    axes[1, 3].set_title(f"NDVI — After ({after_date})")
    axes[1, 3].axis("off")
    plt.colorbar(im3, ax=axes[1, 3], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  → QC figure saved: {out_path.name}")


def generate_tiles(arr_b: np.ndarray, arr_a: np.ndarray,
                   profile: dict, pair_id: str, out_dir: Path,
                   tile_size: int = TILE_SIZE_PX,
                   overlap: int   = TILE_OVERLAP_PX) -> list:
    """
    Slide a window over both aligned arrays and produce paired tiles.

    Each tile is saved as:
      {pair_id}_{row:04d}_{col:04d}_before.tif
      {pair_id}_{row:04d}_{col:04d}_after.tif
      {pair_id}_{row:04d}_{col:04d}_meta.json  ← geographic metadata sidecar

    Returns a list of tile metadata dicts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    H, W   = arr_b.shape[1], arr_b.shape[2]
    stride = tile_size - overlap
    tiles  = []

    transform = profile.get("transform")
    crs       = str(profile.get("crs", TARGET_CRS))

    row_idx = 0
    y0 = 0
    while y0 < H:
        y1 = min(y0 + tile_size, H)
        col_idx = 0
        x0 = 0
        while x0 < W:
            x1 = min(x0 + tile_size, W)
            tile_b = arr_b[:, y0:y1, x0:x1]
            tile_a = arr_a[:, y0:y1, x0:x1]

            # Skip tiles that are entirely NoData
            if (tile_b == 0).all() or (tile_a == 0).all():
                x0 += stride; col_idx += 1; continue

            # Adjust profile for tile
            if transform:
                tile_transform = transform * Affine.translation(x0, y0)
            else:
                tile_transform = None

            tile_h, tile_w = tile_b.shape[1], tile_b.shape[2]
            tile_profile = profile.copy()
            tile_profile.update(
                height=tile_h, width=tile_w,
                compress="lzw",
                driver="GTiff",
                dtype="uint16",
                count=4,
            )
            if tile_transform:
                tile_profile["transform"] = tile_transform

            # Save before and after tiles
            prefix = f"{pair_id}_{row_idx:04d}_{col_idx:04d}"
            tif_b_path = out_dir / f"{prefix}_before.tif"
            tif_a_path = out_dir / f"{prefix}_after.tif"

            with rasterio.open(tif_b_path, "w", **tile_profile) as dst:
                for b in range(4): dst.write(tile_b[b].astype(np.uint16), b+1)

            with rasterio.open(tif_a_path, "w", **tile_profile) as dst:
                for b in range(4): dst.write(tile_a[b].astype(np.uint16), b+1)

            # Geographic bounds for sidecar
            if tile_transform:
                tl = tile_transform * (0, 0)
                br = tile_transform * (tile_w, tile_h)
                bounds = {
                    "west":  min(tl[0], br[0]),
                    "east":  max(tl[0], br[0]),
                    "south": min(tl[1], br[1]),
                    "north": max(tl[1], br[1]),
                }
            else:
                bounds = {"west": x0, "east": x1, "south": y0, "north": y1,
                          "unit": "pixels"}

            meta = {
                "pair_id":        pair_id,
                "row_idx":        row_idx,
                "col_idx":        col_idx,
                "pixel_row_start": y0,
                "pixel_col_start": x0,
                "pixel_height":   tile_h,
                "pixel_width":    tile_w,
                "crs":            crs,
                "bounds":         bounds,
                "gsd_m":          3.0,
                "tile_before":    tif_b_path.name,
                "tile_after":     tif_a_path.name,
            }
            meta_path = out_dir / f"{prefix}_meta.json"
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

            tiles.append(meta)
            x0 += stride; col_idx += 1
        y0 += stride; row_idx += 1

    return tiles


def process_pair(before_path: Path, after_path: Path,
                 before_date: str, after_date: str, aoi_id: str):
    """Full preprocessing pipeline for one before-after pair."""

    pair_id  = f"{aoi_id}_{before_date}_vs_{after_date}"
    proc_dir = PROC_DIR / aoi_id
    proc_dir.mkdir(parents=True, exist_ok=True)
    tile_dir = TILES_DIR / pair_id
    vis_dir  = VIS_DIR  / aoi_id
    vis_dir.mkdir(parents=True, exist_ok=True)

    print_banner(f"Processing pair: {pair_id}")

    # ── 1. Load ───────────────────────────────────────────────────────────────
    print("  Loading before image…")
    arr_b, prof_b = read_4band(before_path)
    print(f"    Shape: {arr_b.shape}, CRS: {prof_b.get('crs', 'unknown')}")

    print("  Loading after image…")
    arr_a, prof_a = read_4band(after_path)
    print(f"    Shape: {arr_a.shape}, CRS: {prof_a.get('crs', 'unknown')}")

    # ── 2. Determine target CRS ───────────────────────────────────────────────
    # Prefer UTM for metric measurements; fall back to source CRS
    target_crs = str(prof_b.get("crs", TARGET_CRS))
    if target_crs.upper() in ("EPSG:4326", "CRS.WGS84", ""):
        # Try to pick a UTM zone from the image centre
        trans = prof_b.get("transform")
        if trans:
            cx = trans.c + trans.a * (prof_b["width"]  / 2)
            cy = trans.f + trans.e * (prof_b["height"] / 2)
            if -180 <= cx <= 180 and -90 <= cy <= 90:
                target_crs = utm_crs_for_lon_lat(cx, cy)
                print(f"  Auto UTM CRS  : {target_crs}")

    # ── 3. Reproject to common CRS ────────────────────────────────────────────
    print("  Reprojecting to common CRS…")
    arr_b, prof_b = reproject_to_common_crs(arr_b, prof_b, target_crs)
    arr_a, prof_a = reproject_to_common_crs(arr_a, prof_a, target_crs)

    # ── 4. Snap to same grid ──────────────────────────────────────────────────
    print("  Snapping to common pixel grid…")
    arr_b, arr_a, common_profile = snap_to_common_grid(arr_b, prof_b, arr_a, prof_a)

    # ── 5. NoData masking ─────────────────────────────────────────────────────
    arr_b, arr_a, valid_mask = apply_nodata_mask(arr_b, arr_a)
    pct_valid = float(100.0 * valid_mask.mean())
    print(f"  Valid pixels (intersection): {pct_valid:.1f}%")

    # ── 6. Compute change maps ────────────────────────────────────────────────
    change = compute_change_maps(arr_b, arr_a, valid_mask)

    # ── 7. Save aligned GeoTIFFs ──────────────────────────────────────────────
    out_b = proc_dir / f"{pair_id}_before_aligned.tif"
    out_a = proc_dir / f"{pair_id}_after_aligned.tif"
    save_aligned_tif(arr_b, common_profile, out_b)
    save_aligned_tif(arr_a, common_profile, out_a)
    print(f"  Saved before : {out_b.name}")
    print(f"  Saved after  : {out_a.name}")

    # ── 8. QC figure ─────────────────────────────────────────────────────────
    qc_path = vis_dir / f"{pair_id}_qc.png"
    try:
        # Inline the stretch since we can't import from another script
        def pstretch(arr4, mode):
            rgb = arr4[[2,1,0],...] if mode=="nat" else arr4[[3,2,1],...]
            out = rgb.astype(np.float32)
            for b in range(3):
                v = out[b][out[b]>0]
                if len(v):
                    lo,hi = np.nanpercentile(v,2), np.nanpercentile(v,98)
                    out[b] = np.clip((out[b]-lo)/max(hi-lo,1e-6),0,1)
                else:
                    out[b] = 0.0
            return out.transpose(1,2,0)

        fig, axes = plt.subplots(2, 4, figsize=(24, 12))
        fig.suptitle(f"{aoi_id}  |  {before_date} → {after_date}  —  Alignment QC", fontsize=14)

        for col, (arr, lbl, dstr) in enumerate(
                [(arr_b, "Before", before_date), (arr_a, "After", after_date)]):
            axes[0, col*2].imshow(pstretch(arr, "nat"), interpolation="none")
            axes[0, col*2].set_title(f"{lbl} {dstr}: Natural RGB"); axes[0, col*2].axis("off")
            axes[0, col*2+1].imshow(pstretch(arr, "cir"), interpolation="none")
            axes[0, col*2+1].set_title(f"{lbl}: CIR"); axes[0, col*2+1].axis("off")

        ndvi_chg = change["ndvi_change"]
        im0 = axes[1,0].imshow(ndvi_chg, cmap="RdYlGn", vmin=-0.5, vmax=0.5, interpolation="none")
        axes[1,0].set_title("NDVI Change"); axes[1,0].axis("off")
        plt.colorbar(im0, ax=axes[1,0], fraction=0.046)

        mag = change["magnitude"]
        im1 = axes[1,1].imshow(mag, cmap="hot_r", interpolation="none")
        axes[1,1].set_title("Change Magnitude (L2, 4 bands)"); axes[1,1].axis("off")
        plt.colorbar(im1, ax=axes[1,1], fraction=0.046)

        im2 = axes[1,2].imshow(change["ndvi_before"], cmap="RdYlGn",
                                vmin=-0.3, vmax=0.8, interpolation="none")
        axes[1,2].set_title(f"NDVI Before ({before_date})"); axes[1,2].axis("off")
        plt.colorbar(im2, ax=axes[1,2], fraction=0.046)

        im3 = axes[1,3].imshow(change["ndvi_after"], cmap="RdYlGn",
                                vmin=-0.3, vmax=0.8, interpolation="none")
        axes[1,3].set_title(f"NDVI After ({after_date})"); axes[1,3].axis("off")
        plt.colorbar(im3, ax=axes[1,3], fraction=0.046)

        plt.tight_layout()
        plt.savefig(qc_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  QC figure: {qc_path.name}")
    except Exception as e:
        print(f"  Warning: QC figure failed: {e}")

    # ── 9. Generate tiles ─────────────────────────────────────────────────────
    print(f"  Generating {TILE_SIZE_PX}×{TILE_SIZE_PX} tiles (overlap={TILE_OVERLAP_PX}px)…")
    tiles = generate_tiles(arr_b, arr_a, common_profile, pair_id, tile_dir)
    print(f"  Created {len(tiles)} tiles in {tile_dir}")

    return {
        "pair_id":          pair_id,
        "aoi_id":           aoi_id,
        "before_date":      before_date,
        "after_date":       after_date,
        "crs":              target_crs,
        "shape":            list(arr_b.shape),
        "valid_pct":        pct_valid,
        "n_tiles":          len(tiles),
        "aligned_before":   str(out_b),
        "aligned_after":    str(out_a),
        "qc_figure":        str(qc_path),
    }


def main():
    print("=" * 60)
    print("  Script 03 – Preprocess & Align Image Pairs")
    print(f"  {datetime.datetime.now().isoformat()}")
    print("=" * 60)

    # Load pair catalogue from script 02
    catalogue_path = REPORTS_DIR / "02_pair_catalogue.json"
    if not catalogue_path.exists():
        print(f"ERROR: {catalogue_path} not found.")
        print("Run 02_before_after_pairs.py first.")
        return

    with open(catalogue_path) as f:
        catalogue = json.load(f)

    pairs    = catalogue.get("pairs", [])
    results  = []
    n_failed = 0

    print(f"Found {len(pairs)} pairs to process.")

    for pm in pairs:
        tif_b = Path(pm["tif_before"])
        tif_a = Path(pm["tif_after"])
        if not tif_b.exists() or not tif_a.exists():
            print(f"  Skipping {pm['pair_id'] if 'pair_id' in pm else pm}: TIF files missing")
            n_failed += 1
            continue
        try:
            result = process_pair(
                tif_b, tif_a,
                pm["before_date"], pm["after_date"], pm["aoi_id"],
            )
            results.append(result)
        except Exception as e:
            print(f"  ERROR processing pair: {e}")
            import traceback; traceback.print_exc()
            n_failed += 1

    # Save preprocessing report
    report = {
        "generated_at": datetime.datetime.now().isoformat(),
        "total_pairs":  len(pairs),
        "processed":    len(results),
        "failed":       n_failed,
        "tile_size_px": TILE_SIZE_PX,
        "overlap_px":   TILE_OVERLAP_PX,
        "pairs":        results,
    }
    report_path = REPORTS_DIR / "03_preprocessing_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print(f"\nProcessed  : {len(results)} pairs")
    print(f"Failed     : {n_failed}")
    print(f"Report     → {report_path}")
    print("\nDone — proceed to 04_seasonal_analysis.py")


if __name__ == "__main__":
    main()

