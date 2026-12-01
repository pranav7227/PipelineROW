"""
Script 01 – Inspect and Visualise DynamicEarthNet imagery.

For each downloaded AOI this script creates:
  1. Natural-colour RGB composite  (Red=B04, Green=B03, Blue=B02)
  2. False-colour CIR composite    (Red=NIR/B8A, Green=B04, Blue=B03)
  3. Individual band greyscale panels
  4. NDVI map                      (NIR − Red) / (NIR + Red)
  5. Land-cover label map (if available)
  6. Multi-date panel showing the same AOI across N dates

Images are always visualised from the original 4-band uint16 data.
No band is discarded. RGB rendering is a display-only operation.

Usage:
    python scripts/01_inspect_visualise.py
"""

import json
import warnings
import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import rasterio

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
DATA_RAW  = ROOT / "data" / "raw"
VIS_DIR   = ROOT / "data" / "visualisations"
VIS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Land-cover palette ─────────────────────────────────────────────────────────
LC_PALETTE = {
    0:   ("#808080", "Impervious"),
    1:   ("#FFD700", "Agriculture"),
    2:   ("#228B22", "Forest / Vegetation"),
    3:   ("#40E0D0", "Wetlands"),
    4:   ("#D2B48C", "Bare soil"),
    5:   ("#1E90FF", "Water"),
    6:   ("#FFFFFF", "Snow / Ice"),
    255: ("#000000", "No data"),
}

BAND_NAMES  = ["Blue (B02)", "Green (B03)", "Red (B04)", "NIR (B8A)"]
BAND_CMAPS  = ["Blues_r",    "Greens_r",    "Reds_r",    "YlOrRd_r"]


def percentile_stretch(arr: np.ndarray, low=2, high=98) -> np.ndarray:
    """
    Percentile linear stretch to [0, 1].
    Works per-band if arr.ndim == 3 (bands, H, W) or for a 2-D array.
    """
    out = arr.astype(np.float32).copy()
    if out.ndim == 2:
        p_lo = np.nanpercentile(out, low)
        p_hi = np.nanpercentile(out, high)
        if p_hi > p_lo:
            out = np.clip((out - p_lo) / (p_hi - p_lo), 0, 1)
        else:
            out = np.zeros_like(out)
        return out
    # per-band stretch
    for b in range(out.shape[0]):
        band = out[b]
        p_lo = np.nanpercentile(band[band > 0], low) if np.any(band > 0) else 0
        p_hi = np.nanpercentile(band[band > 0], high) if np.any(band > 0) else 1
        if p_hi > p_lo:
            out[b] = np.clip((band - p_lo) / (p_hi - p_lo), 0, 1)
        else:
            out[b] = 0.0
    return out


def make_rgb(bands_4: np.ndarray, mode: str = "natural") -> np.ndarray:
    """
    Create an RGB display array from a (4, H, W) uint16 array.

    mode:
      'natural' – R=B04, G=B03, B=B02
      'cir'     – R=B8A,  G=B04, B=B03   (Colour-Infrared / False-colour)
    """
    if mode == "natural":
        rgb = bands_4[[2, 1, 0], ...]     # R=Red, G=Green, B=Blue
    elif mode == "cir":
        rgb = bands_4[[3, 2, 1], ...]     # R=NIR, G=Red,   B=Green
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return percentile_stretch(rgb).transpose(1, 2, 0)   # (H, W, 3)


def compute_ndvi(bands_4: np.ndarray) -> np.ndarray:
    """
    NDVI = (NIR - Red) / (NIR + Red)
    Returns a float32 array in [-1, 1], NaN where invalid.
    """
    nir  = bands_4[3].astype(np.float32)
    red  = bands_4[2].astype(np.float32)
    denom = nir + red
    ndvi  = np.where(denom > 0, (nir - red) / denom, np.nan)
    return ndvi.astype(np.float32)


def load_4band(tif_path: Path) -> tuple[np.ndarray, dict]:
    """Load a 4-band GeoTIFF and return (array shape (4,H,W), profile)."""
    with rasterio.open(tif_path) as src:
        arr     = src.read()          # (bands, H, W)
        profile = src.profile.copy()
        if profile["count"] != 4:
            raise ValueError(f"Expected 4 bands, got {profile['count']} in {tif_path}")
    return arr.astype(np.float32), profile


def lc_cmap_norm():
    """Return a discrete colormap and norm for land-cover labels."""
    class_ids  = sorted(k for k in LC_PALETTE if k != 255)
    colors     = [LC_PALETTE[c][0] for c in class_ids]
    cmap       = mcolors.ListedColormap(colors)
    bounds     = class_ids + [class_ids[-1] + 1]
    norm       = mcolors.BoundaryNorm(bounds, cmap.N)
    patches    = [mpatches.Patch(color=LC_PALETTE[c][0], label=LC_PALETTE[c][1])
                  for c in class_ids]
    return cmap, norm, patches


def save_band_panels(arr: np.ndarray, aoi_id: str, date_str: str, out_dir: Path):
    """
    4-panel figure showing each spectral band individually.
    arr: (4, H, W) float32
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"{aoi_id}  |  {date_str}  –  Individual Spectral Bands", fontsize=13, y=1.01)

    for b, (ax, bname, cmap) in enumerate(zip(axes, BAND_NAMES, BAND_CMAPS)):
        band = percentile_stretch(arr[b])
        im = ax.imshow(band, cmap=cmap, interpolation="none")
        ax.set_title(bname, fontsize=11)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Reflectance (norm.)")

    plt.tight_layout()
    out_path = out_dir / f"{aoi_id}_{date_str}_bands.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved band panel: {out_path.name}")
    return out_path


def save_composite_panel(arr: np.ndarray, aoi_id: str, date_str: str, out_dir: Path,
                         lc_arr: np.ndarray | None = None):
    """
    5-panel figure: natural RGB, CIR, NDVI, (optional) label, blank.
    arr: (4, H, W) float32
    lc_arr: (H, W) uint8 or None
    """
    ncols = 4 if lc_arr is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6))
    fig.suptitle(f"{aoi_id}  |  {date_str}  –  Composites", fontsize=13, y=1.01)

    # Natural colour
    rgb_nat = make_rgb(arr.astype(np.uint16), mode="natural")
    axes[0].imshow(rgb_nat, interpolation="none")
    axes[0].set_title("Natural Colour (RGB = B04/B03/B02)", fontsize=10)
    axes[0].axis("off")

    # CIR false colour
    rgb_cir = make_rgb(arr.astype(np.uint16), mode="cir")
    axes[1].imshow(rgb_cir, interpolation="none")
    axes[1].set_title("False-Colour CIR (RGB = B8A/B04/B03)", fontsize=10)
    axes[1].axis("off")

    # NDVI
    ndvi = compute_ndvi(arr)
    im_ndvi = axes[2].imshow(ndvi, cmap="RdYlGn", vmin=-0.3, vmax=0.8, interpolation="none")
    axes[2].set_title("NDVI  (NIR−Red)/(NIR+Red)", fontsize=10)
    axes[2].axis("off")
    plt.colorbar(im_ndvi, ax=axes[2], fraction=0.046, pad=0.04)

    # Land-cover labels
    if lc_arr is not None:
        cmap, norm, patches = lc_cmap_norm()
        axes[3].imshow(lc_arr, cmap=cmap, norm=norm, interpolation="none")
        axes[3].set_title("Land-Cover Labels", fontsize=10)
        axes[3].axis("off")
        axes[3].legend(handles=patches, loc="lower right",
                       fontsize=7, framealpha=0.8, ncol=1)

    plt.tight_layout()
    out_path = out_dir / f"{aoi_id}_{date_str}_composites.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved composite panel: {out_path.name}")
    return out_path


def save_multidate_panel(images_dict: dict, aoi_id: str, out_dir: Path):
    """
    Show natural-colour and CIR for the same AOI at multiple dates.
    images_dict: {date_str: np.ndarray shape (4, H, W)}
    """
    dates = sorted(images_dict.keys())
    nd    = len(dates)
    if nd == 0:
        return

    fig, axes = plt.subplots(2, nd, figsize=(6 * nd, 12))
    if nd == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle(f"{aoi_id}  –  Multi-Date Comparison", fontsize=14)

    for col, date_str in enumerate(dates):
        arr = images_dict[date_str]
        rgb_nat = make_rgb(arr.astype(np.uint16), mode="natural")
        rgb_cir = make_rgb(arr.astype(np.uint16), mode="cir")

        axes[0, col].imshow(rgb_nat, interpolation="none")
        axes[0, col].set_title(f"{date_str}\nNatural Colour", fontsize=9)
        axes[0, col].axis("off")

        axes[1, col].imshow(rgb_cir, interpolation="none")
        axes[1, col].set_title(f"{date_str}\nCIR False Colour", fontsize=9)
        axes[1, col].axis("off")

    plt.tight_layout()
    out_path = out_dir / f"{aoi_id}_multidate.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Saved multi-date panel: {out_path.name}")
    return out_path


def process_aoi_tif(tif_path: Path):
    """Process a single 4-band GeoTIFF — called after download."""
    aoi_id   = tif_path.parent.name
    date_str = tif_path.stem.replace("_4band", "")

    out_dir = VIS_DIR / aoi_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing AOI: {aoi_id}  date: {date_str}")
    arr, profile = load_4band(tif_path)

    # Band-level statistics
    stats = {}
    for b_idx, bname in enumerate(["B02_Blue", "B03_Green", "B04_Red", "B8A_NIR"]):
        band = arr[b_idx]
        valid = band[band > 0]
        stats[bname] = {
            "min":        float(np.nanmin(band)),
            "max":        float(np.nanmax(band)),
            "mean":       float(np.nanmean(valid)) if len(valid) > 0 else 0.0,
            "std":        float(np.nanstd(valid))  if len(valid) > 0 else 0.0,
            "nodata_pct": float(100.0 * (band == 0).mean()),
        }
    ndvi = compute_ndvi(arr)
    stats["NDVI"] = {
        "min":    float(np.nanmin(ndvi)),
        "max":    float(np.nanmax(ndvi)),
        "mean":   float(np.nanmean(ndvi[np.isfinite(ndvi)])),
        "median": float(np.nanmedian(ndvi[np.isfinite(ndvi)])),
    }

    with open(out_dir / f"{date_str}_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    crs = profile.get("crs", "unknown")
    trans = profile.get("transform", None)
    print(f"  Shape  : {arr.shape}  dtype={arr.dtype}")
    print(f"  CRS    : {crs}")
    print(f"  Transform: {trans}")

    # Visualisations
    save_band_panels(arr, aoi_id, date_str, out_dir)
    save_composite_panel(arr, aoi_id, date_str, out_dir)
    return stats


def process_xarray_ds(ds, aoi_id: str, n_dates: int = 6):
    """
    Process an xarray Dataset/DataArray directly (without saving to GeoTIFF first).
    Generates visualisations for n_dates evenly-spaced dates.
    """
    import xarray as xr

    out_dir = VIS_DIR / aoi_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Identify the data array
    if isinstance(ds, xr.Dataset):
        if "images" in ds.data_vars:
            da = ds["images"]
        else:
            da = ds[list(ds.data_vars)[0]]
    else:
        da = ds

    # Identify dimensions
    dims = list(da.dims)
    print(f"  DataArray dims: {dims}, shape: {da.shape}")

    # Get time coordinates
    time_dim = None
    for td in ["time", "date", "t"]:
        if td in dims:
            time_dim = td
            break

    times = da[time_dim].values if time_dim else [0]
    n_total = len(times)
    step = max(1, n_total // n_dates)
    selected = list(range(0, n_total, step))[:n_dates]

    images_for_multidate = {}

    for t_idx in selected:
        date_str = str(times[t_idx])[:10] if time_dim else f"t{t_idx:04d}"
        print(f"  Processing date: {date_str}")

        # Extract single-date 4-band image
        if time_dim:
            frame = da.isel({time_dim: t_idx}).values
        else:
            frame = da.values

        # Ensure shape (4, H, W)
        if frame.ndim == 3:
            if frame.shape[0] == 4:
                img = frame
            else:
                img = frame.transpose(2, 0, 1)
        elif frame.ndim == 2:
            # Probably a label
            img = np.stack([frame] * 4, axis=0)
        else:
            print(f"  Unexpected shape {frame.shape}, skipping")
            continue

        img = img.astype(np.float32)
        images_for_multidate[date_str] = img

        save_band_panels(img, aoi_id, date_str, out_dir)
        save_composite_panel(img, aoi_id, date_str, out_dir)

    if len(images_for_multidate) > 1:
        save_multidate_panel(images_for_multidate, aoi_id, out_dir)


def main():
    print("=" * 60)
    print("  Script 01 – Inspect & Visualise DynamicEarthNet")
    print(f"  {datetime.datetime.now().isoformat()}")
    print("=" * 60)

    vis_summary = []

    # ── A: Look for GeoTIFFs saved by script 00 ───────────────────────────────
    tif_files = sorted(DATA_RAW.rglob("*_4band.tif"))
    if tif_files:
        print(f"\nFound {len(tif_files)} GeoTIFF file(s) from prior download:")
        for tif in tif_files:
            print(f"  {tif.relative_to(ROOT)}")
            stats = process_aoi_tif(tif)
            vis_summary.append({"file": str(tif), "stats": stats})
    else:
        # ── B: Load directly via tacoreader ───────────────────────────────────
        print("\nNo GeoTIFFs found — loading directly from tacoreader…")
        try:
            import tacoreader
            import xarray as xr
            import os
            os.environ["HF_HOME"] = str(DATA_RAW / "hf_cache")
            table = tacoreader.load("tacofoundation:dynamicearthnet-video")
            n_process = min(2, len(table))
            for idx in range(n_process):
                row_meta = table.iloc[idx]
                aoi_id   = str(row_meta.get("tortilla:id",
                                            row_meta.get("aoi_id", f"aoi_{idx:03d}")))
                print(f"\n--- AOI {idx}: {aoi_id} ---")
                ds = table.read(idx)
                if ds is not None:
                    process_xarray_ds(ds, aoi_id, n_dates=6)
                    vis_summary.append({"aoi_id": aoi_id, "idx": idx})
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback; traceback.print_exc()

    # ── Save summary ──────────────────────────────────────────────────────────
    summary_path = REPORTS_DIR / "01_visualisation_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"generated_at": datetime.datetime.now().isoformat(),
                   "visualisations": vis_summary}, f, indent=2, default=str)
    print(f"\nSummary saved → {summary_path}")
    print("\nDone — proceed to 02_before_after_pairs.py")


if __name__ == "__main__":
    main()

