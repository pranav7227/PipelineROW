"""
Script 04 – Seasonal and Environmental Context Analysis for Phase 1.

Analyzes the multi-temporal 4-band PlanetFusion observations:
  - Temporal vegetation phenology (NDVI time-series)
  - Spectral band variations across seasons (B02 Blue, B03 Green, B04 Red, B8A NIR)
  - Seasonal composites (Winter, Spring, Summer, Autumn)
  - Contrasting seasonal cyclic variations vs meaningful land-cover change
  - Saves figures and a comprehensive JSON summary in reports/04_seasonal_report.json
"""

import os
import json
import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import rasterio

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_RAW    = ROOT / "data" / "raw"
VIS_DIR     = ROOT / "data" / "visualisations"
VIS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = {
    "Winter": [12, 1, 2],
    "Spring": [3, 4, 5],
    "Summer": [6, 7, 8],
    "Autumn": [9, 10, 11],
}
SEASON_COLORS = {
    "Winter": "#4fc3f7",
    "Spring": "#aed581",
    "Summer": "#ffb74d",
    "Autumn": "#ff7043"
}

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
        rgb = bands_4[[2, 1, 0], ...]
    elif mode == "cir":
        rgb = bands_4[[3, 2, 1], ...]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return percentile_stretch(rgb).transpose(1, 2, 0)

def compute_ndvi(bands_4: np.ndarray) -> np.ndarray:
    nir  = bands_4[3].astype(np.float32)
    red  = bands_4[2].astype(np.float32)
    denom = nir + red
    return np.where(denom > 0, (nir - red) / denom, np.nan).astype(np.float32)

def season_of(m: int) -> str:
    for s, months in SEASONS.items():
        if m in months:
            return s
    return "Unknown"

def process_aoi_seasonal(aoi_dir: Path):
    aoi_id = aoi_dir.name
    tifs = sorted(list(aoi_dir.glob("*_4band.tif")))
    if not tifs:
        return None

    aoi_vis_dir = VIS_DIR / aoi_id
    aoi_vis_dir.mkdir(parents=True, exist_ok=True)

    obs = []
    for tif in tifs:
        d_str = tif.name.split("_")[3]
        dt = datetime.date.fromisoformat(d_str)
        with rasterio.open(tif) as src:
            arr = src.read()
            bounds = src.bounds
            crs = str(src.crs)

        ndvi = compute_ndvi(arr)
        valid = (arr > 0).all(axis=0)
        ndvi_v = ndvi[valid & np.isfinite(ndvi)]

        obs.append({
            "date_str": d_str,
            "date": dt,
            "month": dt.month,
            "season": season_of(dt.month),
            "arr": arr,
            "ndvi": ndvi,
            "ndvi_mean": float(np.nanmean(ndvi_v)),
            "ndvi_std": float(np.nanstd(ndvi_v)),
            "b1_mean": float(arr[0][valid].mean()),
            "b2_mean": float(arr[1][valid].mean()),
            "b3_mean": float(arr[2][valid].mean()),
            "b4_mean": float(arr[3][valid].mean()),
        })

    obs = sorted(obs, key=lambda x: x["date"])
    dates = [o["date"] for o in obs]
    ndvi_means = [o["ndvi_mean"] for o in obs]
    ndvi_stds = [o["ndvi_std"] for o in obs]

    # 1. NDVI Time-Series Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, ndvi_means, color="#2e7d32", marker="o", lw=2, label="Mean NDVI")
    ax.fill_between(dates,
                    np.array(ndvi_means) - np.array(ndvi_stds),
                    np.array(ndvi_means) + np.array(ndvi_stds),
                    color="#81c784", alpha=0.3, label="NDVI +/- 1 std")

    for o in obs:
        ax.scatter([o["date"]], [o["ndvi_mean"]], color=SEASON_COLORS[o["season"]], s=80, zorder=4)

    ax.set_ylim(-0.1, 0.9)
    ax.set_ylabel("Normalized Difference Vegetation Index (NDVI)")
    ax.set_title(f"AOI: {aoi_id} — Multi-Date Vegetation Phenology (PlanetFusion)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")
    fig.autofmt_xdate()

    ts_path = aoi_vis_dir / f"{aoi_id}_ndvi_phenology.png"
    plt.savefig(ts_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Phenology Plot -> {ts_path.name}")

    # 2. Spectral Band Reflectance Over Time
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    band_defs = [
        ("b1_mean", "Blue Band (B02 - 490 nm)", "#1e88e5"),
        ("b2_mean", "Green Band (B03 - 560 nm)", "#43a047"),
        ("b3_mean", "Red Band (B04 - 665 nm)", "#e53935"),
        ("b4_mean", "Near-Infrared (B8A - 865 nm)", "#8e24aa"),
    ]
    for ax, (k, title, color) in zip(axes, band_defs):
        vals = [o[k] for o in obs]
        ax.plot(dates, vals, marker="s", color=color, lw=1.8, label=title)
        ax.set_ylabel("Digital Number (int16)")
        ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8)

    fig.autofmt_xdate()
    plt.tight_layout()
    bands_path = aoi_vis_dir / f"{aoi_id}_spectral_bands_timeseries.png"
    plt.savefig(bands_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Spectral Bands Plot -> {bands_path.name}")

    # 3. Seasonal Multi-Panel Comparison (Winter vs Spring vs Summer vs Autumn)
    seasons_avail = {}
    for o in obs:
        if o["season"] not in seasons_avail:
            seasons_avail[o["season"]] = o

    s_keys = list(seasons_avail.keys())
    fig, axes = plt.subplots(2, len(s_keys), figsize=(5 * len(s_keys), 9))
    if len(s_keys) == 1:
        axes = axes.reshape(2, 1)
    fig.suptitle(f"AOI: {aoi_id} — Seasonal Variations (PlanetFusion)", fontsize=13)

    for col, s in enumerate(s_keys):
        o = seasons_avail[s]
        rgb = make_rgb(o["arr"], mode="natural")
        axes[0, col].imshow(rgb, interpolation="none")
        axes[0, col].set_title(f"{s} ({o['date_str']})\nNatural RGB", fontsize=10)
        axes[0, col].axis("off")

        cir = make_rgb(o["arr"], mode="cir")
        axes[1, col].imshow(cir, interpolation="none")
        axes[1, col].set_title(f"{s} ({o['date_str']})\nCIR False Color", fontsize=10)
        axes[1, col].axis("off")

    plt.tight_layout()
    seasonal_comp_path = aoi_vis_dir / f"{aoi_id}_seasonal_composites.png"
    plt.savefig(seasonal_comp_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved Seasonal Comparison -> {seasonal_comp_path.name}")

    return {
        "aoi_id": aoi_id,
        "n_observations": len(obs),
        "date_range": [obs[0]["date_str"], obs[-1]["date_str"]],
        "ndvi_mean_range": [round(min(ndvi_means), 3), round(max(ndvi_means), 3)],
        "observations": [
            {
                "date": o["date_str"],
                "season": o["season"],
                "ndvi_mean": round(o["ndvi_mean"], 3),
                "ndvi_std": round(o["ndvi_std"], 3),
                "b1_mean": round(o["b1_mean"], 1),
                "b2_mean": round(o["b2_mean"], 1),
                "b3_mean": round(o["b3_mean"], 1),
                "b4_mean": round(o["b4_mean"], 1),
            }
            for o in obs
        ],
        "figures": {
            "ndvi_phenology": str(ts_path),
            "spectral_timeseries": str(bands_path),
            "seasonal_composites": str(seasonal_comp_path)
        }
    }

def main():
    print("=" * 60)
    print("  Script 04 – Seasonal and Environmental Context Analysis")
    print("=" * 60)

    aoi_dirs = [d for d in DATA_RAW.iterdir() if d.is_dir() and not d.name.startswith(".")]
    aoi_reports = []

    for aoi_dir in sorted(aoi_dirs):
        print(f"\nAnalyzing AOI: {aoi_dir.name}")
        rep = process_aoi_seasonal(aoi_dir)
        if rep:
            aoi_reports.append(rep)

    report_path = REPORTS_DIR / "04_seasonal_report.json"
    with open(report_path, "w") as f:
        json.dump({
            "generated_at": datetime.datetime.now().isoformat(),
            "aois": aoi_reports
        }, f, indent=2)

    print(f"\nSeasonal report saved -> {report_path}")
    print("\nPhase 1 Seasonal Analysis Complete!")

if __name__ == "__main__":
    main()
