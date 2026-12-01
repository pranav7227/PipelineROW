"""
Script 00 – Download DynamicEarthNet subset via tacoreader / Hugging Face.

DynamicEarthNet (CVPR 2022):
  - 75 AOIs globally, each 1024×1024 px @ ~3 m GSD
  - Daily PlanetFusion imagery: Blue (B02), Green (B03), Red (B04), NIR (B8A)
  - Monthly land-cover labels (7 classes)
  - Temporal range: 2018-01-01 to 2019-12-31

This script:
  1. Loads the TACO catalog table (no large data downloaded yet).
  2. Prints the full dataset structure and available metadata.
  3. Downloads a small, geographically coherent subset (N_AOI complete AOIs).
  4. Saves raw imagery and labels as GeoTIFF files, preserving all 4 bands.
  5. Writes a JSON inspection report.

Usage:
    python scripts/00_download_dynamicearthnet.py
"""

import os
import sys
import json
import time
import requests
import datetime
from pathlib import Path
import pandas as pd
import rasterio
from pyarrow import BufferReader
import pyarrow.parquet as pq

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_RAW    = ROOT / "data" / "raw"
DATA_RAW.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

INDEX_CSV   = DATA_RAW / "catalog_index.csv"

# Target AOIs
SELECTED_AOIS = ["1311_3077_13", "2006_3280_13"]

# Spectral Bands metadata (PlanetFusion)
BAND_INFO = {
    1: {"name": "Blue (B02)",         "wavelength_nm": "490", "desc": "Atmospheric scattering, water bodies"},
    2: {"name": "Green (B03)",        "wavelength_nm": "560", "desc": "Vegetation vigor, canopy greenness"},
    3: {"name": "Red (B04)",          "wavelength_nm": "665", "desc": "Chlorophyll absorption, soil contrast"},
    4: {"name": "Near-Infrared (B8A)","wavelength_nm": "865", "desc": "Cell structure reflectance, biomass, water absorption"},
}

# Land-cover classes
LC_CLASSES = {
    0: "Impervious surfaces",
    1: "Agriculture",
    2: "Forest & other vegetation",
    3: "Wetlands",
    4: "Bare soil",
    5: "Water",
    6: "Snow & ice",
    255: "No data / unknown",
}

def print_banner(text: str):
    print("\n" + "=" * 65)
    print(f"  {text}")
    print("=" * 65)

def fetch_with_retry(url: str, start: int, end: int, retries=5, timeout=25):
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout)
            if r.status_code in (200, 206):
                return r.content
        except Exception as e:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch bytes {start}-{end} after {retries} retries")

def fetch_inner_table(url: str, sample_offset: int) -> pd.DataFrame:
    hdr = fetch_with_retry(url, sample_offset, sample_offset + 17)
    fo = int.from_bytes(hdr[2:10], "little")
    fl = int.from_bytes(hdr[10:18], "little")
    abs_start = sample_offset + fo
    abs_end = abs_start + fl - 1
    foot_bytes = fetch_with_retry(url, abs_start, abs_end)
    table = pq.read_table(BufferReader(foot_bytes))
    return table.to_pandas()

def download_geotiff(url: str, sample_offset: int, inner_offset: int, inner_length: int, out_path: Path):
    abs_start = sample_offset + inner_offset
    abs_end = abs_start + inner_length - 1
    content = fetch_with_retry(url, abs_start, abs_end)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(content)

def main():
    print_banner("DynamicEarthNet Phase 1: Robust Download & Inspection")
    df_catalog = pd.read_csv(INDEX_CSV)
    print(f"Total catalog entries: {len(df_catalog)} across {df_catalog['area_id'].nunique()} AOIs")

    inspection_report = {
        "dataset_name": "DynamicEarthNet (GeoBench Multi-Temporal)",
        "source": "PlanetFusion 4-band calibrated surface reflectance + semantic change labels",
        "bands": BAND_INFO,
        "classes": LC_CLASSES,
        "spatial_resolution_gsd": "3.0 meters",
        "patch_dimensions": "512 x 512 pixels (~1.54 km x 1.54 km ground footprint)",
        "selected_aois": {}
    }

    for aoi_id in SELECTED_AOIS:
        print_banner(f"Processing AOI: {aoi_id}")
        aoi_df = df_catalog[df_catalog["area_id"] == aoi_id].copy()
        aoi_dir = DATA_RAW / aoi_id
        aoi_dir.mkdir(parents=True, exist_ok=True)

        aoi_df["date_dt"] = pd.to_datetime(aoi_df["stac:time_start"], unit="s")
        aoi_df = aoi_df.sort_values("date_dt")

        print(f"  Available monthly cubes: {len(aoi_df)}")
        print(f"  Coverage: {aoi_df['date_dt'].min().strftime('%Y-%m-%d')} to {aoi_df['date_dt'].max().strftime('%Y-%m-%d')}")
        print(f"  CRS: {aoi_df.iloc[0]['stac:crs']}")

        # Pick 5 distinct months
        step = max(1, len(aoi_df) // 5)
        target_indices = [i * step for i in range(5)]
        if target_indices[-1] != len(aoi_df) - 1:
            target_indices.append(len(aoi_df) - 1)
        target_indices = sorted(list(set(target_indices)))

        downloaded_images = []
        downloaded_labels = []

        for sample_idx in target_indices:
            row = aoi_df.iloc[sample_idx]
            url = row["_url"]
            s_offset = row["tortilla:offset"]
            s_month = row["date_dt"].strftime("%Y-%m")

            inner_df = fetch_inner_table(url, s_offset)
            planet_rows = inner_df[inner_df["modality"] == "planet"]
            label_rows = inner_df[inner_df["modality"] == "label"]

            p_pick = planet_rows.iloc[0]
            p_date = datetime.datetime.fromtimestamp(p_pick["stac:time_start"]).strftime("%Y-%m-%d")
            p_tif_name = f"{aoi_id}_{p_date}_4band.tif"
            p_tif_path = aoi_dir / p_tif_name

            if not p_tif_path.exists() or p_tif_path.stat().st_size == 0:
                print(f"  Downloading 4-band GeoTIFF: {p_tif_name} ({p_pick['tortilla:length']/1024:.1f} KB)...")
                download_geotiff(url, s_offset, p_pick["tortilla:offset"], p_pick["tortilla:length"], p_tif_path)
            else:
                print(f"  Found existing GeoTIFF: {p_tif_name}")

            # Inspect GeoTIFF
            with rasterio.open(p_tif_path) as src:
                arr = src.read()
                prof = src.profile
                crs_str = str(src.crs)
                bounds = src.bounds
                nodata_pct = float(100.0 * (arr == 0).all(axis=0).mean())

            downloaded_images.append({
                "date": p_date,
                "file": str(p_tif_path.relative_to(ROOT)),
                "bands": src.count,
                "height": src.height,
                "width": src.width,
                "crs": crs_str,
                "gsd_m": 3.0,
                "bounds": [bounds.left, bounds.bottom, bounds.right, bounds.top],
                "nodata_pct": nodata_pct,
                "band_stats": {
                    b_idx: {
                        "name": BAND_INFO[b_idx]["name"],
                        "min": int(arr[b_idx-1].min()),
                        "max": int(arr[b_idx-1].max()),
                        "mean": round(float(arr[b_idx-1].mean()), 2),
                        "std": round(float(arr[b_idx-1].std()), 2)
                    }
                    for b_idx in range(1, 5)
                }
            })

            # Label
            if len(label_rows) > 0:
                l_pick = label_rows.iloc[0]
                l_name = f"{aoi_id}_{p_date}_label.tif"
                l_path = aoi_dir / l_name
                if not l_path.exists() or l_path.stat().st_size == 0:
                    print(f"  Downloading Label: {l_name} ({l_pick['tortilla:length']/1024:.1f} KB)...")
                    download_geotiff(url, s_offset, l_pick["tortilla:offset"], l_pick["tortilla:length"], l_path)
                with rasterio.open(l_path) as l_src:
                    l_arr = l_src.read(1)
                    u_classes = [int(c) for c in pd.Series(l_arr.flatten()).unique()]
                    downloaded_labels.append({
                        "date": p_date,
                        "file": str(l_path.relative_to(ROOT)),
                        "classes_present": {c: LC_CLASSES.get(c, "unknown") for c in u_classes}
                    })

        inspection_report["selected_aois"][aoi_id] = {
            "centroid": row["stac:centroid"],
            "crs": aoi_df.iloc[0]["stac:crs"],
            "total_catalog_months": len(aoi_df),
            "date_range": [aoi_df["date_dt"].min().strftime("%Y-%m-%d"), aoi_df["date_dt"].max().strftime("%Y-%m-%d")],
            "images": downloaded_images,
            "labels": downloaded_labels
        }

    # Save Inspection Report JSON
    report_json_path = REPORTS_DIR / "00_dataset_inspection.json"
    with open(report_json_path, "w") as f:
        json.dump(inspection_report, f, indent=2)
    print(f"\nSaved Inspection Report JSON -> {report_json_path}")

    # Generate Markdown Summary Report
    md_path = REPORTS_DIR / "dataset_inspection_report.md"
    with open(md_path, "w") as f:
        f.write("# DynamicEarthNet Dataset Inspection Report\n\n")
        f.write("## 1. Overview and Remote Sensing Specifications\n\n")
        f.write("- **Dataset**: DynamicEarthNet (CVPR 2022 Benchmark)\n")
        f.write("- **Sensor**: PlanetFusion surface reflectance calibrated to Harmonized Landsat-Sentinel (HLS)\n")
        f.write("- **Spatial Resolution (GSD)**: **3.0 meters** native ground sampling distance\n")
        f.write("- **Raster Dimensions**: 512 x 512 pixels (approx 1,536 m x 1,536 m field of view)\n")
        f.write("- **Data Type**: 16-bit signed integer (int16 reflectance units)\n")
        f.write("- **Spectral Bands**: 4 available bands preserved in native GeoTIFF stacks:\n")
        f.write("  - Band 1: **Blue (B02)** (~490 nm)\n")
        f.write("  - Band 2: **Green (B03)** (~560 nm)\n")
        f.write("  - Band 3: **Red (B04)** (~665 nm)\n")
        f.write("  - Band 4: **Near-Infrared (B8A)** (~865 nm, narrow NIR)\n\n")
        f.write("## 2. Selected Areas of Interest (AOIs)\n\n")
        for aoi_id, aoi_data in inspection_report["selected_aois"].items():
            f.write(f"### AOI `{aoi_id}`\n")
            f.write(f"- **CRS**: `{aoi_data['crs']}`\n")
            f.write(f"- **Centroid**: `{aoi_data['centroid']}`\n")
            f.write(f"- **Temporal Span**: {aoi_data['date_range'][0]} to {aoi_data['date_range'][1]} ({aoi_data['total_catalog_months']} months)\n")
            f.write(f"- **Downloaded Multi-Date Stack**: {len(aoi_data['images'])} observations\n\n")
            f.write("| Date | File | Resolution | NoData % | Band 1 Mean | Band 2 Mean | Band 3 Mean | Band 4 (NIR) Mean |\n")
            f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
            for im in aoi_data["images"]:
                b_stats = im["band_stats"]
                f.write(f"| {im['date']} | `{Path(im['file']).name}` | 3.0 m | {im['nodata_pct']:.1f}% | {b_stats[1]['mean']:.1f} | {b_stats[2]['mean']:.1f} | {b_stats[3]['mean']:.1f} | {b_stats[4]['mean']:.1f} |\n")
            f.write("\n")

        f.write("## 3. Land-Cover Semantic Classes\n\n")
        f.write("| Class ID | Class Name | Description |\n")
        f.write("| :--- | :--- | :--- |\n")
        for cid, cname in LC_CLASSES.items():
            f.write(f"| {cid} | {cname} | Monthly segmentation ground truth |\n")
    print(f"Saved Markdown Summary -> {md_path}")
    print("\nPhase 1 Download & Inspection complete!")

if __name__ == "__main__":
    main()
