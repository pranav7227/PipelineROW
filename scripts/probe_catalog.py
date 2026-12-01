"""Quick probe to understand the aialliance DynamicEarthNet tortilla structure."""
import requests
import pyarrow.parquet as pq
from pyarrow import BufferReader
import pandas as pd

URLS = [
    "https://huggingface.co/datasets/aialliance/dynamic_earthnet/resolve/main/geobench_dynamic_earthnet.0000.part.tortilla",
    "https://huggingface.co/datasets/aialliance/dynamic_earthnet/resolve/main/geobench_dynamic_earthnet.0001.part.tortilla",
    "https://huggingface.co/datasets/aialliance/dynamic_earthnet/resolve/main/geobench_dynamic_earthnet.0002.part.tortilla",
]

frames = []
url_map = {}
for url in URLS:
    fname = url.split("/")[-1]
    r0 = requests.get(url, headers={"Range": "bytes=0-17"})
    hdr = r0.content
    fo = int.from_bytes(hdr[2:10], "little")
    fl = int.from_bytes(hdr[10:18], "little")
    r1 = requests.get(url, headers={"Range": f"bytes={fo}-{fo+fl-1}"})
    df = pq.read_table(BufferReader(r1.content)).to_pandas()
    df["_url"] = url
    frames.append(df)
    url_map[fname] = url
    print(f"{fname}: {len(df)} rows")

all_df = pd.concat(frames, ignore_index=True)
print(f"\nTotal: {len(all_df)} rows, {all_df['area_id'].nunique()} unique AOIs")
print("All AOIs:", sorted(all_df["area_id"].unique().tolist()))
print("\nSamples per AOI:")
print(all_df.groupby("area_id").size().to_string())

# Save for use in download script
all_df.to_csv("C:/Users/Lenovo/code_and_dataset/PipelineROW/data/raw/catalog_index.csv", index=False)
print("\nSaved catalog_index.csv")

# Show sample timestamps
row0 = all_df.iloc[0]
import datetime
ts = row0["stac:time_start"]
print(f"\nSample 0 date: {datetime.datetime.fromtimestamp(ts).date()}")
print(f"Sample 0 CRS: {row0['stac:crs']}")
print(f"Sample 0 raster_shape: {row0['stac:raster_shape']}")
print(f"Sample 0 geotransform: {row0['stac:geotransform']}")
print(f"Sample 0 centroid: {row0['stac:centroid']}")

