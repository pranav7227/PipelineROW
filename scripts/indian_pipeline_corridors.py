"""
scripts/indian_pipeline_corridors.py
Geographic and operational specifications for Indian Pipeline Right-of-Way (ROW) corridors.

Derived directly from official alignment information:
1. IOCL-MPPL / NRPL (Rewari-Ghaseda Section, Haryana):
   - From: IOCL NRPL Pipeline Division Karnawas, Rewari (Plus Code: 4HVW+HGJ)
   - To: Vijay farm house, Nainsukh Pura (Plus Code: 7H9V+7F6)
   - Length: 14.94 km
2. IHB Kandla-Gorakhpur LPG Pipeline (Viramgam-Jakhwada Section, Gujarat):
   - From: IHB Limited, Viramgam (Plus Code: 33X2+559)
   - To: IHB SV 01, Sokali (Plus Code: 34M7+3C)
   - Length: 6.67 km
"""

from typing import Dict, Any

INDIAN_PIPELINE_CORRIDORS: Dict[str, Dict[str, Any]] = {
    "IOCL_REWARI_GHASEDA": {
        "pipeline_name": "IOCL Mathura-Panipat / Northern Region Pipeline (NRPL)",
        "section_name": "Rewari - Ghaseda Section",
        "operator": "Indian Oil Corporation Limited (IOCL)",
        "country": "India",
        "state": "Haryana",
        "district": "Rewari",
        "total_length_km": 14.94,
        "start_point": {
            "name": "IOCL NRPL Division Karnawas",
            "plus_code": "4HVW+HGJ, Rewari, Haryana 123401",
            "lat": 28.1942,
            "lon": 76.5968,
        },
        "end_point": {
            "name": "Vijay Farm House, Nainsukh Pura",
            "plus_code": "7H9V+7F6, Gurukul Rd, Nainsukh Pura, Haryana 123401",
            "lat": 28.2715,
            "lon": 76.6934,
        },
        "product_transported": "Petroleum Multi-Product (HSD, MS, ATF, SKO)",
        "corridor_width_m": 18.0,
        "terrain_type": "Indo-Gangetic Semi-Arid Alluvial Plain",
        "crop_cycles": {
            "Kharif (Monsoon)": "Paddy, Bajra (Pearl Millet), Cotton, Maize (July - October)",
            "Rabi (Winter)": "Wheat, Mustard (Sarson) with high NIR vegetative flush (November - April)",
            "Zaid (Summer)": "Fallow, bare soil, high thermal albedo, dry fodder crops (April - June)",
        },
        "critical_row_hazards": [
            "Unauthorized brick kiln construction and clay excavation along pipeline strip",
            "Deep sub-soil tractor tilling / laser levelling near pipeline depth of cover",
            "Boring of illegal agricultural tube-wells and submersible pump cabling",
            "Linear expansion of unpaved village roads, culverts, and farmhouse boundary walls",
            "Encroachment along Gurukul Road connectivity routes",
        ],
        "mapped_satellite_aoi": "2006_3280_13",  # Representative agricultural/woodland proxy corridor
    },
    "IHB_VIRAMGAM_JAKHWADA": {
        "pipeline_name": "IHB Kandla-Gorakhpur LPG Pipeline (KGPL)",
        "section_name": "Viramgam - Jakhwada Section",
        "operator": "IHB Limited (Joint Venture of IOCL, BPCL, HPCL)",
        "country": "India",
        "state": "Gujarat",
        "district": "Ahmedabad / Surendranagar border",
        "total_length_km": 6.67,
        "start_point": {
            "name": "IHB Limited Viramgam Terminal / Pumping Station",
            "plus_code": "33X2+559, Viramgam, Gujarat 382150",
            "lat": 23.1488,
            "lon": 72.0524,
        },
        "end_point": {
            "name": "IHB SV 01 (Sectionalizing Valve 01), Sokali",
            "plus_code": "34M7+3C, Sokali, Gujarat 382150",
            "lat": 23.1843,
            "lon": 72.1132,
        },
        "product_transported": "Liquefied Petroleum Gas (LPG - Pressurized)",
        "corridor_width_m": 15.0,
        "terrain_type": "Saurashtra/North Gujarat Alluvial Flat Plains with saline tracts",
        "crop_cycles": {
            "Kharif (Monsoon)": "Bt Cotton, Castor, Groundnut, Sesamum (July - November)",
            "Rabi (Winter)": "Wheat, Cumin (Jeera), Mustard, Isabgol (November - March)",
            "Zaid (Summer)": "Fallow bare soil with white salt/saline surface efflorescence (March - June)",
        },
        "critical_row_hazards": [
            "Highway expansion and drain widening along GJ SH 17 & Sanand-Viramgam Highway",
            "Industrial logistics warehousing and heavy vehicle parking encroachments (Sanand corridor)",
            "Western Railway rail track crossing expansion",
            "Excavation for Narmada branch canal distribution networks across ROW",
            "Heavy machinery movement near Sectionalizing Valve SV 01",
        ],
        "mapped_satellite_aoi": "1311_3077_13",  # Representative complex topographic / water-adjacent proxy corridor
    },
}


def get_indian_corridor_context(aoi_id: str) -> Dict[str, Any]:
    """Retrieve Indian pipeline operational context mapped to the AOI."""
    if "2006" in aoi_id:
        return INDIAN_PIPELINE_CORRIDORS["IOCL_REWARI_GHASEDA"]
    else:
        return INDIAN_PIPELINE_CORRIDORS["IHB_VIRAMGAM_JAKHWADA"]

