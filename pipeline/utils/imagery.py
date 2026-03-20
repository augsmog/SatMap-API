"""
Multi-source imagery fetching utilities.

Supports NAIP (0.6m, 4-band) and Sentinel-2 (10m, 13-band)
via Microsoft Planetary Computer STAC API. No API keys required.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import requests

try:
    import rasterio
    from rasterio.windows import from_bounds
except ImportError:
    raise ImportError("rasterio required. Run: pip install rasterio")

from config import (
    SENTINEL2_STAC_URL,
    SENTINEL2_COLLECTION,
    SENTINEL2_MAX_CLOUD_COVER,
    SENTINEL2_TILES_DIR,
)
from utils.geo import course_bbox


def search_sentinel2_items(
    center_lat: float,
    center_lon: float,
    date_range: str = "2023-01-01/2024-12-31",
    max_cloud: int = SENTINEL2_MAX_CLOUD_COVER,
    limit: int = 10,
) -> list[dict]:
    """
    Search Planetary Computer for Sentinel-2 L2A items.
    Returns items sorted by cloud cover (clearest first).
    """
    bbox = course_bbox(center_lat, center_lon, size_m=100)

    search_url = f"{SENTINEL2_STAC_URL}/search"
    payload = {
        "collections": [SENTINEL2_COLLECTION],
        "bbox": list(bbox),
        "datetime": date_range,
        "query": {
            "eo:cloud_cover": {"lt": max_cloud},
        },
        "limit": limit,
        "sortby": [{"field": "eo:cloud_cover", "direction": "asc"}],
    }

    resp = requests.post(search_url, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    return data.get("features", [])


def get_sentinel2_band_url(item: dict, band: str) -> Optional[str]:
    """
    Extract download URL for a specific Sentinel-2 band.
    Common bands: B02 (blue), B03 (green), B04 (red), B08 (NIR),
    B05-B07 (red edge), B8A (NIR narrow), B11-B12 (SWIR).
    """
    assets = item.get("assets", {})
    if band in assets:
        return assets[band].get("href")
    return None


def sign_planetary_computer_url(url: str) -> str:
    """Sign a Planetary Computer URL for anonymous access."""
    sign_url = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
    resp = requests.get(sign_url, params={"href": url}, timeout=10)
    if resp.status_code == 200:
        return resp.json().get("href", url)
    return url


def fetch_sentinel2_tile(
    item_id: str,
    center_lat: float,
    center_lon: float,
    tile_size_m: int = 3000,
    output_dir: Path = SENTINEL2_TILES_DIR,
    bands: list[str] | None = None,
    force: bool = False,
) -> Optional[Path]:
    """
    Fetch a Sentinel-2 tile for a given location.

    Args:
        item_id: Unique identifier for this location
        center_lat: Center latitude
        center_lon: Center longitude
        tile_size_m: Tile size in meters
        output_dir: Output directory
        bands: Which bands to download (default: B02, B03, B04, B08)
        force: Re-download even if cached

    Returns path to output GeoTIFF or None on failure.
    """
    if bands is None:
        bands = ["B02", "B03", "B04", "B08"]  # Blue, Green, Red, NIR

    output_path = output_dir / f"{item_id}_s2.tif"
    if output_path.exists() and not force:
        return output_path

    items = search_sentinel2_items(center_lat, center_lon)
    if not items:
        print(f"  No Sentinel-2 imagery found for {item_id}")
        return None

    item = items[0]  # Clearest image
    bbox = course_bbox(center_lat, center_lon, size_m=tile_size_m)
    west, south, east, north = bbox

    try:
        band_data = []
        ref_profile = None

        for band_name in bands:
            url = get_sentinel2_band_url(item, band_name)
            if not url:
                print(f"  Band {band_name} not found in Sentinel-2 item")
                continue

            signed_url = sign_planetary_computer_url(url)

            with rasterio.open(signed_url) as src:
                from pyproj import Transformer
                transformer = Transformer.from_crs(
                    "EPSG:4326", src.crs, always_xy=True,
                )
                proj_west, proj_south = transformer.transform(west, south)
                proj_east, proj_north = transformer.transform(east, north)

                window = from_bounds(
                    proj_west, proj_south, proj_east, proj_north,
                    src.transform,
                )
                window = window.intersection(
                    rasterio.windows.Window(0, 0, src.width, src.height)
                )

                if window.width < 5 or window.height < 5:
                    continue

                data = src.read(1, window=window)
                band_data.append(data)

                if ref_profile is None:
                    ref_profile = src.profile.copy()
                    ref_profile.update(
                        width=int(window.width),
                        height=int(window.height),
                        transform=src.window_transform(window),
                        driver="GTiff",
                        compress="lzw",
                        count=len(bands),
                    )

        if not band_data or ref_profile is None:
            return None

        # Resize all bands to match the first band's dimensions
        target_shape = band_data[0].shape
        resized = []
        for bd in band_data:
            if bd.shape != target_shape:
                from skimage.transform import resize
                bd = resize(
                    bd, target_shape, preserve_range=True,
                ).astype(bd.dtype)
            resized.append(bd)

        output_dir.mkdir(parents=True, exist_ok=True)
        ref_profile.update(count=len(resized))

        with rasterio.open(output_path, "w", **ref_profile) as dst:
            for i, bd in enumerate(resized):
                dst.write(bd, i + 1)

        size_kb = output_path.stat().st_size / 1024
        cloud = item.get("properties", {}).get("eo:cloud_cover", "?")
        print(
            f"  ✓ Sentinel-2 {item_id}: {len(resized)} bands, "
            f"{size_kb:.0f} KB, cloud={cloud}%"
        )
        return output_path

    except Exception as e:
        print(f"  Error fetching Sentinel-2 for {item_id}: {e}")
        return None
