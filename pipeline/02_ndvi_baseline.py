"""
Step 02: NDVI Baseline Segmenter.

The DUMBEST MODEL THAT COULD POSSIBLY WORK.

Karpathy Step 2: "Set up end-to-end training + evaluation skeleton,
get a dumb baseline working, then measure it."

This uses zero ML — pure spectral analysis + spatial heuristics:
  1. Compute NDVI from NIR and Red bands
  2. Delegate classification to the active VerticalProfile
  3. Output a per-pixel class mask

Each vertical provides its own classify_regions() with thresholds
and spatial heuristics appropriate to the domain.

Usage:
    python 02_ndvi_baseline.py --tile data/naip_tiles/pebble-beach.tif
    python 02_ndvi_baseline.py --tiles-dir data/naip_tiles/ --output output/
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click
import numpy as np
from tqdm import tqdm

try:
    import rasterio
except ImportError:
    print("Missing deps. Run: pip install rasterio scipy scikit-image")
    sys.exit(1)

from config import OUTPUT_DIR, NAIP_TILES_DIR


def compute_ndvi(tile_path: Path) -> tuple[np.ndarray, dict]:
    """
    Compute NDVI from a 4-band NAIP tile (R, G, B, NIR).
    Returns (ndvi_array, metadata_dict).

    NDVI = (NIR - Red) / (NIR + Red)
    Range: -1.0 (water) to +1.0 (dense vegetation)
    """
    with rasterio.open(tile_path) as src:
        red = src.read(1).astype(np.float32)
        nir = src.read(4).astype(np.float32)
        meta = {
            "transform": src.transform,
            "crs": src.crs,
            "width": src.width,
            "height": src.height,
            "bounds": src.bounds,
        }

    # Avoid division by zero
    denominator = nir + red
    denominator[denominator == 0] = 1e-10
    ndvi = (nir - red) / denominator

    return ndvi, meta


def load_rgb(tile_path: Path) -> Optional[np.ndarray]:
    """Load RGB bands as (3, H, W) float32 array."""
    try:
        with rasterio.open(tile_path) as src:
            if src.count >= 3:
                rgb = src.read([1, 2, 3]).astype(np.float32)
                return rgb
    except Exception:
        pass
    return None


def segment_tile(
    tile_path: Path,
    output_dir: Path = OUTPUT_DIR,
    profile=None,
    save_ndvi: bool = False,
) -> Optional[Path]:
    """
    Run NDVI baseline segmentation on a single tile.

    Args:
        tile_path: Path to 4-band GeoTIFF
        output_dir: Where to save the class mask
        profile: VerticalProfile instance (uses golf if None)
        save_ndvi: Also save the raw NDVI as a GeoTIFF

    Returns path to the output mask GeoTIFF, or None on failure.
    """
    # Lazy-load golf profile for backward compatibility
    if profile is None:
        profile = _default_profile()

    item_id = tile_path.stem

    try:
        ndvi, meta = compute_ndvi(tile_path)
    except Exception as e:
        print(f"  Error computing NDVI for {item_id}: {e}")
        return None

    pixel_size_m = abs(meta["transform"].a)

    # Load RGB for verticals that use color (e.g., pool detection)
    rgb = load_rgb(tile_path) if "pool" in profile.name else None

    # Delegate classification to the vertical profile
    mask = profile.classify_regions(ndvi, pixel_size_m, rgb)

    # Save class mask as single-band GeoTIFF
    item_out = output_dir / item_id
    item_out.mkdir(parents=True, exist_ok=True)
    mask_path = item_out / "mask.tif"

    with rasterio.open(tile_path) as src:
        raster_profile = src.profile.copy()

    raster_profile.update(
        count=1,
        dtype="uint8",
        compress="lzw",
        nodata=0,
    )

    with rasterio.open(mask_path, "w", **raster_profile) as dst:
        dst.write(mask, 1)

    # Optionally save NDVI for debugging / visualization
    if save_ndvi:
        ndvi_path = item_out / "ndvi.tif"
        ndvi_profile = raster_profile.copy()
        ndvi_profile.update(dtype="float32", nodata=-9999)
        with rasterio.open(ndvi_path, "w", **ndvi_profile) as dst:
            dst.write(ndvi.astype(np.float32), 1)

    # Log class distribution
    class_names = profile.class_names
    unique, counts = np.unique(mask, return_counts=True)
    total = mask.size
    print(f"  {item_id} segmentation:")
    for cls_id, count in zip(unique, counts):
        name = class_names.get(cls_id, f"class_{cls_id}")
        pct = 100 * count / total
        print(f"    {name}: {pct:.1f}%")

    return mask_path


def segment_batch(
    tiles_dir: Path = NAIP_TILES_DIR,
    output_dir: Path = OUTPUT_DIR,
    limit: Optional[int] = None,
    profile=None,
) -> dict:
    """
    Run segmentation on all tiles in a directory.
    Returns stats dict.
    """
    if profile is None:
        profile = _default_profile()

    tiles = sorted(tiles_dir.glob("*.tif"))
    if limit:
        tiles = tiles[:limit]

    print(f"Segmenting {len(tiles)} tiles with {profile.name} profile...")
    stats = {"success": 0, "failed": 0}

    for tile_path in tqdm(tiles, desc=f"{profile.name} segmentation"):
        result = segment_tile(
            tile_path, output_dir, profile=profile, save_ndvi=True,
        )
        if result:
            stats["success"] += 1
        else:
            stats["failed"] += 1

    print(f"\nDone: {stats['success']} segmented, {stats['failed']} failed")
    return stats


def _default_profile():
    """Load the default golf profile for backward compatibility."""
    import sys
    pipeline_dir = str(Path(__file__).parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    from pipeline.verticals.golf import GolfProfile
    return GolfProfile()


# ── CLI ────────────────────────────────────────────────────────────────

@click.command()
@click.option("--tile", type=click.Path(exists=True),
              help="Single tile to segment")
@click.option("--tiles-dir", type=click.Path(exists=True),
              default=str(NAIP_TILES_DIR),
              help="Directory of tiles to batch segment")
@click.option("--output", type=click.Path(),
              default=str(OUTPUT_DIR), help="Output directory")
@click.option("--limit", type=int, default=None,
              help="Max tiles to process")
@click.option("--save-ndvi", is_flag=True,
              help="Also save raw NDVI GeoTIFF")
@click.option("--vertical", type=str, default="golf",
              help="Vertical profile to use")
def main(tile, tiles_dir, output, limit, save_ndvi, vertical):
    """NDVI baseline segmentation — the dumbest model that could work."""
    import sys
    pipeline_dir = str(Path(__file__).parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from pipeline.verticals.registry import get_vertical
    profile = get_vertical(vertical)

    output_dir = Path(output)

    if tile:
        result = segment_tile(
            Path(tile), output_dir, profile=profile, save_ndvi=save_ndvi,
        )
        if result:
            print(f"\n✓ Mask saved to {result}")
    else:
        segment_batch(
            Path(tiles_dir), output_dir, limit=limit, profile=profile,
        )


if __name__ == "__main__":
    main()
