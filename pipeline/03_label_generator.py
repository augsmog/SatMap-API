"""
Step 03: Ground Truth Label Generator.

Creates pixel-level training labels by rasterizing OSM polygons
onto the imagery tile grid. These labels are what we evaluate against.

Each vertical profile provides its own OSM Overpass query and
tag-to-class mapping via osm_overpass_query() and osm_tag_to_class().

Karpathy Step 1 continued: "Understand your labels before training."

Usage:
    python 03_label_generator.py --tile data/naip_tiles/item.tif --lat 36.5 --lon -121.9
    python 03_label_generator.py --courses courses.csv --output data/labels/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import click
import numpy as np
import requests
from tqdm import tqdm

try:
    import rasterio
    from rasterio.features import rasterize
    from shapely.geometry import shape, mapping, Polygon, MultiPolygon
except ImportError:
    print("Missing deps. Run: pip install rasterio shapely")
    sys.exit(1)

from config import (
    LABELS_DIR,
    NAIP_TILES_DIR,
    TEST_SET_DIR,
    OVERPASS_DELAY_S,
)


def fetch_osm_polygons(
    center_lat: float,
    center_lon: float,
    profile,
    radius_m: int = 1500,
) -> dict[str, list]:
    """
    Fetch feature polygons from OpenStreetMap via Overpass.
    Uses the vertical profile's query and tag mapping.
    Returns dict mapping class name → list of Shapely geometries.
    """
    lat_offset = radius_m / 111_320
    lon_offset = radius_m / (111_320 * abs(np.cos(np.radians(center_lat))))

    south = center_lat - lat_offset
    north = center_lat + lat_offset
    west = center_lon - lon_offset
    east = center_lon + lon_offset
    bbox = f"{south},{west},{north},{east}"

    query = profile.osm_overpass_query(bbox)

    overpass_servers = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]

    data = None
    for server_url in overpass_servers:
        for attempt in range(3):
            try:
                resp = requests.post(
                    server_url, data={"data": query}, timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                break
            except (requests.exceptions.RequestException, ValueError) as e:
                wait = (attempt + 1) * 5
                print(
                    f"  Overpass {server_url} attempt {attempt+1} "
                    f"failed: {e}. Retry in {wait}s..."
                )
                time.sleep(wait)
        if data is not None:
            break

    # Initialize result with all class names (excluding background)
    class_names = [
        name for name in profile.class_ids.keys()
        if name != "background"
    ]
    result = {name: [] for name in class_names}

    if data is None:
        print(f"  All Overpass servers failed for bbox {bbox}")
        return result

    # Parse OSM elements into geometries
    nodes = {}
    ways = {}

    for elem in data.get("elements", []):
        if elem["type"] == "node":
            nodes[elem["id"]] = (elem["lon"], elem["lat"])
        elif elem["type"] == "way":
            ways[elem["id"]] = elem

    for way_id, way in ways.items():
        tags = way.get("tags", {})
        node_ids = way.get("nodes", [])

        coords = []
        for nid in node_ids:
            if nid in nodes:
                coords.append(nodes[nid])

        if len(coords) < 3:
            continue

        if coords[0] != coords[-1]:
            coords.append(coords[0])

        try:
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_valid or poly.is_empty:
                continue
        except Exception:
            continue

        # Use vertical profile to map tags to class
        class_name = profile.osm_tag_to_class(tags)
        if class_name and class_name in result:
            result[class_name].append(poly)

    return result


def assess_label_quality(
    polygons: dict[str, list],
    profile,
) -> dict:
    """
    Assess whether the OSM data is detailed enough for ground truth.
    Quality grading is vertical-specific.
    """
    counts = {k: len(v) for k, v in polygons.items()}
    total = sum(counts.values())

    # Generic quality assessment based on total feature count
    grade = "unusable"
    if total >= 20:
        grade = "gold"
    elif total >= 10:
        grade = "silver"
    elif total >= 3:
        grade = "bronze"

    return {
        "counts": counts,
        "total_features": total,
        "grade": grade,
    }


def rasterize_labels(
    polygons: dict[str, list],
    tile_path: Path,
    profile,
) -> Optional[np.ndarray]:
    """
    Rasterize OSM polygons onto the tile grid to create
    pixel-level ground truth labels.
    """
    with rasterio.open(tile_path) as src:
        transform = src.transform
        width = src.width
        height = src.height

    mask = np.zeros((height, width), dtype=np.uint8)
    class_ids = profile.class_ids

    # Rasterize each class (order determines overwrite priority)
    for class_name, geoms in polygons.items():
        if not geoms or class_name not in class_ids:
            continue

        class_id = class_ids[class_name]
        shapes_list = [(mapping(g), class_id) for g in geoms]
        try:
            class_mask = rasterize(
                shapes_list,
                out_shape=(height, width),
                transform=transform,
                fill=0,
                dtype=np.uint8,
            )
            mask[class_mask > 0] = class_mask[class_mask > 0]
        except Exception as e:
            print(f"  Warning: rasterize failed for {class_name}: {e}")

    return mask


def generate_label(
    item_id: str,
    center_lat: float,
    center_lon: float,
    tile_path: Path,
    output_dir: Path = LABELS_DIR,
    profile=None,
    force: bool = False,
) -> Optional[dict]:
    """
    Generate ground truth label for a single item.
    Returns quality assessment dict, or None on failure.
    """
    if profile is None:
        profile = _default_profile()

    label_path = output_dir / f"{item_id}_label.tif"
    meta_path = output_dir / f"{item_id}_meta.json"

    if label_path.exists() and meta_path.exists() and not force:
        with open(meta_path) as f:
            return json.load(f)

    radius_m = profile.tile_size_m
    polygons = fetch_osm_polygons(
        center_lat, center_lon, profile, radius_m,
    )
    quality = assess_label_quality(polygons, profile)

    if quality["grade"] == "unusable":
        return {"item_id": item_id, "quality": quality, "usable": False}

    mask = rasterize_labels(polygons, tile_path, profile)
    if mask is None:
        return {"item_id": item_id, "quality": quality, "usable": False}

    output_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(tile_path) as src:
        raster_profile = src.profile.copy()

    raster_profile.update(count=1, dtype="uint8", compress="lzw", nodata=255)

    with rasterio.open(label_path, "w", **raster_profile) as dst:
        dst.write(mask, 1)

    meta = {
        "item_id": item_id,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "quality": quality,
        "usable": quality["grade"] in ("gold", "silver"),
        "label_path": str(label_path),
        "vertical": profile.name,
    }

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Log class distribution
    class_names = profile.class_names
    unique, counts = np.unique(mask, return_counts=True)
    total = mask.size
    print(f"  {item_id} labels ({quality['grade']}):")
    for cls_id, count in zip(unique, counts):
        name = class_names.get(cls_id, f"class_{cls_id}")
        pct = 100 * count / total
        print(f"    {name}: {pct:.1f}%")

    return meta


def build_test_set(
    courses_csv: Path,
    tiles_dir: Path = NAIP_TILES_DIR,
    labels_dir: Path = LABELS_DIR,
    test_set_dir: Path = TEST_SET_DIR,
    max_test: int = 60,
    max_val: int = 30,
    profile=None,
) -> dict:
    """
    Build train/validation/test splits from items with OSM labels.
    """
    if profile is None:
        profile = _default_profile()

    import csv

    items = []
    with open(courses_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("course_id") or row.get("item_id")
            tile = tiles_dir / f"{cid}.tif"
            if tile.exists():
                items.append({
                    "item_id": cid,
                    "center_lat": float(row["center_lat"]),
                    "center_lon": float(row["center_lon"]),
                    "tile_path": tile,
                })

    print(f"Generating labels for {len(items)} items with tiles...")

    usable = []
    for item in tqdm(items, desc="Generating labels"):
        meta = generate_label(
            item["item_id"],
            item["center_lat"],
            item["center_lon"],
            item["tile_path"],
            labels_dir,
            profile=profile,
        )
        if meta and meta.get("usable"):
            usable.append(meta)
        time.sleep(OVERPASS_DELAY_S)

    print(f"\n{len(usable)} items with usable OSM labels")

    rng = np.random.RandomState(42)
    rng.shuffle(usable)

    test = usable[:max_test]
    val = usable[max_test : max_test + max_val]
    train = usable[max_test + max_val :]

    test_set_dir.mkdir(parents=True, exist_ok=True)
    splits = {"test": test, "validation": val, "train": train}

    for split_name, split_data in splits.items():
        split_path = test_set_dir / f"{split_name}.json"
        with open(split_path, "w") as f:
            json.dump(split_data, f, indent=2)
        print(f"  {split_name}: {len(split_data)} items → {split_path}")

    return {
        "total_usable": len(usable),
        "test": len(test),
        "validation": len(val),
        "train": len(train),
    }


def _default_profile():
    """Load the default golf profile for backward compatibility."""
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
              help="Single tile to generate label for")
@click.option("--lat", type=float, help="Center latitude")
@click.option("--lon", type=float, help="Center longitude")
@click.option("--item-id", type=str, default="test_item")
@click.option("--courses", type=click.Path(exists=True),
              help="CSV for building full train/test split")
@click.option("--tiles-dir", type=click.Path(exists=True),
              default=str(NAIP_TILES_DIR))
@click.option("--output", type=click.Path(), default=str(LABELS_DIR))
@click.option("--vertical", type=str, default="golf",
              help="Vertical profile to use")
@click.option("--force", is_flag=True)
def main(tile, lat, lon, item_id, courses, tiles_dir, output, vertical, force):
    """Generate ground truth labels from OSM polygons."""
    pipeline_dir = str(Path(__file__).parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from pipeline.verticals.registry import get_vertical
    profile = get_vertical(vertical)

    output_dir = Path(output)

    if courses:
        build_test_set(
            Path(courses), Path(tiles_dir), output_dir, profile=profile,
        )
    elif tile and lat is not None and lon is not None:
        meta = generate_label(
            item_id, lat, lon, Path(tile), output_dir,
            profile=profile, force=force,
        )
        if meta:
            print(f"\n{'✓' if meta.get('usable') else '✗'} "
                  f"Quality: {meta['quality']['grade']}")
            print(json.dumps(meta["quality"]["counts"], indent=2))
    else:
        print("Provide --courses CSV or --tile with --lat/--lon.")
        sys.exit(1)


if __name__ == "__main__":
    main()
