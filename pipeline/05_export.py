"""
Step 05: Export predictions to GeoJSON.

Converts raster class masks into GeoJSON FeatureCollections
organized by the vertical's export schema.

Each vertical defines its own export_schema() mapping class names
to output layer names.

Usage:
    python 05_export.py --course-id pebble-beach --lat 36.5 --lon -121.9
    python 05_export.py --courses courses.csv --output output/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import click
import numpy as np
from tqdm import tqdm

try:
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import shape, mapping, Polygon, MultiPolygon
    from shapely.ops import unary_union
except ImportError:
    print("Missing deps. Run: pip install rasterio shapely")
    sys.exit(1)

from config import (
    OUTPUT_DIR,
    SIMPLIFY_TOLERANCE_M,
    SMOOTH_ITERATIONS,
    MIN_POLYGON_VERTICES,
)
from utils.geo import (
    simplify_polygon,
    smooth_polygon,
    polygon_area_m2,
    polygon_compactness,
)


def _boundary_smoothness(poly: Polygon) -> float:
    """Measure how smooth a polygon boundary is (0.0 to 1.0)."""
    if not isinstance(poly, Polygon) or poly.is_empty:
        return 0.5
    original_length = poly.length
    if original_length == 0:
        return 0.5
    simplified = poly.simplify(
        poly.length * 0.02, preserve_topology=True,
    )
    ratio = simplified.length / original_length
    return float(min(max(ratio, 0.0), 1.0))


def _ndvi_strength_for_region(
    ndvi: np.ndarray,
    mask: np.ndarray,
    class_id: int,
    geom: Polygon,
    transform,
) -> float:
    """Measure NDVI differentiation for a polygon vs surroundings."""
    try:
        from rasterio.features import rasterize as _rasterize
        from scipy.ndimage import binary_dilation

        h, w = ndvi.shape
        region_mask = _rasterize(
            [(mapping(geom), 1)],
            out_shape=(h, w),
            transform=transform,
            fill=0,
            dtype=np.uint8,
        ).astype(bool)

        if region_mask.sum() < 4:
            return 0.5

        inner_ndvi = ndvi[region_mask]
        dilated = binary_dilation(region_mask, iterations=5)
        ring = dilated & ~region_mask & (mask != class_id)

        if ring.sum() < 4:
            return 0.5

        outer_ndvi = ndvi[ring]
        diff = abs(float(np.mean(inner_ndvi)) - float(np.mean(outer_ndvi)))
        spread = float(
            np.std(np.concatenate([inner_ndvi, outer_ndvi]))
        ) + 1e-6
        score = min(diff / spread, 2.0) / 2.0
        return float(score)
    except Exception:
        return 0.5


def compute_feature_confidence(
    feature: dict,
    class_name: str,
    class_count: int,
    ndvi: Optional[np.ndarray],
    mask: Optional[np.ndarray],
    class_id: int,
    transform,
) -> float:
    """Compute a confidence score (0.0-1.0) for a single GeoJSON feature."""
    props = feature["properties"]
    area_m2 = props.get("area_m2", 0)

    # Area score (simplified — domain-agnostic)
    area_score = min(area_m2 / 100, 1.0) if area_m2 > 0 else 0.1

    # Count score
    count_score = min(class_count / 5, 1.0) if class_count > 0 else 0.1

    # Boundary smoothness
    try:
        geom = shape(feature["geometry"])
        if isinstance(geom, Polygon):
            smooth_score = _boundary_smoothness(geom)
        elif isinstance(geom, MultiPolygon):
            scores = [_boundary_smoothness(p) for p in geom.geoms]
            smooth_score = float(np.mean(scores)) if scores else 0.5
        else:
            smooth_score = 0.5
    except Exception:
        smooth_score = 0.5

    # NDVI strength
    ndvi_score = 0.5
    if ndvi is not None and mask is not None:
        try:
            geom = shape(feature["geometry"])
            if isinstance(geom, MultiPolygon):
                geom = max(geom.geoms, key=lambda g: g.area)
            if isinstance(geom, Polygon):
                ndvi_score = _ndvi_strength_for_region(
                    ndvi, mask, class_id, geom, transform,
                )
        except Exception:
            ndvi_score = 0.5

    confidence = (
        0.30 * area_score
        + 0.20 * count_score
        + 0.20 * smooth_score
        + 0.30 * ndvi_score
    )
    return round(min(max(confidence, 0.0), 1.0), 3)


def mask_to_polygons(
    mask_path: Path,
    center_lat: float,
    profile=None,
    ndvi_path: Optional[Path] = None,
) -> dict[str, list[dict]]:
    """
    Convert a raster class mask to GeoJSON polygons per class.
    Returns dict mapping class name -> list of GeoJSON Feature dicts.
    """
    if profile is None:
        profile = _default_profile()

    class_map = profile.class_map
    post_config = profile.post_process_config()
    simplify_tol = post_config.get("simplify_tolerance_m", SIMPLIFY_TOLERANCE_M)
    smooth_iters = post_config.get("smooth_iterations", SMOOTH_ITERATIONS)
    min_verts = post_config.get("min_polygon_vertices", MIN_POLYGON_VERTICES)

    with rasterio.open(mask_path) as src:
        mask = src.read(1)
        transform = src.transform

    ndvi = None
    if ndvi_path and ndvi_path.exists():
        try:
            with rasterio.open(ndvi_path) as ndvi_src:
                ndvi = ndvi_src.read(1).astype(np.float32)
        except Exception:
            ndvi = None

    all_features = {}

    for class_id, class_name in class_map.items():
        binary = (mask == class_id).astype(np.uint8)

        if binary.sum() == 0:
            all_features[class_name] = []
            continue

        features = []
        for geom_dict, value in shapes(binary, transform=transform):
            if value != 1:
                continue

            poly = shape(geom_dict)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_valid or poly.is_empty:
                continue

            poly = simplify_polygon(poly, simplify_tol, center_lat)

            if isinstance(poly, Polygon):
                poly = smooth_polygon(poly, smooth_iters)
            elif isinstance(poly, MultiPolygon):
                smoothed = [
                    smooth_polygon(p, smooth_iters) for p in poly.geoms
                ]
                poly = MultiPolygon(smoothed)

            if not poly.is_valid:
                poly = poly.buffer(0)

            if isinstance(poly, Polygon):
                if len(poly.exterior.coords) < min_verts:
                    continue
            elif isinstance(poly, MultiPolygon):
                poly = MultiPolygon([
                    p for p in poly.geoms
                    if len(p.exterior.coords) >= min_verts
                ])
                if poly.is_empty:
                    continue

            area = polygon_area_m2(
                poly if isinstance(poly, Polygon)
                else list(poly.geoms)[0],
                center_lat,
            )

            feature = {
                "type": "Feature",
                "properties": {
                    "class": class_name,
                    "area_m2": round(area, 1),
                    "source": "satellite-ml",
                    "compactness": round(
                        polygon_compactness(poly)
                        if isinstance(poly, Polygon) else 0, 3
                    ),
                },
                "geometry": mapping(poly),
            }
            features.append(feature)

        class_count = len(features)
        for feat in features:
            feat["properties"]["confidence"] = compute_feature_confidence(
                feat, class_name, class_count,
                ndvi, mask, class_id, transform,
            )

        all_features[class_name] = features

    return all_features


def build_boundary(
    features: dict[str, list[dict]],
    center_lat: float,
) -> list[dict]:
    """Compute a boundary by taking the convex hull of all features."""
    all_geoms = []
    for class_features in features.values():
        for feat in class_features:
            geom = shape(feat["geometry"])
            if geom.is_valid:
                all_geoms.append(geom)

    if not all_geoms:
        return []

    merged = unary_union(all_geoms)
    hull = merged.convex_hull
    buffer_deg = 30 / (111_320 * abs(np.cos(np.radians(center_lat))))
    boundary = hull.buffer(buffer_deg)

    if not boundary.is_valid or boundary.is_empty:
        return []

    return [{
        "type": "Feature",
        "properties": {"class": "boundary", "source": "satellite-ml"},
        "geometry": mapping(boundary),
    }]


def export_item_polygons(
    item_id: str,
    center_lat: float,
    center_lon: float,
    mask_dir: Path = OUTPUT_DIR,
    output_dir: Optional[Path] = None,
    profile=None,
) -> Optional[Path]:
    """
    Export a single item's predictions to GeoJSON.
    Returns path to the output file, or None on failure.
    """
    if profile is None:
        profile = _default_profile()

    mask_path = mask_dir / item_id / "mask.tif"
    if not mask_path.exists():
        print(f"  No mask found for {item_id}")
        return None

    if output_dir is None:
        output_dir = mask_dir / item_id

    ndvi_path = mask_dir / item_id / "ndvi.tif"

    features = mask_to_polygons(
        mask_path, center_lat, profile=profile, ndvi_path=ndvi_path,
    )
    boundary_features = build_boundary(features, center_lat)

    # Compute mean confidence
    all_confidences = []
    for class_features in features.values():
        for feat in class_features:
            conf = feat["properties"].get("confidence")
            if conf is not None:
                all_confidences.append(conf)
    mean_conf = (
        float(np.mean(all_confidences)) if all_confidences else 0.0
    )

    # Build output using the vertical's export schema
    export_schema = profile.export_schema()

    output_data = {
        "metadata": {
            "item_id": item_id,
            "center_lat": center_lat,
            "center_lon": center_lon,
            "mean_confidence": round(mean_conf, 3),
            "source": "satellite-ml",
            "vertical": profile.name,
        },
        "boundary": {
            "type": "FeatureCollection",
            "features": boundary_features,
        },
    }

    # Add each class layer using the export schema naming
    for class_name, layer_name in export_schema.items():
        output_data[layer_name] = {
            "type": "FeatureCollection",
            "features": features.get(class_name, []),
        }

    # Write output
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "polygons.geojson"

    with open(output_path, "w") as f:
        json.dump(output_data, f)

    total_features = sum(
        len(fc["features"])
        for key, fc in output_data.items()
        if key != "metadata" and isinstance(fc, dict) and "features" in fc
    )
    size_kb = output_path.stat().st_size / 1024

    print(
        f"  {item_id}: {total_features} features, {size_kb:.0f} KB, "
        f"confidence={mean_conf:.3f}"
    )

    for layer_name, fc in output_data.items():
        if layer_name == "metadata":
            continue
        if isinstance(fc, dict) and fc.get("features"):
            print(f"    {layer_name}: {len(fc['features'])}")

    return output_path


def export_batch(
    courses_csv: Path,
    mask_dir: Path = OUTPUT_DIR,
    output_dir: Optional[Path] = None,
    limit: Optional[int] = None,
    profile=None,
) -> dict:
    """Export GeoJSON for all items that have prediction masks."""
    if profile is None:
        profile = _default_profile()

    import csv

    items = []
    with open(courses_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            items.append({
                "item_id": row.get("course_id") or row.get("item_id"),
                "center_lat": float(row["center_lat"]),
                "center_lon": float(row["center_lon"]),
            })

    if limit:
        items = items[:limit]

    print(f"Exporting GeoJSON for {len(items)} items...")
    stats = {"exported": 0, "skipped": 0, "failed": 0}

    for item in tqdm(items, desc="Exporting"):
        item_mask = mask_dir / item["item_id"] / "mask.tif"
        if not item_mask.exists():
            stats["skipped"] += 1
            continue

        result = export_item_polygons(
            item["item_id"],
            item["center_lat"],
            item["center_lon"],
            mask_dir,
            output_dir / item["item_id"] if output_dir else None,
            profile=profile,
        )

        if result:
            stats["exported"] += 1
        else:
            stats["failed"] += 1

    print(
        f"\nDone: {stats['exported']} exported, "
        f"{stats['skipped']} skipped, {stats['failed']} failed"
    )
    return stats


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
@click.option("--course-id", "item_id", type=str,
              help="Single item to export")
@click.option("--lat", type=float, help="Center latitude")
@click.option("--lon", type=float, help="Center longitude")
@click.option("--courses", type=click.Path(exists=True),
              help="CSV for batch export")
@click.option("--mask-dir", type=click.Path(), default=str(OUTPUT_DIR))
@click.option("--output", type=click.Path(), default=None)
@click.option("--limit", type=int, default=None)
@click.option("--vertical", type=str, default="golf",
              help="Vertical profile to use")
def main(item_id, lat, lon, courses, mask_dir, output, limit, vertical):
    """Export prediction masks to GeoJSON."""
    pipeline_dir = str(Path(__file__).parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from pipeline.verticals.registry import get_vertical
    profile = get_vertical(vertical)

    mask_dir = Path(mask_dir)

    if courses:
        out = Path(output) if output else None
        export_batch(Path(courses), mask_dir, out, limit, profile=profile)
    elif item_id and lat is not None and lon is not None:
        out = Path(output) if output else None
        result = export_item_polygons(
            item_id, lat, lon, mask_dir, out, profile=profile,
        )
        if result:
            print(f"\n✓ GeoJSON saved to {result}")
    else:
        print("Provide --courses CSV or --course-id with --lat/--lon")
        sys.exit(1)


if __name__ == "__main__":
    main()
