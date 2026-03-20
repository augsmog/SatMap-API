"""
Agriculture / Precision Farming vertical.

Detects field boundaries, crop areas, water features, buildings,
and tree lines from NAIP and Sentinel-2 imagery.

Priority: V1, Composite 7.75
Transfer: Golf fairway segmentation → field boundary detection
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy import ndimage
from skimage import measure, morphology

from pipeline.verticals.base import VerticalProfile
from pipeline.verticals.registry import register


@register
class AgricultureProfile(VerticalProfile):

    @property
    def name(self) -> str:
        return "agriculture"

    @property
    def display_name(self) -> str:
        return "Agriculture / Precision Farming"

    @property
    def description(self) -> str:
        return (
            "Detect field boundaries, crop health, water features, "
            "and farm infrastructure for precision agriculture"
        )

    @property
    def class_ids(self) -> dict[str, int]:
        return {
            "background": 0,
            "field": 1,
            "field_boundary": 2,
            "water": 3,
            "building": 4,
            "tree_line": 5,
        }

    @property
    def imagery_sources(self) -> list[str]:
        return ["naip", "sentinel2"]

    @property
    def tile_size_m(self) -> int:
        return 3000  # Farm scale — larger than golf

    def ndvi_thresholds(self) -> dict[str, float]:
        return {
            "healthy_crop": 0.40,
            "stressed_crop": 0.25,
            "fallow": 0.15,
            "bare_soil": 0.10,
            "water": -0.05,
            "tree_canopy": 0.55,
        }

    def spatial_heuristics(self) -> dict[str, Any]:
        return {
            "min_field_area_m2": 10_000,
            "max_field_area_m2": 2_000_000,
            "min_water_area_m2": 100,
            "min_building_area_m2": 50,
            "max_building_area_m2": 5000,
            "min_tree_line_area_m2": 200,
            "field_boundary_width_px": 3,
            "field_compactness_max": 0.8,
        }

    def osm_overpass_query(self, bbox: str) -> str:
        return f"""
        [out:json][timeout:25];
        (
          way["landuse"="farmland"]({bbox});
          way["landuse"="orchard"]({bbox});
          way["landuse"="vineyard"]({bbox});
          way["landuse"="meadow"]({bbox});
          way["natural"="water"]({bbox});
          way["water"~"."]({bbox});
          way["waterway"~"."]({bbox});
          way["building"="farm"]({bbox});
          way["building"="barn"]({bbox});
          way["building"="farm_auxiliary"]({bbox});
          way["barrier"="fence"]({bbox});
          way["barrier"="hedge"]({bbox});
          relation["landuse"="farmland"]({bbox});
          relation["natural"="water"]({bbox});
        );
        out body;
        >;
        out skel qt;
        """

    def osm_tag_to_class(self, tags: dict[str, str]) -> Optional[str]:
        landuse = tags.get("landuse", "")
        natural = tags.get("natural", "")
        building = tags.get("building", "")
        barrier = tags.get("barrier", "")

        if landuse in ("farmland", "orchard", "vineyard", "meadow"):
            return "field"
        if natural == "water" or "water" in tags or "waterway" in tags:
            return "water"
        if building in ("farm", "barn", "farm_auxiliary") or building:
            return "building"
        if barrier in ("fence", "hedge") or natural == "tree_row":
            return "field_boundary"
        return None

    def classify_regions(
        self,
        ndvi: np.ndarray,
        pixel_size_m: float,
        rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Agriculture segmentation: fields, boundaries, water, buildings."""
        thresholds = self.ndvi_thresholds()
        heuristics = self.spatial_heuristics()
        cid = self.class_ids

        h, w = ndvi.shape
        pixel_area_m2 = pixel_size_m ** 2
        mask = np.full((h, w), cid["background"], dtype=np.uint8)

        # Step 1: Water (very low NDVI)
        water_mask = ndvi < thresholds["water"]
        mask[water_mask] = cid["water"]

        # Step 2: Tree canopy (very high NDVI)
        tree_mask = ndvi >= thresholds["tree_canopy"]

        # Step 3: Crop / field areas (moderate to high NDVI)
        crop_mask = (
            (ndvi >= thresholds["fallow"])
            & (ndvi < thresholds["tree_canopy"])
        )

        # Step 4: Bare soil / impervious (low NDVI, not water)
        bare_mask = (
            (ndvi >= thresholds["water"])
            & (ndvi < thresholds["bare_soil"])
        )

        # Step 5: Classify tree lines from tree canopy regions
        tree_labeled, _ = ndimage.label(tree_mask)
        tree_regions = measure.regionprops(tree_labeled)

        for region in tree_regions:
            area_m2 = region.area * pixel_area_m2
            region_mask = tree_labeled == region.label
            if area_m2 >= heuristics["min_tree_line_area_m2"]:
                mask[region_mask] = cid["tree_line"]

        # Step 6: Classify crop fields from connected crop regions
        crop_labeled, _ = ndimage.label(crop_mask)
        crop_regions = measure.regionprops(crop_labeled)

        for region in crop_regions:
            area_m2 = region.area * pixel_area_m2
            region_mask = crop_labeled == region.label

            if area_m2 >= heuristics["min_field_area_m2"]:
                mask[region_mask] = cid["field"]

        # Step 7: Extract field boundaries using edge detection
        field_mask = mask == cid["field"]
        if field_mask.any():
            eroded = morphology.binary_erosion(
                field_mask,
                morphology.disk(heuristics["field_boundary_width_px"]),
            )
            boundary = field_mask & ~eroded
            mask[boundary] = cid["field_boundary"]

        # Step 8: Buildings from bare/impervious surfaces
        bare_labeled, _ = ndimage.label(bare_mask)
        bare_regions = measure.regionprops(bare_labeled)

        for region in bare_regions:
            area_m2 = region.area * pixel_area_m2
            region_mask = bare_labeled == region.label
            if (
                heuristics["min_building_area_m2"]
                <= area_m2
                <= heuristics["max_building_area_m2"]
            ):
                mask[region_mask] = cid["building"]

        # Clean up small water regions
        water_labeled, _ = ndimage.label(mask == cid["water"])
        water_regions = measure.regionprops(water_labeled)
        for region in water_regions:
            if region.area * pixel_area_m2 < heuristics["min_water_area_m2"]:
                mask[water_labeled == region.label] = cid["background"]

        # Morphological cleanup
        for cls_name in ["field", "building", "tree_line"]:
            cls_mask = mask == cid[cls_name]
            cleaned = morphology.remove_small_objects(cls_mask, min_size=5)
            mask[cls_mask & ~cleaned] = cid["background"]

        return mask

    def export_schema(self) -> dict[str, str]:
        return {
            "field": "fields",
            "field_boundary": "field_boundaries",
            "water": "water_features",
            "building": "farm_buildings",
            "tree_line": "tree_lines",
        }
