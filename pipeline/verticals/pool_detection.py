"""
Pool & Structure Detection vertical.

Detects swimming pools, buildings, patios/decks, and vegetation
from NAIP imagery. Designed for county tax assessment — identifies
unpermitted pools and structures.

Priority: V3, Composite 8.50 (highest)
Transfer: Golf water hazard detection → pool detection
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy import ndimage
from skimage import measure, morphology

from pipeline.verticals.base import VerticalProfile
from pipeline.verticals.registry import register


@register
class PoolDetectionProfile(VerticalProfile):

    @property
    def name(self) -> str:
        return "pool_detection"

    @property
    def display_name(self) -> str:
        return "Pool & Structure Detection"

    @property
    def description(self) -> str:
        return (
            "Detect swimming pools, buildings, and accessory structures "
            "for tax assessment and property analysis"
        )

    @property
    def class_ids(self) -> dict[str, int]:
        return {
            "background": 0,
            "pool": 1,
            "building": 2,
            "patio_deck": 3,
            "vegetation": 4,
        }

    @property
    def imagery_sources(self) -> list[str]:
        return ["naip"]

    @property
    def tile_size_m(self) -> int:
        return 500  # Residential scale

    def ndvi_thresholds(self) -> dict[str, float]:
        return {
            "vegetation_high": 0.35,
            "vegetation_low": 0.20,
            "bare_ground": 0.12,
            "water": -0.05,
            "impervious": 0.10,
        }

    def spatial_heuristics(self) -> dict[str, Any]:
        return {
            "min_pool_area_m2": 10,
            "max_pool_area_m2": 200,
            "pool_compactness_min": 0.4,
            "min_building_area_m2": 50,
            "max_building_area_m2": 2000,
            "min_patio_area_m2": 10,
            "max_patio_area_m2": 500,
            "pool_blue_threshold": 0.15,
            "pool_must_adjoin_building": True,
            "building_adjacency_radius_px": 5,
        }

    def osm_overpass_query(self, bbox: str) -> str:
        return f"""
        [out:json][timeout:25];
        (
          way["leisure"="swimming_pool"]({bbox});
          way["building"]({bbox});
          way["landuse"="residential"]({bbox});
          way["man_made"="swimming_pool"]({bbox});
          relation["building"]({bbox});
        );
        out body;
        >;
        out skel qt;
        """

    def osm_tag_to_class(self, tags: dict[str, str]) -> Optional[str]:
        leisure = tags.get("leisure", "")
        man_made = tags.get("man_made", "")
        building = tags.get("building", "")

        if leisure == "swimming_pool" or man_made == "swimming_pool":
            return "pool"
        if building:
            return "building"
        return None

    def classify_regions(
        self,
        ndvi: np.ndarray,
        pixel_size_m: float,
        rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Pool detection using NDVI + blue-channel analysis."""
        thresholds = self.ndvi_thresholds()
        heuristics = self.spatial_heuristics()
        cid = self.class_ids

        h, w = ndvi.shape
        pixel_area_m2 = pixel_size_m ** 2
        mask = np.full((h, w), cid["background"], dtype=np.uint8)

        # Step 1: Vegetation (high NDVI)
        veg_mask = ndvi >= thresholds["vegetation_high"]
        mask[veg_mask] = cid["vegetation"]

        # Step 2: Water candidates (very low NDVI) — pool candidates
        water_mask = ndvi < thresholds["water"]

        # Step 3: Impervious surfaces (low NDVI, not water)
        impervious_mask = (
            (ndvi >= thresholds["water"])
            & (ndvi < thresholds["impervious"])
        )

        # Step 4: Blue-channel analysis for pool confirmation
        blue_boost = np.zeros((h, w), dtype=bool)
        if rgb is not None and rgb.shape[0] >= 3:
            red = rgb[0].astype(np.float32)
            green = rgb[1].astype(np.float32)
            blue = rgb[2].astype(np.float32)
            total = red + green + blue + 1e-10
            blue_ratio = blue / total
            # Pools appear distinctly blue in NAIP imagery
            blue_boost = blue_ratio > heuristics["pool_blue_threshold"]

        # Combine water + blue for pool candidates
        pool_candidates = water_mask | (blue_boost & (ndvi < 0.1))

        # Step 5: Building detection from impervious surfaces
        imp_labeled, _ = ndimage.label(impervious_mask)
        imp_regions = measure.regionprops(imp_labeled)

        for region in imp_regions:
            area_m2 = region.area * pixel_area_m2
            region_mask = imp_labeled == region.label
            if (
                heuristics["min_building_area_m2"]
                <= area_m2
                <= heuristics["max_building_area_m2"]
            ):
                mask[region_mask] = cid["building"]
            elif (
                heuristics["min_patio_area_m2"]
                <= area_m2
                <= heuristics["max_patio_area_m2"]
            ):
                mask[region_mask] = cid["patio_deck"]

        # Step 6: Pool extraction with spatial constraints
        pool_labeled, _ = ndimage.label(pool_candidates)
        pool_regions = measure.regionprops(pool_labeled)

        for region in pool_regions:
            area_m2 = region.area * pixel_area_m2
            if not (
                heuristics["min_pool_area_m2"]
                <= area_m2
                <= heuristics["max_pool_area_m2"]
            ):
                continue

            perimeter = region.perimeter
            compactness = (
                (4 * np.pi * region.area) / (perimeter ** 2)
                if perimeter > 0 else 0
            )
            if compactness < heuristics["pool_compactness_min"]:
                continue

            region_mask = pool_labeled == region.label

            # Pools must be adjacent to a building
            if heuristics["pool_must_adjoin_building"]:
                radius = heuristics["building_adjacency_radius_px"]
                dilated = morphology.binary_dilation(
                    region_mask,
                    morphology.disk(radius),
                )
                neighbors = mask[dilated & ~region_mask]
                if not np.any(neighbors == cid["building"]):
                    continue

            mask[region_mask] = cid["pool"]

        # Cleanup: remove tiny isolated regions
        for cls_name in ["pool", "building", "patio_deck"]:
            cls_mask = mask == cid[cls_name]
            cleaned = morphology.remove_small_objects(cls_mask, min_size=3)
            mask[cls_mask & ~cleaned] = cid["background"]

        return mask

    def export_schema(self) -> dict[str, str]:
        return {
            "pool": "pools",
            "building": "buildings",
            "patio_deck": "patios_decks",
            "vegetation": "vegetation",
        }
