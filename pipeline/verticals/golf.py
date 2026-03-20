"""
Golf course mapping vertical.

Extracts fairways, greens, bunkers, water hazards, and tee boxes
from NAIP imagery. This is the original FairwayIQ pipeline logic,
preserved as a vertical for backward compatibility.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy import ndimage
from skimage import measure, morphology

from pipeline.verticals.base import VerticalProfile
from pipeline.verticals.registry import register


@register
class GolfProfile(VerticalProfile):

    @property
    def name(self) -> str:
        return "golf"

    @property
    def display_name(self) -> str:
        return "Golf Course Mapping"

    @property
    def description(self) -> str:
        return "Segment fairways, greens, bunkers, water, and tee boxes"

    @property
    def class_ids(self) -> dict[str, int]:
        return {
            "background": 0,
            "fairway": 1,
            "green": 2,
            "bunker": 3,
            "water": 4,
            "tee_box": 5,
            "rough": 6,
        }

    @property
    def imagery_sources(self) -> list[str]:
        return ["naip"]

    @property
    def tile_size_m(self) -> int:
        return 1500

    def ndvi_thresholds(self) -> dict[str, float]:
        return {
            "maintained_grass": 0.40,
            "light_rough": 0.25,
            "bare_ground": 0.12,
            "water": -0.05,
        }

    def spatial_heuristics(self) -> dict[str, Any]:
        return {
            "min_green_area_m2": 200,
            "max_green_area_m2": 2500,
            "min_fairway_area_m2": 500,
            "min_bunker_area_m2": 15,
            "max_bunker_area_m2": 1500,
            "min_water_area_m2": 50,
            "green_compactness_threshold": 0.4,
            "green_search_radius_m": 50,
        }

    def osm_overpass_query(self, bbox: str) -> str:
        return f"""
        [out:json][timeout:25];
        (
          way["golf"="fairway"]({bbox});
          way["golf"="green"]({bbox});
          way["golf"="putting_green"]({bbox});
          way["golf"="bunker"]({bbox});
          way["golf"="tee"]({bbox});
          way["natural"="sand"]["golf"="bunker"]({bbox});
          way["natural"="water"]({bbox});
          way["water"~"."]({bbox});
          relation["natural"="water"]({bbox});
          relation["golf"="fairway"]({bbox});
        );
        out body;
        >;
        out skel qt;
        """

    def osm_tag_to_class(self, tags: dict[str, str]) -> Optional[str]:
        golf_tag = tags.get("golf", "")
        natural_tag = tags.get("natural", "")

        if golf_tag == "fairway":
            return "fairway"
        if golf_tag in ("green", "putting_green"):
            return "green"
        if golf_tag == "bunker" or (natural_tag == "sand" and golf_tag):
            return "bunker"
        if golf_tag == "tee":
            return "tee_box"
        if natural_tag == "water" or "water" in tags:
            return "water"
        return None

    def classify_regions(
        self,
        ndvi: np.ndarray,
        pixel_size_m: float,
        rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Golf-specific NDVI segmentation with spatial heuristics."""
        thresholds = self.ndvi_thresholds()
        heuristics = self.spatial_heuristics()
        cid = self.class_ids

        h, w = ndvi.shape
        pixel_area_m2 = pixel_size_m ** 2
        mask = np.full((h, w), cid["background"], dtype=np.uint8)

        # Water: very low NDVI
        mask[ndvi < thresholds["water"]] = cid["water"]

        # Bare ground mask (for bunker extraction)
        bare_mask = (
            (ndvi >= thresholds["water"])
            & (ndvi < thresholds["bare_ground"])
        )

        # Maintained grass: high NDVI
        maintained_mask = ndvi >= thresholds["maintained_grass"]

        # Connected component analysis on maintained grass
        labeled, _ = ndimage.label(maintained_mask)
        regions = measure.regionprops(labeled)

        for region in regions:
            area_m2 = region.area * pixel_area_m2
            perimeter = region.perimeter
            compactness = (
                (4 * np.pi * region.area) / (perimeter ** 2)
                if perimeter > 0 else 0
            )
            region_mask = labeled == region.label

            # Greens: compact, correct size range
            if (
                heuristics["min_green_area_m2"]
                <= area_m2
                <= heuristics["max_green_area_m2"]
                and compactness >= heuristics["green_compactness_threshold"]
            ):
                if compactness >= 0.5:
                    mask[region_mask] = cid["green"]
                    continue

            # Fairways: elongated, large maintained grass
            if (
                area_m2 >= heuristics["min_fairway_area_m2"]
                and compactness < 0.35
            ):
                mask[region_mask] = cid["fairway"]
                continue

            # Tee boxes: medium areas, moderately compact
            if 80 <= area_m2 <= 800 and compactness >= 0.3:
                mask[region_mask] = cid["tee_box"]
                continue

            # Remaining large maintained areas
            if area_m2 >= heuristics["min_fairway_area_m2"]:
                mask[region_mask] = cid["fairway"]

        # Extract bunkers from bare ground
        bare_labeled, _ = ndimage.label(bare_mask)
        bare_regions = measure.regionprops(bare_labeled)

        for region in bare_regions:
            area_m2 = region.area * pixel_area_m2
            if (
                heuristics["min_bunker_area_m2"]
                <= area_m2
                <= heuristics["max_bunker_area_m2"]
            ):
                region_mask = bare_labeled == region.label
                dilated = morphology.binary_dilation(
                    region_mask, morphology.disk(3)
                )
                neighbor_classes = mask[dilated & ~region_mask]
                if np.any(
                    (neighbor_classes == cid["fairway"])
                    | (neighbor_classes == cid["green"])
                ):
                    mask[region_mask] = cid["bunker"]

        # Clean up small water regions
        water_labeled, _ = ndimage.label(mask == cid["water"])
        water_regions = measure.regionprops(water_labeled)
        for region in water_regions:
            if region.area * pixel_area_m2 < heuristics["min_water_area_m2"]:
                mask[water_labeled == region.label] = cid["background"]

        # Morphological cleanup
        for cls_name in ["fairway", "green", "bunker", "tee_box"]:
            cls_mask = mask == cid[cls_name]
            cleaned = morphology.remove_small_objects(cls_mask, min_size=5)
            mask[cls_mask & ~cleaned] = cid["background"]

        return mask

    def export_schema(self) -> dict[str, str]:
        return {
            "fairway": "fairways",
            "green": "greens",
            "bunker": "bunkers",
            "water": "water",
            "tee_box": "tee_boxes",
        }

    def quality_thresholds(self) -> dict[str, float]:
        return {"silver": 0.60, "gold": 0.80}
