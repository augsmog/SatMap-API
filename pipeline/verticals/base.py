"""
Abstract base class for vertical profiles.

Each industry vertical (golf, pool detection, agriculture, etc.)
implements this interface to plug into the generic pipeline.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class VerticalProfile(ABC):
    """
    Defines the configuration and processing rules for a single
    industry vertical. The pipeline orchestrator loads the appropriate
    profile and passes it to each stage.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this vertical (e.g., 'golf', 'pool_detection')."""
        ...

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name (e.g., 'Golf Course Mapping')."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Short description of what this vertical detects."""
        ...

    @property
    @abstractmethod
    def class_ids(self) -> dict[str, int]:
        """
        Mapping of class name to integer ID.
        Must include 'background' mapped to 0.
        Example: {"background": 0, "pool": 1, "building": 2}
        """
        ...

    @property
    def class_names(self) -> dict[int, str]:
        """Reverse mapping: integer ID to class name."""
        return {v: k for k, v in self.class_ids.items()}

    @property
    def class_map(self) -> dict[int, str]:
        """Non-background class IDs for export. Excludes background (0)."""
        return {v: k for k, v in self.class_ids.items() if v != 0}

    @property
    def num_classes(self) -> int:
        return len(self.class_ids)

    @property
    @abstractmethod
    def imagery_sources(self) -> list[str]:
        """
        Which imagery sources this vertical uses.
        Options: 'naip', 'sentinel2', 'lidar'
        """
        ...

    @property
    @abstractmethod
    def tile_size_m(self) -> int:
        """Tile size in meters per side, centered on target."""
        ...

    @abstractmethod
    def ndvi_thresholds(self) -> dict[str, float]:
        """
        NDVI threshold values for spectral classification.
        Keys are vertical-specific but typically include:
        - 'vegetation_high', 'vegetation_low', 'bare_ground', 'water'
        """
        ...

    @abstractmethod
    def spatial_heuristics(self) -> dict[str, Any]:
        """
        Area ranges, compactness thresholds, adjacency rules, etc.
        Structure is vertical-specific.
        """
        ...

    @abstractmethod
    def osm_overpass_query(self, bbox: str) -> str:
        """
        Overpass QL query template for fetching ground truth labels.
        bbox is formatted as "south,west,north,east".
        """
        ...

    @abstractmethod
    def osm_tag_to_class(self, tags: dict[str, str]) -> Optional[str]:
        """
        Map OSM element tags to a class name from this vertical.
        Returns None if the tags don't match any class.
        """
        ...

    @abstractmethod
    def classify_regions(
        self,
        ndvi: np.ndarray,
        pixel_size_m: float,
        rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Convert NDVI (and optionally RGB) arrays to a per-pixel class mask.

        This is the core segmentation logic for the vertical. Each vertical
        implements its own thresholding + spatial heuristics here.

        Args:
            ndvi: 2D NDVI array
            pixel_size_m: meters per pixel
            rgb: optional (3, H, W) RGB array for color-based detection

        Returns:
            2D uint8 array of class IDs matching self.class_ids
        """
        ...

    @abstractmethod
    def export_schema(self) -> dict[str, str]:
        """
        Maps class names to GeoJSON layer names for export output.
        Example: {"fairway": "fairways", "green": "greens"}
        """
        ...

    def quality_thresholds(self) -> dict[str, float]:
        """IoU thresholds for quality tiers. Override per vertical."""
        return {
            "silver": 0.60,
            "gold": 0.80,
        }

    def post_process_config(self) -> dict[str, Any]:
        """Polygon post-processing settings."""
        return {
            "simplify_tolerance_m": 1.5,
            "smooth_iterations": 2,
            "min_polygon_vertices": 4,
        }
