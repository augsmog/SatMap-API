"""
Vertical profiles for the SatMap segmentation pipeline.

Each vertical provides its own class definitions, NDVI thresholds,
spatial heuristics, OSM queries, and export schemas.
"""

from pipeline.verticals.base import VerticalProfile
from pipeline.verticals.registry import get_vertical, list_verticals

__all__ = ["VerticalProfile", "get_vertical", "list_verticals"]
