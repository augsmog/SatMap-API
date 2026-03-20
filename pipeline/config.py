"""
Pipeline configuration — vertical-agnostic settings.

Vertical-specific settings (NDVI thresholds, class IDs, spatial heuristics)
live in pipeline/verticals/{name}.py. This file contains only shared
infrastructure config: paths, STAC URLs, rate limits, experiment tracking.

Karpathy rule: know your config.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────
PIPELINE_ROOT = Path(__file__).parent
DATA_DIR = PIPELINE_ROOT / "data"
NAIP_TILES_DIR = DATA_DIR / "naip_tiles"
SENTINEL2_TILES_DIR = DATA_DIR / "sentinel2_tiles"
LABELS_DIR = DATA_DIR / "labels"
TEST_SET_DIR = DATA_DIR / "test_set"
OUTPUT_DIR = PIPELINE_ROOT / "output"
EXPERIMENTS_DIR = PIPELINE_ROOT / "experiments"

# ── NAIP Settings ──────────────────────────────────────────────────────
# NAIP is available on AWS Open Data (no key needed)
NAIP_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
NAIP_COLLECTION = "naip"
NAIP_TARGET_RESOLUTION = 0.6  # meters/pixel (NAIP native)
# Preferred NAIP year — most recent complete coverage
NAIP_PREFERRED_YEARS = [2023, 2022, 2021, 2024]

# ── Sentinel-2 Settings ───────────────────────────────────────────────
SENTINEL2_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
SENTINEL2_COLLECTION = "sentinel-2-l2a"
SENTINEL2_TARGET_RESOLUTION = 10.0  # meters/pixel
SENTINEL2_MAX_CLOUD_COVER = 20  # percent

# ── Polygon Post-Processing (shared defaults) ────────────────────────
SIMPLIFY_TOLERANCE_M = 1.5    # Douglas-Peucker simplification tolerance
SMOOTH_ITERATIONS = 2          # Chaikin smoothing iterations
MIN_POLYGON_VERTICES = 4       # Drop degenerate polygons

# ── Mapbox (validation imagery) ──────────────────────────────────────
MAPBOX_ACCESS_TOKEN = os.getenv("MAPBOX_ACCESS_TOKEN", "")
MAPBOX_STYLE = "mapbox/satellite-v9"
MAPBOX_ZOOM = 17               # ~1.2m/pixel — good for visual validation
MAPBOX_TILE_SIZE = 512

# ── API Rate Limits ──────────────────────────────────────────────────
OVERPASS_DELAY_S = 1.0         # Seconds between Overpass requests
NAIP_CONCURRENT_DOWNLOADS = 4  # Parallel NAIP tile downloads
MAPBOX_REQUESTS_PER_MIN = 600  # Stay well under rate limits

# ── Experiment Tracking ──────────────────────────────────────────────
# Every run gets a unique experiment ID
# Format: {experiment_name}_{timestamp}
EXPERIMENT_LOG = EXPERIMENTS_DIR / "leaderboard.json"

# ── Legacy Compatibility ─────────────────────────────────────────────
# These are re-exported for pipeline stages that haven't been fully
# migrated to use vertical profiles yet. They default to golf values.
# TODO: Remove once all stages use profile.ndvi_thresholds() etc.
NAIP_TILE_SIZE_M = 1500
NDVI_MAINTAINED_GRASS = 0.40
NDVI_LIGHT_ROUGH = 0.25
NDVI_BARE_GROUND = 0.12
NDVI_WATER = -0.05
MIN_GREEN_AREA_M2 = 200
MAX_GREEN_AREA_M2 = 2500
MIN_FAIRWAY_AREA_M2 = 500
MIN_BUNKER_AREA_M2 = 15
MAX_BUNKER_AREA_M2 = 1500
MIN_WATER_AREA_M2 = 50
GREEN_COMPACTNESS_THRESHOLD = 0.4
GREEN_SEARCH_RADIUS_M = 50
TEST_SET_SIZE = 60
VALIDATION_SET_SIZE = 30
CLASSES = ["fairway", "green", "bunker", "water", "tee_box"]
SILVER_PLUS_MIN_IOU = 0.60
GOLD_ML_MIN_IOU = 0.80
