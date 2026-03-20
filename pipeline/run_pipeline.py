"""
End-to-end Pipeline Runner with Experiment Tracking.

Orchestrates: fetch → segment → label → evaluate → export

Supports multiple industry verticals via the --vertical flag.
Each vertical provides its own class definitions, thresholds,
and processing rules.

Karpathy workflow:
  1. Run baseline with default config
  2. Read the numbers
  3. Change ONE thing
  4. Run again
  5. Did the number go up? Keep. Down? Revert.
  6. Repeat.

Usage:
    # Golf (default vertical)
    python run_pipeline.py --courses courses.csv --experiment ndvi-v1

    # Pool detection
    python run_pipeline.py --vertical pool_detection --courses parcels.csv \
        --experiment pool-v1

    # Agriculture
    python run_pipeline.py --vertical agriculture --courses fields.csv \
        --experiment ag-v1

    # Just re-evaluate after changing thresholds
    python run_pipeline.py --vertical golf --eval-only --experiment ndvi-v2 \
        --notes "raised maintained_grass from 0.40 to 0.45"

    # Export production GeoJSON
    python run_pipeline.py --export --courses courses.csv --min-confidence 0.60

    # Leaderboard
    python run_pipeline.py --leaderboard

    # Compare two experiments
    python run_pipeline.py --compare exp1 exp2

    # List available verticals
    python run_pipeline.py --list-verticals
"""

import importlib
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import click

from config import (
    NAIP_TILES_DIR,
    LABELS_DIR,
    OUTPUT_DIR,
    EXPERIMENTS_DIR,
    TEST_SET_DIR,
)


# ── Import helpers ─────────────────────────────────────────────────────
# Python module names can't start with digits, so we use importlib.
# Each helper lazily imports its module on first call.

_pipeline_dir = Path(__file__).parent


def _get_module(filename: str):
    """Import a digit-prefixed module using importlib."""
    module_name = filename.replace(".py", "")
    spec = importlib.util.spec_from_file_location(
        module_name, str(_pipeline_dir / filename)
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lazy(filename: str):
    """Return a lazy-loading wrapper that imports the module on first access."""
    _cache = {}

    def _get():
        if "mod" not in _cache:
            _cache["mod"] = _get_module(filename)
        return _cache["mod"]

    return _get


_mod_01 = _lazy("01_fetch_naip.py")
_mod_02 = _lazy("02_ndvi_baseline.py")
_mod_03 = _lazy("03_label_generator.py")
_mod_04 = _lazy("04_eval.py")
_mod_05 = _lazy("05_export.py")


def _load_vertical(name: str):
    """Load a vertical profile by name."""
    # Add pipeline dir to sys.path so verticals can import properly
    pipeline_dir = str(Path(__file__).parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)

    # Also add parent dir so 'pipeline.verticals' package imports work
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from pipeline.verticals.registry import get_vertical
    return get_vertical(name)


@click.command()
@click.option("--vertical", type=str, default="golf",
              help="Vertical profile: golf, pool_detection, agriculture")
@click.option("--courses", type=click.Path(exists=True),
              help="CSV file: course_id, center_lat, center_lon")
@click.option("--experiment", type=str,
              help="Experiment name for tracking")
@click.option("--notes", type=str, default="",
              help="Notes for this experiment run")
@click.option("--limit", type=int, default=None,
              help="Max items to process")
@click.option("--skip-fetch", is_flag=True,
              help="Skip imagery fetching (use cached)")
@click.option("--skip-segment", is_flag=True,
              help="Skip segmentation (use existing masks)")
@click.option("--eval-only", is_flag=True,
              help="Only run evaluation (skip fetch + segment)")
@click.option("--export", "do_export", is_flag=True,
              help="Export GeoJSON for production use")
@click.option("--min-confidence", type=float, default=0.60,
              help="Min IoU confidence for export (default 0.60)")
@click.option("--leaderboard", is_flag=True,
              help="Print experiment leaderboard")
@click.option("--compare", nargs=2, type=str, default=None,
              help="Compare two experiments")
@click.option("--list-verticals", is_flag=True,
              help="List available verticals")
@click.option("--force", is_flag=True,
              help="Force re-process even if cached")
def main(
    vertical, courses, experiment, notes, limit, skip_fetch, skip_segment,
    eval_only, do_export, min_confidence, leaderboard, compare,
    list_verticals, force,
):
    """
    SatMap Geospatial Segmentation Pipeline.

    Karpathy method: measure → change one thing → measure again.
    """
    from utils.metrics import ExperimentTracker

    tracker = ExperimentTracker(EXPERIMENTS_DIR)

    # ── List verticals ──────────────────────────────────────────
    if list_verticals:
        _list_all_verticals()
        return

    # ── Quick commands (no courses needed) ─────────────────────
    if leaderboard:
        print(tracker.print_leaderboard())
        return

    if compare:
        print(tracker.compare(compare[0], compare[1]))
        return

    # ── Load vertical profile ──────────────────────────────────
    profile = _load_vertical(vertical)
    print(f"\n  Vertical: {profile.display_name}")
    print(f"  Classes: {list(profile.class_ids.keys())}")
    print(f"  Imagery: {profile.imagery_sources}")

    # ── Eval-only mode ─────────────────────────────────────────
    if eval_only:
        if not experiment:
            print("--eval-only requires --experiment name")
            sys.exit(1)

        mod_04 = _mod_04()
        config = mod_04.get_current_config()
        mod_04.evaluate_test_set(
            experiment_name=experiment,
            config=config,
            pred_dir=OUTPUT_DIR,
            label_dir=LABELS_DIR,
            test_set_path=TEST_SET_DIR / "test.json",
            notes=notes,
        )
        return

    # ── Full pipeline requires input data ──────────────────────
    if not courses:
        print("Provide --courses CSV, --eval-only, --leaderboard, "
              "--compare, or --list-verticals")
        sys.exit(1)

    courses_path = Path(courses)
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"  SATMAP SEGMENTATION PIPELINE")
    print(f"  Vertical: {profile.display_name}")
    print(f"  Experiment: {experiment or 'unnamed'}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    # ── Step 1: Fetch imagery ────────────────────────────────
    if not skip_fetch and not eval_only:
        print("Step 1/4: Fetching imagery...")
        fetch_stats = _mod_01().fetch_batch(
            courses_path, NAIP_TILES_DIR, limit=limit, force=force,
        )
        print(f"  Fetch: {fetch_stats}\n")
    else:
        print("Step 1/4: Skipped (using cached tiles)\n")

    # ── Step 2: Segmentation ─────────────────────────────────
    if not skip_segment and not eval_only:
        print(f"Step 2/4: Running {profile.name} segmentation...")
        seg_stats = _mod_02().segment_batch(
            NAIP_TILES_DIR, OUTPUT_DIR, limit=limit, profile=profile,
        )
        print(f"  Segment: {seg_stats}\n")
    else:
        print("Step 2/4: Skipped (using existing masks)\n")

    # ── Step 3: Generate labels (if test set doesn't exist) ──
    test_set_path = TEST_SET_DIR / "test.json"
    if not test_set_path.exists():
        print("Step 3/4: Generating ground truth labels from OSM...")
        split_stats = _mod_03().build_test_set(
            courses_path, NAIP_TILES_DIR, LABELS_DIR, profile=profile,
        )
        print(f"  Labels: {split_stats}\n")
    else:
        print("Step 3/4: Skipped (test set already exists)\n")

    # ── Step 4: Evaluate ─────────────────────────────────────
    if experiment:
        print("Step 4/4: Running evaluation...")
        mod_04 = _mod_04()

        config = mod_04.get_current_config()
        metrics = mod_04.evaluate_test_set(
            experiment_name=experiment,
            config=config,
            pred_dir=OUTPUT_DIR,
            label_dir=LABELS_DIR,
            test_set_path=test_set_path,
            notes=notes,
        )

        # Show leaderboard
        print(tracker.print_leaderboard())
    else:
        print("Step 4/4: Skipped (no --experiment name provided)\n")

    # ── Optional: Export GeoJSON ─────────────────────────────
    if do_export:
        print(f"\nExporting GeoJSON (min confidence: {min_confidence})...")
        export_stats = _mod_05().export_batch(
            courses_path, OUTPUT_DIR, limit=limit, profile=profile,
        )
        print(f"  Export: {export_stats}")

    # ── Done ─────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  Pipeline complete in {elapsed:.0f}s")
    print(f"{'='*60}\n")


def _list_all_verticals():
    """Print all available verticals."""
    pipeline_dir = str(Path(__file__).parent)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    parent_dir = str(Path(__file__).parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    from pipeline.verticals.registry import list_verticals
    verticals = list_verticals()

    print(f"\nAvailable verticals ({len(verticals)}):\n")
    for v in verticals:
        print(f"  {v['name']}")
        print(f"    {v['display_name']}: {v['description']}")
        print(f"    Classes: {', '.join(v['classes'])}")
        print(f"    Imagery: {', '.join(v['imagery_sources'])}")
        print()


if __name__ == "__main__":
    main()
