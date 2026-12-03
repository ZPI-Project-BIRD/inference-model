"""Speed requirement: a project must be processed within a time limit that grows with its size
(small 15 s, medium 30 s, large 45 s).

Times what the worker does once the imagery is on disk: build the atlas, detect buildings,
detect land cover and turn everything into polygons/lines (download and database writes
are not included). Uses the real models from .env and real atlases from earlier runs.

Not part of the normal test run (needs a GPU, the trained models and results/ data):
    .venv/bin/pytest -m speed -s
Settings (environment variables):
    SPEED_LIMIT_SCALE    multiply every limit, e.g. 0.8 for a stricter run (default 1)
    SPEED_ALLOW_CPU=1    also run without CUDA (expect it to fail the limit)
"""
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.speed

ROOT = Path(__file__).resolve().parents[1]
LIMIT_SCALE = float(os.getenv("SPEED_LIMIT_SCALE", "1"))
STORAGE_CRS = "EPSG:2180"      # Geoportal sheets: results are converted back to this, as in the worker

PROJECTS = {   # name -> (project folder under RESULTS_DIR, limit in seconds)
    "typical (0.15 km², 25 cm)": ("project_4cb9c1b6-5e19-4ca9-97d1-9eeca9f19257", 15),
    "high-res (0.34 km², 5 cm)": ("project_e8ca0bca-6e28-48c5-8584-1806ea0608bd", 30),
    "largest (1.5 km², 25 cm)": ("project_60824cd7-c4be-47c7-9a79-d939693e7b18", 45),
}
WARMUP = "project_d4d05d86-984f-45ac-bfd0-469b67394586"   # tiny project, run once untimed


def _settings():
    from dotenv import dotenv_values

    env = {**dotenv_values(ROOT / ".env"), **{k: v for k, v in os.environ.items() if k.startswith("SPEED_")}}

    def path(key, default=None):
        value = env.get(key) or default
        if not value:
            return None
        p = Path(value)
        return p if p.is_absolute() else ROOT / p

    return SimpleNamespace(
        model_dir=path("MODEL_DIR"),
        landcover_dir=path("LANDCOVER_MODEL_DIR"),
        results=path("RESULTS_DIR", "results/database-worker"),
        device=env.get("DEVICE_SETTING") or "auto",
    )


def _project_area(atlas_path):
    """The atlas footprint as a lon/lat polygon, like the project areas the worker receives."""
    import rasterio
    from pyproj import Transformer
    from shapely.geometry import box
    from shapely.ops import transform

    with rasterio.open(atlas_path) as src:
        footprint = box(*src.bounds)
        to_lonlat = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True).transform
    return transform(to_lonlat, footprint)


def _as_sheet(atlas, cache):
    """Saved atlases are float32, but real Geoportal sheets are 8-bit: feed an 8-bit copy (made once,
    untimed) so the atlas step does what it does in production."""
    import numpy as np
    import rasterio

    with rasterio.open(atlas) as src:
        if src.dtypes[0] == "uint8":
            return atlas
        out = cache / f"{atlas.parent.name}.tif"
        if out.exists():
            return out
        profile = src.profile.copy()
        profile.update(dtype="uint8", nodata=0, compress="deflate", zlevel=1, predictor=2, tiled=True,
                       blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        with rasterio.open(out, "w", **profile) as dst:
            for _, window in src.block_windows(1):
                dst.write(np.clip(np.round(src.read(window=window)), 0, 255).astype("uint8"), window=window)
    return out


@pytest.fixture(scope="module")
def pipeline_setup(tmp_path_factory):
    import torch

    s = _settings()
    if s.model_dir is None or not (s.model_dir / "config.json").exists():
        pytest.skip(f"building model not found (MODEL_DIR={s.model_dir})")
    if not torch.cuda.is_available() and os.getenv("SPEED_ALLOW_CPU") != "1":
        pytest.skip("no CUDA GPU; set SPEED_ALLOW_CPU=1 to time on CPU anyway")

    from geo_inference import atlas_database_worker as worker
    from geo_inference.landcover import load_landcover_model
    from geo_inference.model import load_model, resolve_device

    device = resolve_device(s.device)
    model, processor = load_model(s.model_dir, device)      # loaded once, as in the worker
    landcover = None
    if s.landcover_dir is not None and (s.landcover_dir / "config.json").exists():
        landcover = load_landcover_model(s.landcover_dir, device)
    setup = SimpleNamespace(model=model, processor=processor, device=device, landcover=landcover,
                            worker=worker, results=s.results, sheets=tmp_path_factory.mktemp("sheets"))
    yield setup
    del setup.model, setup.landcover
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run(setup, folder, out_dir, stages=None):
    from geo_inference import atlas_pipeline
    from geo_inference import landcover as landcover_module

    atlas = setup.results / folder / "project_atlas.tif"
    if not atlas.exists():
        pytest.skip(f"{atlas} not found")
    sheet = _as_sheet(atlas, setup.sheets)
    out_dir.mkdir(parents=True, exist_ok=True)
    args = setup.worker.make_model_options(out_dir)
    options = setup.worker.make_landcover_options() if setup.landcover else None
    area = _project_area(atlas)

    if stages is not None:   # time each stage by wrapping the functions the pipeline calls
        originals = (atlas_pipeline.build_project_atlas, atlas_pipeline.process_file,
                     landcover_module.detect_landcover)

        def timed(name, fn):
            def wrapper(*a, **k):
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    stages[name] = stages.get(name, 0.0) + time.perf_counter() - t
            return wrapper

        atlas_pipeline.build_project_atlas = timed("atlas", originals[0])
        atlas_pipeline.process_file = timed("buildings", originals[1])
        landcover_module.detect_landcover = timed("land cover", originals[2])
    try:
        start = time.perf_counter()
        features, _, info, layers = atlas_pipeline.process_project_atlas(
            [sheet], area, setup.model, setup.processor, args, setup.device, out_dir / "atlas.tif",
            storage_crs=STORAGE_CRS, landcover=setup.landcover, landcover_options=options,
        )
        if setup.device.type == "cuda":
            import torch
            torch.cuda.synchronize()
        return time.perf_counter() - start, features, layers, info
    finally:
        if stages is not None:
            (atlas_pipeline.build_project_atlas, atlas_pipeline.process_file,
             landcover_module.detect_landcover) = originals


@pytest.fixture(scope="module")
def warmed_up(pipeline_setup, tmp_path_factory):
    """One untimed run on a tiny project, so CUDA start-up isn't billed to the first real project
    (the worker keeps its models loaded, so in production this cost is paid once, not per project)."""
    if (pipeline_setup.results / WARMUP / "project_atlas.tif").exists():
        _run(pipeline_setup, WARMUP, tmp_path_factory.mktemp("warmup"))
    return pipeline_setup


@pytest.mark.parametrize("name", list(PROJECTS))
def test_project_is_processed_in_time(name, warmed_up, tmp_path):
    folder, limit = PROJECTS[name]
    limit *= LIMIT_SCALE
    stages = {}
    elapsed, features, layers, info = _run(warmed_up, folder, tmp_path, stages)
    stages["other"] = max(0.0, elapsed - sum(stages.values()))   # mostly converting results to EPSG:2180
    breakdown = ", ".join(f"{k} {v:.1f}s" for k, v in stages.items())
    counts = f"{len(features)} buildings" + "".join(f", {len(v)} {k}" for k, v in layers.items())
    print(f"\n  {name}: {elapsed:.1f}s of {limit:.0f}s ({breakdown}); {counts}; "
          f"atlas {info['width']}x{info['height']} @ {info['resolution_m']:.2f} m")
    assert elapsed < limit, f"{name} took {elapsed:.1f}s (limit {limit:.0f}s): {breakdown}"
