"""Building detection pipeline end to end, with a fake model that 'sees' given building shapes."""
from types import SimpleNamespace

import numpy as np
import pytest
from rasterio.features import rasterize
from shapely.affinity import rotate
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from conftest import ORIGIN, iou, utm_to_lonlat
from geo_inference import pipeline

X0, Y0 = ORIGIN


def world_box(x0, y0, x1, y1):
    """Box in metres relative to the test raster's lower-left corner."""
    return box(X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def options(tmp_path, **overrides):
    values = dict(
        output=tmp_path / "out", threshold=0.5, tile_size=512, overlap=64, batch_size=4,
        min_area_m2=4.0, hole_area_m2=1.0, simplify_m=0.05, geometry_mode="rectangles",
        max_rectangle_waste=0.18, max_rectangle_parts=8, min_rectangle_area_m2=2.0,
        rectangle_snap_distance=0.5, rectangle_snap_angle_deg=8.0, rectangle_gap_close_distance=0.5,
        orthogonalize=False, orthogonal_angle_deg=10.0, save_probability=False, save_mask=False,
        training_resolution_m=0.10, edge_margin_m=0.0,
    )
    values.update(overrides)
    values["output"].mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(**values)


@pytest.fixture
def fake_model(monkeypatch):
    """Replace the network: probability 1 inside the given building shapes, streamed in row bands."""
    def install(buildings):
        def fake_iter_predict_raster(src, model, processor, args, device):
            prob = rasterize([(b, 1) for b in buildings], out_shape=(src.height, src.width),
                             transform=src.transform, fill=0, dtype="float32")
            for y0 in range(0, src.height, 64):
                y1 = min(src.height, y0 + 64)
                yield y0, y1, prob[y0:y1].copy()
        monkeypatch.setattr(pipeline, "iter_predict_raster", fake_iter_predict_raster)
    return install


def run(path, args, **kwargs):
    features, crs = pipeline.process_file(path, None, None, args, None, **kwargs)
    return features, crs


def buildings_of(features):
    by_id = {}
    for f in features:
        by_id.setdefault(f["building_id"], []).append(f["geometry"])
    return [unary_union(parts) for parts in by_id.values()]


def test_detects_each_building_with_the_right_size(tmp_path, grey_raster, fake_model):
    path, _ = grey_raster()
    truth = [world_box(20, 20, 30, 28), world_box(60, 50, 72, 62)]
    fake_model(truth)
    features, crs = run(path, options(tmp_path))
    found = sorted(buildings_of(features), key=lambda g: g.area)
    assert crs.to_epsg() == 32633
    assert len(found) == 2
    for geom, expected in zip(found, sorted(truth, key=lambda g: g.area)):
        assert iou(geom, expected) > 0.9
    assert (tmp_path / "out" / "image_buildings.gpkg").exists()


def test_streams_the_same_buildings_it_returns(tmp_path, grey_raster, fake_model):
    path, _ = grey_raster()
    fake_model([world_box(10, 10, 20, 20), world_box(10, 70, 20, 80), world_box(70, 40, 85, 55)])
    streamed = []
    features, _ = run(path, options(tmp_path), on_detections=streamed.extend)
    assert len(streamed) == len(features) == 3


def test_nothing_detected_returns_empty(tmp_path, grey_raster, fake_model):
    path, _ = grey_raster()
    fake_model([])
    features, _ = run(path, options(tmp_path))
    assert features == []


def test_road_cuts_a_building_in_two(tmp_path, grey_raster, fake_model):
    path, _ = grey_raster()
    building = world_box(30, 45, 70, 55)
    road_surface = LineString([(X0 + 50, Y0), (X0 + 50, Y0 + 100)]).buffer(3, cap_style="flat")
    fake_model([building])

    whole, _ = run(path, options(tmp_path))
    assert len(buildings_of(whole)) == 1

    cut, _ = run(path, options(tmp_path), exclude_geoms=[road_surface])
    pieces = buildings_of(cut)
    assert len(pieces) == 2
    assert all(p.intersection(road_surface).area < 1.0 for p in pieces)


def test_building_on_project_edge_is_clipped_straight(tmp_path, grey_raster, fake_model):
    """A slanted building crossing the project boundary: decomposed whole, then cut exactly."""
    path, _ = grey_raster()
    building = rotate(world_box(68, 45, 92, 55), 30, origin=(X0 + 80, Y0 + 50))
    project = world_box(0, 0, 80, 100)
    fake_model([building])

    features, _ = run(path, options(tmp_path, edge_margin_m=15.0), clip_area=utm_to_lonlat(project))
    (found,) = buildings_of(features)
    assert project.buffer(0.05).contains(found)
    assert iou(found, building.intersection(project)) > 0.95


def test_buildings_outside_the_project_are_dropped(tmp_path, grey_raster, fake_model):
    path, _ = grey_raster()
    fake_model([world_box(10, 10, 20, 20), world_box(85, 10, 95, 20)])
    features, _ = run(path, options(tmp_path, edge_margin_m=15.0),
                      clip_area=utm_to_lonlat(world_box(0, 0, 60, 100)))
    assert len(buildings_of(features)) == 1


def test_clip_to_area_returns_window_mask_and_clip_polygon(grey_raster):
    import rasterio

    path, _ = grey_raster()
    area = utm_to_lonlat(rotate(world_box(20, 20, 80, 80), 10))
    with rasterio.open(path) as src:
        view, inside, clip = pipeline._clip_to_area(src, area)
        assert view.width < src.width and view.height < src.height
        assert inside is not None and 0 < inside.mean() < 1
        assert clip is not None

        wider, inside_wide, _ = pipeline._clip_to_area(src, area, margin_m=10)
        assert wider.width > view.width
        assert inside_wide.sum() > inside.sum()

        outside = utm_to_lonlat(world_box(500, 500, 600, 600))
        assert pipeline._clip_to_area(src, outside) == (None, None, None)


def test_exclusion_rows_rasterize_each_band(grey_raster):
    import rasterio

    path, transform = grey_raster()
    surface = world_box(40, 0, 60, 100)        # vertical strip, 20 m wide
    with rasterio.open(path) as src:
        rows_mask = pipeline._exclusion_rows([surface], src.transform, src.width)
        band = rows_mask(100, 164)
        assert band.shape == (64, src.width)
        assert band[:, 160:240].all() and not band[:, :150].any()
    assert pipeline._exclusion_rows([], transform, 10) is None
