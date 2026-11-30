"""The JSON written to geoportal.detections.bounds, and the worker's land-cover settings."""
import json
import math

import pytest
from shapely.geometry import LineString, Polygon

from geo_inference import atlas_database_worker as worker

SQUARE = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]])


def test_building_rows_are_typed_polygons():
    bounds = worker.typed_bounds("building", [{"geometry": SQUARE}])
    assert bounds["type"] == "building"
    (rings,) = bounds["coordinates"]
    assert len(rings) == 2                                   # exterior + hole
    assert [list(p) for p in rings[0]][0] == [0.0, 0.0]
    assert "width_m" not in bounds
    json.dumps(bounds)                                       # must be valid JSON


def test_road_rows_are_point_lists_with_widths():
    roads = [{"geometry": LineString([(0, 0), (10, 5)]), "width_m": 6.4321},
             {"geometry": LineString([(0, 0), (3, 3)]), "width_m": float("nan")}]
    bounds = worker.typed_bounds("road", roads)
    assert [[list(p) for p in line] for line in bounds["coordinates"]][0] == [[0.0, 0.0], [10.0, 5.0]]
    assert bounds["width_m"] == [6.43, None]
    assert "NaN" not in json.dumps(bounds)


def test_empty_geometries_are_skipped():
    bounds = worker.typed_bounds("forest", [{"geometry": Polygon()}, {"geometry": None}, {"geometry": SQUARE}])
    assert len(bounds["coordinates"]) == 1


def test_geometry_coordinates_keeps_the_old_plain_format():
    assert worker.geometry_coordinates([{"geometry": SQUARE}]) == worker.typed_bounds(
        "building", [{"geometry": SQUARE}])["coordinates"]


@pytest.mark.parametrize("setting,expected", [
    ("forest", ("forest",)), ("forest+water", ("forest", "water")), ("none", ()), ("", ()),
])
def test_landcover_road_cut_setting(monkeypatch, setting, expected):
    monkeypatch.setenv("LANDCOVER_ROAD_CUT", setting)
    assert worker.make_landcover_options()["cut_roads_from"] == expected


def test_landcover_defaults(monkeypatch):
    for name in ("LANDCOVER_OVERLAP", "LANDCOVER_MIN_AREA_M2", "LANDCOVER_KEEP_ROAD_GAPS"):
        monkeypatch.delenv(name, raising=False)
    options = worker.make_landcover_options()
    assert options["overlap"] < options["tile_size"]
    assert options["absorb_roads"] is True
    assert math.isclose(options["min_area_m2"], 200)


def test_building_options_include_road_cut_and_edge_margin(monkeypatch, tmp_path):
    monkeypatch.delenv("BUILDING_ROAD_CUT", raising=False)
    monkeypatch.delenv("MODEL_EDGE_MARGIN_M", raising=False)
    args = worker.make_model_options(tmp_path)
    assert args.road_cut_buildings is True
    assert args.edge_margin_m == 30
    assert args.max_rectangle_parts_limit >= args.max_rectangle_parts
