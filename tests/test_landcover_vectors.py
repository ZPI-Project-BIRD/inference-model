"""Forest / water polygons and road centrelines from a synthetic class map."""
import math

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.ops import unary_union

from geo_inference import geometry_landcover as G

RES = 0.5
SIZE = 400                                   # 200 m x 200 m
TRANSFORM = from_origin(500000.0, 5650200.0, RES, RES)


def scene():
    """Forest block on the left, a lake on the right, an 8 px (4 m) road across the middle."""
    classes = np.zeros((SIZE, SIZE), dtype=np.uint8)
    classes[:, 20:200] = G.FOREST
    rr, cc = np.mgrid[:SIZE, :SIZE]
    classes[np.hypot(rr - 100, cc - 300) < 60] = G.WATER     # 30 m radius
    classes[196:204, :] = G.ROAD
    return classes, np.ones_like(classes, dtype=bool)


def vectorize(**options):
    classes, valid = scene()
    return G.vectorize_landcover(classes, valid, TRANSFORM, RES, **options)


def test_layers_and_feature_attributes():
    layers = vectorize()
    assert set(layers) == {"forest", "water", "road"}
    for f in layers["forest"] + layers["water"]:
        assert f["geometry"].geom_type == "Polygon" and f["geometry"].is_valid
        assert f["area_m2"] == pytest.approx(f["geometry"].area)
    for f in layers["road"]:
        assert f["geometry"].geom_type == "LineString"
        assert {"width_m", "length_m", "bridged_gap"} <= set(f)


def test_lake_area_is_preserved():
    (lake,) = vectorize()["water"]
    assert lake["area_m2"] == pytest.approx(math.pi * 30 ** 2, rel=0.05)


def test_road_becomes_one_centreline_with_its_width():
    roads = vectorize()["road"]
    assert len(roads) == 1
    assert roads[0]["length_m"] > 180
    assert roads[0]["width_m"] == pytest.approx(4.0, abs=1.0)
    y = roads[0]["geometry"].centroid.y
    assert y == pytest.approx(5650200.0 - 100.0, abs=1.0)      # middle of the road band


def test_roads_are_absorbed_when_not_cut():
    forests = vectorize(cut_roads_from=())["forest"]
    assert len(forests) == 1                                    # the road no longer splits it
    assert forests[0]["area_m2"] == pytest.approx(90 * 200, rel=0.1)


def test_roads_are_cut_out_of_forest():
    layers = vectorize(cut_roads_from=("forest",))
    forests, roads = layers["forest"], layers["road"]
    assert len(forests) == 2                                    # north and south of the road
    surface = unary_union(G.road_bands(roads))
    assert unary_union([f["geometry"] for f in forests]).intersection(surface).area < 1.0
    assert all(f["roads_cut"] for f in forests)


def test_forest_and_water_do_not_overlap():
    classes, valid = scene()
    classes[80:120, 150:260] = G.FOREST                         # forest touching the lake
    layers = G.vectorize_landcover(classes, valid, TRANSFORM, RES, cut_roads_from=())
    forest = unary_union([f["geometry"] for f in layers["forest"]])
    water = unary_union([f["geometry"] for f in layers["water"]])
    assert forest.intersection(water).area < 1.0


def test_subtract_roads_drops_slivers_and_keeps_untouched_polygons():
    from shapely.geometry import LineString, box

    far = {"geometry": box(0, 0, 50, 50), "class": "forest", "area_m2": 2500.0}
    crossed = {"geometry": box(100, 0, 150, 50), "class": "forest", "area_m2": 2500.0}
    roads = [{"geometry": LineString([(90, 25), (160, 25)]), "width_m": 6.0}]
    out = G.subtract_roads([far, crossed], roads, min_area_m2=200)
    assert len(out) == 3
    assert [f["roads_cut"] for f in out].count(False) == 1
    assert sum(f["area_m2"] for f in out) == pytest.approx(2500 + 2500 - 6 * 50, rel=0.01)
