"""Rectangle decomposition of building outlines."""
import pytest
from shapely.affinity import rotate
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from conftest import iou
from geo_inference.geometry_rectangle import decompose_building, parts_for_area


@pytest.mark.parametrize("area,expected", [
    (80, 8), (1_000, 8), (4_999, 8),          # ordinary buildings keep the base limit
    (5_000, 10), (9_999, 10),
    (10_000, 12), (20_000, 14), (40_000, 16),
    (1_000_000, 16),                           # capped
])
def test_rectangle_limit_grows_only_for_big_buildings(area, expected):
    assert parts_for_area(area, 8) == expected


def test_rectangle_limit_never_drops_below_the_base():
    assert parts_for_area(50_000, 20) == 20
    assert parts_for_area(50_000, 8, large_area_m2=0) == 8


def test_a_rectangle_stays_one_rectangle():
    building = rotate(box(0, 0, 20, 10), 25)
    parts = decompose_building(building, waste_limit=0.15, max_parts=8, min_part_area=10)
    assert len(parts) == 1
    geom, waste = parts[0]
    assert waste == pytest.approx(0, abs=0.01)
    assert iou(geom, building) > 0.99


def test_an_l_shape_is_followed_instead_of_boxed():
    building = Polygon([(0, 0), (30, 0), (30, 10), (10, 10), (10, 30), (0, 30)])
    parts = decompose_building(building, waste_limit=0.15, max_parts=8, min_part_area=10)
    outline = unary_union([g for g, _ in parts])
    assert iou(outline, building) > 0.9
    assert iou(building.minimum_rotated_rectangle, building) < 0.6   # one box would be a poor fit


def test_more_rectangles_follow_a_complex_building_more_closely():
    # a U-shaped building: one rectangle can only box it, three follow it exactly
    u_shape = unary_union([box(0, 0, 30, 10), box(0, 10, 8, 30), box(22, 10, 30, 30)])
    fits = []
    for limit in (1, 4, 16):
        parts = decompose_building(u_shape, waste_limit=0.05, max_parts=limit, min_part_area=5)
        fits.append(iou(unary_union([g for g, _ in parts]), u_shape))
    assert fits[0] == pytest.approx(iou(u_shape.minimum_rotated_rectangle, u_shape), abs=0.02)
    assert fits[1] > 0.95
    assert fits[2] >= fits[1] - 0.02
