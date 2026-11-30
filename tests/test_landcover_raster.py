"""Raster and road-graph steps of geometry_landcover (numpy only, no GIS libraries needed)."""
import math

import numpy as np
import pytest

from geo_inference import geometry_landcover as G

RES = 0.5


def road(shape=(600, 600)):
    return np.zeros(shape, dtype=bool)


def graph_summary(mask, **options):
    g, dist = G.road_graph(mask, RES, **options)
    degrees = sorted(g.degree(n) for n in g.pos)
    lengths = sorted(G._path_length(e["path"]) for e in g.edges.values())
    return g, degrees, lengths, dist


def brute_force_cityblock(mask):
    """Reference: distance (in 4-steps) to the nearest non-mask pixel, counting the border as outside."""
    padded = np.pad(mask, 1)
    outside = np.argwhere(~padded)
    out = np.zeros(mask.shape, dtype=np.int32)
    for r, c in np.argwhere(mask):
        out[r, c] = np.abs(outside - (r + 1, c + 1)).sum(axis=1).min()
    return out


# --------------------------------------------------------------------------- raster helpers

def test_edge_distance_matches_brute_force():
    rng = np.random.default_rng(0)
    mask = rng.random((40, 50)) > 0.35
    mask[10:30, 5:45] = True
    assert (G.edge_distance(mask) == brute_force_cityblock(mask)).all()


def test_edge_distance_of_a_road_gives_its_half_width():
    mask = road((50, 200))
    mask[20:30, :] = True                     # 10 px wide
    assert G.edge_distance(mask)[:, 100].max() == 5


def test_fill_class_hands_road_pixels_to_their_surroundings():
    classes = np.zeros((200, 200), dtype=np.uint8)
    classes[:, :100] = G.FOREST
    classes[50:150, 20:80] = G.WATER
    classes[:, 95:105] = G.ROAD
    classes[95:105, :] = G.ROAD
    filled = G.fill_class(classes)
    assert not (filled == G.ROAD).any()
    assert (filled[:, 95:100] == G.FOREST).all()            # forest side of the vertical road
    assert (filled[:30, 100:105] == G.BACKGROUND).all()      # background side
    assert (filled[60:90, 20:80] == G.WATER).all()           # untouched


def test_fill_class_road_enclosed_by_nodata_becomes_background():
    classes = np.full((20, 20), G.NODATA, dtype=np.uint8)
    classes[8:12, 8:12] = G.ROAD
    assert (G.fill_class(classes)[8:12, 8:12] == G.BACKGROUND).all()


def test_thin_produces_one_pixel_wide_skeleton():
    mask = road((100, 300))
    mask[40:52, 20:280] = True
    skeleton = G.thin(mask)
    column = skeleton[:, 150]
    assert column.sum() == 1 and 40 <= np.argmax(column) < 52
    assert skeleton[mask].sum() == skeleton.sum()             # stays inside the road


# --------------------------------------------------------------------------- road graph

def test_straight_road_is_one_edge_with_its_width():
    mask = road()
    mask[295:305, 50:550] = True
    g, degrees, lengths, dist = graph_summary(mask)
    assert degrees == [1, 1] and len(lengths) == 1 and lengths[0] > 470
    (edge,) = g.edges.values()
    samples = [dist[int(round(r)), int(round(c))] for r, c in edge["path"]]
    assert 2 * np.median(samples) - 0.5 == pytest.approx(10, abs=1)


def test_crossroads_has_one_four_way_junction():
    mask = road()
    mask[295:305, 50:550] = True
    mask[50:550, 295:305] = True
    _, degrees, _, _ = graph_summary(mask)
    assert degrees == [1, 1, 1, 1, 4]


@pytest.mark.parametrize("shape,expected_px", [
    ("diagonal", None),
    ("arc", math.pi * 200),
])
def test_diagonal_and_curved_roads_are_single_edges(shape, expected_px):
    rr, cc = np.mgrid[:600, :600]
    if shape == "diagonal":
        mask = np.abs(rr - cc) < 6
    else:
        mask = (np.abs(np.hypot(rr - 300, cc - 300) - 200) < 5) & (cc < 300)
    _, _, lengths, _ = graph_summary(mask)
    assert len(lengths) == 1
    if expected_px:
        assert lengths[0] == pytest.approx(expected_px, rel=0.05)


def test_roundabout_is_one_closed_loop():
    rr, cc = np.mgrid[:600, :600]
    mask = np.abs(np.hypot(rr - 300, cc - 300) - 150) < 5
    g, _, lengths, _ = graph_summary(mask)
    assert len(lengths) == 1
    (edge,) = g.edges.values()
    assert edge["a"] == edge["b"]


def test_aligned_gap_is_bridged_and_flagged():
    mask = road()
    mask[295:305, 50:290] = True
    mask[295:305, 302:550] = True            # 6 m gap at 0.5 m/px
    g, degrees, _, _ = graph_summary(mask, gap_m=15)
    assert degrees == [1, 1]
    (edge,) = g.edges.values()
    assert edge["gap"] is True


def test_offset_roads_are_not_bridged():
    mask = road()
    mask[200:210, 50:290] = True
    mask[380:390, 302:550] = True
    _, _, lengths, _ = graph_summary(mask, gap_m=15)
    assert len(lengths) == 2


def test_short_spur_is_pruned_but_side_road_is_kept():
    mask = road()
    mask[295:305, 50:550] = True
    mask[287:295, 300:305] = True            # 4 m bump
    _, degrees, _, _ = graph_summary(mask, spur_m=10)
    assert degrees == [1, 1]

    mask[235:295, 150:158] = True            # 30 m side road
    _, degrees, _, _ = graph_summary(mask, spur_m=10)
    assert degrees == [1, 1, 1, 3]


def test_tiny_road_fragment_is_dropped():
    mask = road()
    mask[100:105, 100:120] = True            # 10 m long
    g, _, _, _ = graph_summary(mask, min_length_m=20)
    assert not g.edges


# --------------------------------------------------------------------------- smoothing

def test_smooth_path_pins_endpoints_and_removes_wobble():
    rng = np.random.default_rng(1)
    xs = np.arange(200, dtype=float)
    path = [(100 + rng.integers(-2, 3), x) for x in xs]
    smoothed = np.array(G.smooth_path(path, 7))
    assert tuple(smoothed[0]) == path[0] and tuple(smoothed[-1]) == path[-1]
    assert np.std(smoothed[5:-5, 0]) < 0.5 * np.std(np.array(path)[:, 0])


def test_smooth_path_keeps_closed_loops_closed():
    t = np.linspace(0, 2 * np.pi, 100)
    loop = [(50 + 30 * np.sin(a), 50 + 30 * np.cos(a)) for a in t]
    loop[-1] = loop[0]
    smoothed = G.smooth_path(loop, 5)
    assert smoothed[0] == pytest.approx(smoothed[-1])


def test_gaussian_like_matches_requested_sigma():
    impulse = np.zeros((201, 201), dtype=np.float32)
    impulse[100, 100] = 1
    for sigma in (2, 4, 6):
        blurred = G.gaussian_like(impulse, sigma)
        assert blurred.sum() == pytest.approx(1, rel=1e-3)
        variance = (blurred * (np.arange(201) - 100) ** 2).sum() / blurred.sum()
        assert math.sqrt(variance) == pytest.approx(sigma, abs=0.75)


def test_smooth_classes_partitions_valid_pixels_and_keeps_nodata():
    rng = np.random.default_rng(0)
    rr, cc = np.mgrid[:300, :300]
    classes = np.where(np.hypot(rr - 150, cc - 150) + rng.normal(0, 3, (300, 300)) < 90,
                       G.WATER, G.FOREST).astype(np.uint8)
    valid = np.ones_like(classes, dtype=bool)
    valid[:10] = False
    classes[~valid] = G.NODATA
    for upsample in (1, 2):
        out, valid_up = G.smooth_classes(classes, valid, 6, upsample)
        assert out.shape == (300 * upsample, 300 * upsample)
        assert (out[valid_up] != G.NODATA).all() and (out[~valid_up] == G.NODATA).all()
        water = out == G.WATER
        assert water.sum() / upsample ** 2 == pytest.approx(math.pi * 90 ** 2, rel=0.05)
