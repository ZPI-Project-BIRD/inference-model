"""Project atlas: one image stitched from sheets of different resolution, plus the detection wiring."""
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon, box

from conftest import ORIGIN, utm_to_lonlat, write_rgb
from geo_inference import atlas_pipeline
from geo_inference import landcover as landcover_module

X0, Y0 = ORIGIN
PROJECT = utm_to_lonlat(box(X0 + 10, Y0 + 10, X0 + 90, Y0 + 90))


@pytest.fixture
def sheets(tmp_path):
    """A coarse 0.5 m sheet over the whole area (grey 100) and a fine 0.25 m sheet over its west half (200)."""
    coarse = write_rgb(tmp_path / "coarse.tif", np.full((3, 200, 200), 100, np.uint8),
                       from_origin(X0, Y0 + 100, 0.5, 0.5))
    fine = write_rgb(tmp_path / "fine.tif", np.full((3, 400, 200), 200, np.uint8),
                     from_origin(X0, Y0 + 100, 0.25, 0.25))
    return [coarse, fine]


def value_at(path, x, y):
    with rasterio.open(path) as src:
        row, col = src.index(x, y)
        return src.read(1)[row, col]


def test_atlas_uses_project_utm_zone_and_finest_resolution(tmp_path, sheets):
    info = atlas_pipeline.build_project_atlas(sheets, PROJECT, tmp_path / "atlas.tif")
    assert info["crs"].to_epsg() == 32633
    assert info["resolution_m"] == pytest.approx(0.25, rel=1e-3)
    assert info["tile_count"] == 2
    with rasterio.open(info["path"]) as src:
        assert src.count == 3 and src.nodata == 0


def test_finer_sheet_wins_where_sheets_overlap(tmp_path, sheets):
    atlas = atlas_pipeline.build_project_atlas(sheets, PROJECT, tmp_path / "atlas.tif")["path"]
    assert value_at(atlas, X0 + 20, Y0 + 50) == pytest.approx(200)    # fine sheet
    assert value_at(atlas, X0 + 80, Y0 + 50) == pytest.approx(100)    # coarse only


def test_margin_widens_the_atlas_on_every_side(tmp_path, sheets):
    plain = atlas_pipeline.build_project_atlas(sheets, PROJECT, tmp_path / "plain.tif")
    wide = atlas_pipeline.build_project_atlas(sheets, PROJECT, tmp_path / "wide.tif", margin_m=5)
    assert wide["width"] - plain["width"] == pytest.approx(2 * 5 / 0.25, abs=2)
    assert wide["height"] - plain["height"] == pytest.approx(2 * 5 / 0.25, abs=2)


def test_atlas_is_never_finer_than_the_model_needs(tmp_path, sheets):
    info = atlas_pipeline.build_project_atlas(sheets, PROJECT, tmp_path / "atlas.tif", min_resolution_m=0.5)
    assert info["resolution_m"] == pytest.approx(0.5, rel=1e-3)
    assert value_at(info["path"], X0 + 20, Y0 + 50) == pytest.approx(200)   # fine sheet, averaged down
    assert value_at(info["path"], X0 + 80, Y0 + 50) == pytest.approx(100)


def test_eight_bit_sheets_give_an_eight_bit_atlas(tmp_path, sheets):
    info = atlas_pipeline.build_project_atlas(sheets, PROJECT, tmp_path / "atlas.tif")
    with rasterio.open(info["path"]) as src:
        assert src.dtypes[0] == "uint8"


def test_atlas_refuses_tiles_without_rgb(tmp_path):
    single = tmp_path / "grey.tif"
    with rasterio.open(single, "w", driver="GTiff", width=10, height=10, count=1, dtype="uint8",
                       crs="EPSG:32633", transform=from_origin(X0, Y0 + 100, 1, 1)) as dst:
        dst.write(np.ones((1, 10, 10), np.uint8))
    with pytest.raises(ValueError, match="band"):
        atlas_pipeline.build_project_atlas([single], PROJECT, tmp_path / "atlas.tif")


# --------------------------------------------------------------------------- detection wiring

def _road(gap):
    return {"geometry": LineString([(X0 + 20, Y0 + 50), (X0 + 80, Y0 + 50)]), "class": "road",
            "width_m": 6.0, "length_m": 60.0, "bridged_gap": gap}


@pytest.fixture
def fakes(monkeypatch):
    calls = {}
    forest = {"geometry": Polygon([(X0 + 10, Y0 + 10), (X0 + 40, Y0 + 10), (X0 + 40, Y0 + 40)]),
              "class": "forest", "area_m2": 450.0}

    def fake_detect_landcover(path, lc, options, clip_area=None, output_dir=None, log=print):
        calls["landcover"] = len(calls)
        return {"forest": [forest], "water": [], "road": [_road(False), _road(True)]}, None

    def fake_process_file(path, model, processor, args, device, on_detections=None, clip_area=None,
                          exclude_geoms=None):
        calls["buildings"] = len(calls)
        calls["exclude"] = exclude_geoms
        return [], rasterio.crs.CRS.from_epsg(32633)

    monkeypatch.setattr(landcover_module, "detect_landcover", fake_detect_landcover)
    monkeypatch.setattr(atlas_pipeline, "process_file", fake_process_file)
    return calls


def _args(tmp_path, **overrides):
    values = dict(output=tmp_path, edge_margin_m=0.0, road_cut_buildings=True, building_road_cut_margin_m=0.0)
    values.update(overrides)
    return SimpleNamespace(**values)


def test_landcover_runs_first_and_cuts_detected_roads_from_buildings(tmp_path, sheets, fakes):
    received = []
    _, _, _, layers = atlas_pipeline.process_project_atlas(
        sheets, PROJECT, None, None, _args(tmp_path), None, tmp_path / "atlas.tif",
        landcover=object(), on_landcover=lambda kind, feats: received.append(kind),
    )
    assert fakes["landcover"] < fakes["buildings"]
    assert len(fakes["exclude"]) == 1                     # the bridged-gap guess is not used to cut
    assert fakes["exclude"][0].area == pytest.approx(60 * 6, rel=0.15)
    assert sorted(received) == ["forest", "road", "water"]
    assert len(layers["road"]) == 2


def test_road_cut_can_be_switched_off(tmp_path, sheets, fakes):
    atlas_pipeline.process_project_atlas(
        sheets, PROJECT, None, None, _args(tmp_path, road_cut_buildings=False), None,
        tmp_path / "atlas.tif", landcover=object(),
    )
    assert fakes["exclude"] is None


def test_buildings_only_without_a_landcover_model(tmp_path, sheets, fakes):
    _, _, _, layers = atlas_pipeline.process_project_atlas(
        sheets, PROJECT, None, None, _args(tmp_path), None, tmp_path / "atlas.tif",
    )
    assert "landcover" not in fakes
    assert fakes["exclude"] is None and layers == {}
