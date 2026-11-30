"""Tiled land-cover inference with a fake model (no torch model or GPU needed)."""
import numpy as np
import pytest
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from shapely.geometry import box

from conftest import ORIGIN, utm_to_lonlat, write_rgb
from geo_inference import landcover as L
from geo_inference.geometry_landcover import NODATA


def stripes(height, width):
    yy, xx = np.mgrid[:height, :width]
    return ((xx // 37 + yy // 53) % 4).astype(np.uint8)


@pytest.mark.parametrize("height,width,tile,overlap,batch", [
    (1000, 1300, 512, 128, 8),
    (300, 200, 512, 128, 3),        # smaller than one tile
    (2049, 777, 256, 64, 5),        # uneven edges
])
def test_stream_predict_reassembles_exactly(height, width, tile, overlap, batch):
    truth = stripes(height, width)

    def read_tile(x, y, w, h):
        out = np.zeros((tile, tile, 3), dtype=np.uint8)
        out[:h, :w, 0] = truth[y:y + h, x:x + w]
        return out

    def predict(batch_):
        probs = np.zeros((len(batch_), 4, tile, tile), dtype=np.float32)
        for i, t in enumerate(batch_):
            for c in range(4):
                probs[i, c] = t[..., 0] == c
        return probs

    classes, confidence = L.stream_predict(height, width, tile, overlap, batch, read_tile, predict,
                                           log=lambda *a, **k: None)
    assert (classes == truth).all()
    assert (confidence == 100).all()


def test_starts_cover_the_whole_length():
    for length, tile, stride in [(1000, 512, 384), (512, 512, 384), (100, 512, 384), (1537, 256, 192)]:
        s = L.starts(length, tile, stride)
        assert s[0] == 0 and s[-1] + min(tile, length) == length
        assert all(b - a <= stride for a, b in zip(s, s[1:]))


def _memory_file(data):
    profile = {"driver": "GTiff", "width": data.shape[2], "height": data.shape[1], "count": 3,
               "dtype": str(data.dtype), "crs": "EPSG:32633",
               "transform": from_origin(*ORIGIN, 0.25, 0.25)}
    memfile = MemoryFile()
    with memfile.open(**profile) as dst:
        dst.write(data)
    return memfile


def test_intensity_mapper_passes_8bit_and_float_0_255_through():
    for dtype in (np.uint8, np.float32):
        data = np.full((3, 64, 64), 77, dtype=dtype)
        with _memory_file(data) as memfile, memfile.open() as ds:
            mapper, _ = L.intensity_mapper(ds)
            out = mapper(ds.read([1, 2, 3]))
        assert out.dtype == np.uint8 and (out == 77).all()


def test_intensity_mapper_stretches_16bit():
    data = np.linspace(1000, 4000, 3 * 64 * 64).reshape(3, 64, 64).astype(np.uint16)
    with _memory_file(data) as memfile, memfile.open() as ds:
        mapper, how = L.intensity_mapper(ds)
        out = mapper(ds.read([1, 2, 3]))
    assert "stretched" in how
    assert out.min() == 0 and out.max() == 255


def test_predict_landcover_resamples_and_clips_to_project_area(tmp_path, monkeypatch):
    # 50 m x 50 m at 0.25 m: dark left half (-> class 1), bright right half (-> class 0)
    data = np.full((3, 200, 200), 200, dtype=np.uint8)
    data[:, :, :100] = 40
    path = write_rgb(tmp_path / "atlas.tif", data, from_origin(ORIGIN[0], ORIGIN[1] + 50, 0.25, 0.25))

    def fake_predictor(lc, tile):
        def predict(batch):
            probs = np.zeros((len(batch), 4, tile, tile), dtype=np.float32)
            dark = batch[..., 0] < 128
            probs[:, 1] = dark
            probs[:, 0] = ~dark
            return probs
        return predict

    monkeypatch.setattr(L, "_predictor", fake_predictor)
    lc = L.LandcoverModel(model=None, device=None, mean=None, std=None, bf16=False, resolution_m=0.5, meta={})
    area = utm_to_lonlat(box(ORIGIN[0], ORIGIN[1], ORIGIN[0] + 37.5, ORIGIN[1] + 50))   # left 3/4

    pred = L.predict_landcover(path, lc, tile_size=64, overlap=16, batch_size=4, clip_area=area,
                               log=lambda *a, **k: None)
    classes = pred["classes"]
    assert classes.shape == (100, 100)                          # resampled to 0.5 m
    assert pred["resolution_m"] == 0.5
    assert (classes[5:95, 2:48] == 1).all()
    assert (classes[5:95, 52:73] == 0).all()
    assert (classes[:, 77:] == NODATA).all()                    # outside the project area
    assert not pred["valid"][:, 77:].any()


def test_vectorize_prediction_without_valid_pixels_returns_empty_layers():
    prediction = {"classes": np.full((50, 50), NODATA, dtype=np.uint8),
                  "valid": np.zeros((50, 50), dtype=bool),
                  "transform": from_origin(*ORIGIN, 0.5, 0.5), "resolution_m": 0.5}
    assert L.vectorize_prediction(prediction) == {"forest": [], "water": [], "road": []}
