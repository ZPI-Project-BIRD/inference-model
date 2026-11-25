from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from rasterio.windows import Window
from shapely.geometry import mapping

from .geometry_landcover import NODATA, vectorize_landcover

CLASSES = ["background", "forest", "water", "road"]
LAYERS = ("forest", "water", "road")
CLIP_AREA_CRS = "EPSG:4326"
PALETTE = {0: (0, 0, 0), 1: (34, 139, 34), 2: (30, 110, 230), 3: (230, 200, 40)}

DEFAULT_OPTIONS = {
    "tile_size": 512,
    "overlap": 128,
    "batch_size": 8,
    "min_area_m2": 200.0,
    "simplify_m": 1.0,
    "absorb_roads": True,
    "area_smooth_m": 3.0,
    "area_upsample": 2,
    "smooth_m": 3.0,
    "spur_m": 10.0,
    "gap_m": 15.0,
    "min_length_m": 20.0,
    "cut_roads_from": ("forest",),
    "road_cut_margin_m": 0.0,
}
_VECTOR_KEYS = ("min_area_m2", "simplify_m", "absorb_roads", "area_smooth_m", "area_upsample", "smooth_m",
                "spur_m", "gap_m", "min_length_m", "cut_roads_from", "road_cut_margin_m")


@dataclass
class LandcoverModel:
    model: Any
    device: Any
    mean: Any
    std: Any
    bf16: bool
    resolution_m: float
    meta: dict


def load_landcover_model(model_dir: Path, device) -> LandcoverModel:
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    model_dir = Path(model_dir)
    meta_path = model_dir / "landcover_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    device = torch.device(device) if not isinstance(device, torch.device) else device
    model = SegformerForSemanticSegmentation.from_pretrained(model_dir).to(device).eval()
    if model.config.num_labels != len(CLASSES):
        raise ValueError(f"{model_dir} has {model.config.num_labels} labels; expected the 4-class land-cover model")
    processor = SegformerImageProcessor.from_pretrained(model_dir)
    mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    return LandcoverModel(model, device, mean, std, bf16, float(meta.get("training_resolution_m", 0.5)), meta)


def _predictor(lc: LandcoverModel, tile: int):
    import torch
    import torch.nn.functional as F

    @torch.no_grad()
    def predict(batch_uint8: np.ndarray) -> np.ndarray:
        """(B, tile, tile, 3) uint8 -> (B, C, tile, tile) float32 softmax."""
        x = torch.from_numpy(batch_uint8).to(lc.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - lc.mean) / lc.std
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=lc.bf16):
            logits = lc.model(pixel_values=x).logits
        logits = F.interpolate(logits.float(), size=(tile, tile), mode="bilinear", align_corners=False)
        return logits.softmax(dim=1).cpu().numpy()

    return predict


def starts(length, tile, stride):
    if length <= tile:
        return [0]
    vals = list(range(0, length - tile + 1, stride))
    if vals[-1] != length - tile:
        vals.append(length - tile)
    return vals


def hann_weights(tile):
    one = np.maximum(np.hanning(tile + 2)[1:-1].astype(np.float32), 0.05)
    return np.outer(one, one)


def stream_predict(height, width, tile, overlap, batch_size, read_tile, predict, n_classes=len(CLASSES),
                   log: Callable = print):
    """Blend overlapping tile predictions row-band by row-band.

    read_tile(x, y, w, h) -> (tile, tile, 3) uint8 (zero padded); predict(batch) -> (B, C, tile, tile).
    Returns argmax classes (uint8) and confidence (uint8, 0-100). Only one tile-high band of
    probabilities is kept in memory, so large atlases are fine.
    """
    stride = tile - overlap
    xs, ys = starts(width, tile, stride), starts(height, tile, stride)
    weights = hann_weights(tile)
    band = np.zeros((n_classes, tile, width), dtype=np.float32)
    wsum = np.zeros((tile, width), dtype=np.float32)
    classes = np.zeros((height, width), dtype=np.uint8)
    confidence = np.zeros((height, width), dtype=np.uint8)
    total, done = len(xs) * len(ys), 0

    for ri, y in enumerate(ys):
        h = min(tile, height - y)
        coords = [(x, min(tile, width - x)) for x in xs]
        for off in range(0, len(coords), batch_size):
            chunk = coords[off:off + batch_size]
            probs = predict(np.stack([read_tile(x, y, w, h) for x, w in chunk]))
            for p, (x, w) in zip(probs, chunk):
                wt = weights[:h, :w]
                band[:, :h, x:x + w] += p[:, :h, :w] * wt
                wsum[:h, x:x + w] += wt
            done += len(chunk)
            log(f"\r  land-cover inference {done}/{total} tiles", end="", flush=True)
        y_next = ys[ri + 1] if ri + 1 < len(ys) else height
        rows = y_next - y  # rows [y, y_next) receive no more tiles
        blended = band[:, :rows] / np.maximum(wsum[:rows], 1e-8)
        classes[y:y_next] = blended.argmax(axis=0)
        confidence[y:y_next] = np.round(blended.max(axis=0) * 100).astype(np.uint8)
        band = np.roll(band, -rows, axis=1)
        wsum = np.roll(wsum, -rows, axis=0)
        band[:, tile - rows:] = 0
        wsum[tile - rows:] = 0
    log()
    return classes, confidence

def target_grid(src, res):
    if src.crs is None or not src.crs.is_projected:
        raise ValueError(f"{src.name}: needs a projected (metric) CRS, got {src.crs}")
    left, bottom, right, top = src.bounds
    width, height = max(1, int(round((right - left) / res))), max(1, int(round((top - bottom) / res)))
    return from_origin(left, top, res, res), width, height


def intensity_mapper(dataset):
    """Training imagery was raw 8-bit. Pass 0-255 data through; stretch anything else (e.g. 16-bit)."""
    if dataset.dtypes[0] == "uint8":
        return lambda a: a.astype(np.uint8), "uint8 passthrough"
    scale = max(1, max(dataset.width, dataset.height) // 1024)
    sample = dataset.read([1, 2, 3], out_shape=(3, max(1, dataset.height // scale), max(1, dataset.width // scale)),
                          resampling=Resampling.average).astype(np.float32)
    valid = np.all(sample > 0, axis=0)
    values = sample[:, valid] if valid.any() else sample.reshape(3, -1)
    if np.nanmax(values) <= 255.5:
        return lambda a: np.clip(np.round(a), 0, 255).astype(np.uint8), f"{dataset.dtypes[0]} 0-255 passthrough"
    lo, hi = np.percentile(values, [1, 99])
    hi = hi if hi > lo else lo + 1
    return (lambda a: np.clip((a.astype(np.float32) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8),
            f"{dataset.dtypes[0]} stretched {lo:.0f}-{hi:.0f} -> 0-255")


def write_class_raster(path, data, transform, crs, colormap=None, nodata=None):
    profile = dict(driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype="uint8",
                   crs=crs, transform=transform, compress="deflate", tiled=True, blockxsize=512, blockysize=512,
                   BIGTIFF="IF_SAFER")
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        if colormap:
            dst.write_colormap(1, {k: v + (255,) for k, v in colormap.items()})

def predict_landcover(path: Path, lc: LandcoverModel, *, tile_size=512, overlap=128, batch_size=8,
                      resolution_m=None, clip_area=None, log: Callable = print) -> dict:
    """Class map for a raster. clip_area: optional lon/lat (EPSG:4326) polygon; pixels outside are nodata."""
    if overlap >= tile_size:
        raise ValueError("overlap must be smaller than tile_size")
    res = resolution_m or lc.resolution_m
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"{path} has {src.count} band(s); need RGB")
        transform, width, height = target_grid(src, res)
        log(f"  land cover: {src.width}x{src.height} @ {abs(src.res[0]):.3f} m -> {width}x{height} @ {res} m")
        vrt_opts = dict(crs=src.crs, transform=transform, width=width, height=height, resampling=Resampling.average)
        if src.nodata is None:
            vrt_opts.update(src_nodata=0, nodata=0)  # atlases mark missing imagery with 0
        with WarpedVRT(src, **vrt_opts) as vrt:
            mapper, how = intensity_mapper(vrt)
            log(f"  land-cover intensity: {how}")
            valid = vrt.dataset_mask() > 0
            if clip_area is not None:
                area = transform_geom(CLIP_AREA_CRS, src.crs, mapping(clip_area.segmentize(0.0005)))
                valid &= rasterize([(area, 1)], out_shape=(height, width), transform=transform,
                                   fill=0, dtype="uint8").astype(bool)

            def read_tile(x, y, w, h):
                out_tile = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                out_tile[:h, :w] = np.moveaxis(mapper(vrt.read([1, 2, 3], window=Window(x, y, w, h))), 0, -1)
                return out_tile

            if valid.any():
                classes, confidence = stream_predict(height, width, tile_size, overlap, batch_size,
                                                     read_tile, _predictor(lc, tile_size), log=log)
            else:
                classes = np.zeros((height, width), dtype=np.uint8)
                confidence = np.zeros((height, width), dtype=np.uint8)
        crs = src.crs
    classes[~valid] = NODATA
    confidence[~valid] = 0
    return {"classes": classes, "confidence": confidence, "valid": valid, "transform": transform,
            "resolution_m": res, "crs": crs, "mapper": mapper}


def vectorize_prediction(prediction: dict, options: dict | None = None) -> dict[str, list[dict]]:
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    if not prediction["valid"].any():
        return {name: [] for name in LAYERS}
    return vectorize_landcover(prediction["classes"], prediction["valid"], prediction["transform"],
                               prediction["resolution_m"], **{k: opts[k] for k in _VECTOR_KEYS})


def detect_landcover(path: Path, lc: LandcoverModel, options: dict | None = None, clip_area=None,
                     output_dir: Path | None = None, log: Callable = print) -> tuple[dict[str, list[dict]], Any]:
    """Predict + vectorize. Returns ({"forest": [...], "water": [...], "road": [...]}, crs).

    If output_dir is given, the class map is saved there as landcover_classes.tif for inspection.
    """
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    prediction = predict_landcover(path, lc, tile_size=opts["tile_size"], overlap=opts["overlap"],
                                   batch_size=opts["batch_size"], clip_area=clip_area, log=log)
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        write_class_raster(Path(output_dir) / "landcover_classes.tif", prediction["classes"],
                           prediction["transform"], prediction["crs"], PALETTE, NODATA)
    layers = vectorize_prediction(prediction, opts)
    log("  land cover: " + ", ".join(f"{k} {len(v):,}" for k, v in layers.items()))
    return layers, prediction["crs"]
