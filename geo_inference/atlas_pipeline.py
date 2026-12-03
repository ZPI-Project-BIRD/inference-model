from __future__ import annotations

import logging
from contextlib import ExitStack
from math import ceil, floor
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import CRS as PyprojCRS, Transformer
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform_bounds, transform_geom
from rasterio.windows import Window, from_bounds, intersect
from shapely.geometry import mapping, shape
from shapely.ops import transform as transform_geometry

from .pipeline import process_file

log = logging.getLogger("geo-inference-atlas")
BLOCK = 512
IO_BLOCK = 2048 


def _project_utm_crs(project_area) -> CRS:
    min_lon, min_lat, max_lon, max_lat = project_area.bounds
    lon, lat = (min_lon + max_lon) / 2, (min_lat + max_lat) / 2
    zone = max(1, min(60, int((lon + 180) // 6) + 1))
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def _inspect_tile(path: Path, target_crs: CRS) -> dict[str, Any]:
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"Tile has no CRS: {path}")
        if src.count < 3:
            raise ValueError(f"Tile {path} has {src.count} band(s); atlas inference requires at least 3")
        transform, _, _ = calculate_default_transform(src.crs, target_crs, src.width, src.height, *src.bounds)
        pixel_size = (abs(transform.a) * abs(transform.e)) ** 0.5
        if pixel_size <= 0:
            raise ValueError(f"Could not determine pixel resolution for {path}")
        return {"path": path, "pixel_size_m": pixel_size, "crs": src.crs, "nodata": src.nodata,
                "dtype": src.dtypes[0]}


def _footprint(src, target_crs, transform, width, height) -> Window | None:
    window = from_bounds(*transform_bounds(src.crs, target_crs, *src.bounds, densify_pts=21), transform=transform)
    c0 = max(0, floor(window.col_off) - 1)
    r0 = max(0, floor(window.row_off) - 1)
    c1 = min(width, ceil(window.col_off + window.width) + 1)
    r1 = min(height, ceil(window.row_off + window.height) + 1)
    return Window(c0, r0, c1 - c0, r1 - r0) if c1 > c0 and r1 > r0 else None


def build_project_atlas(tile_paths: list[Path], project_area, atlas_path: Path, margin_m: float = 0.0,
                        min_resolution_m: float | None = None) -> dict[str, Any]:
    """Stitch the tiles into one image. min_resolution_m caps how fine the atlas gets: there is no
    point building it finer than the model's resolution, which it is resampled to anyway."""
    if not tile_paths:
        raise ValueError("Cannot build an atlas without source tiles")
    atlas_path.parent.mkdir(parents=True, exist_ok=True)
    target_crs = _project_utm_crs(project_area)
    tiles = sorted(
        (_inspect_tile(Path(p), target_crs) for p in tile_paths),
        key=lambda tile: (-tile["pixel_size_m"], tile["path"].name.lower()),
    )
    finest = min(tile["pixel_size_m"] for tile in tiles)
    res = max(finest, min_resolution_m) if min_resolution_m else finest
    dtype = "uint8" if all(tile["dtype"] == "uint8" for tile in tiles) else "float32"
    log.info("Building project atlas: %d tiles; target CRS=%s; pixel size=%.4fm (finest tile %.4fm); %s",
             len(tiles), target_crs, res, finest, dtype)
    for rank, tile in enumerate(tiles, start=1):
        log.info(
            "Atlas priority %d/%d: %s (pixel size %.4fm; crs=%s; nodata=%s)",
            rank, len(tiles), tile["path"].name, tile["pixel_size_m"], tile["crs"], tile["nodata"],
        )
    minx, miny, maxx, maxy = shape(
        transform_geom("EPSG:4326", target_crs, mapping(project_area), precision=-1)
    ).bounds
    minx, miny, maxx, maxy = minx - margin_m, miny - margin_m, maxx + margin_m, maxy + margin_m
    left, bottom = floor(minx / res) * res, floor(miny / res) * res
    right, top = ceil(maxx / res) * res, ceil(maxy / res) * res
    width, height = int(round((right - left) / res)), int(round((top - bottom) / res))
    if width <= 0 or height <= 0:
        raise ValueError("The project atlas is empty; the project area has no extent")
    transform = from_origin(left, top, res, res)
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 3, "dtype": dtype,
        "crs": target_crs, "transform": transform, "nodata": 0, "compress": "deflate", "zlevel": 1,
        "predictor": 2 if dtype == "uint8" else 3, "tiled": True, "blockxsize": BLOCK, "blockysize": BLOCK,
        "BIGTIFF": "IF_SAFER",
    }
    empty = 0
    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), ExitStack() as stack:
        layers = []
        for tile in tiles:
            src = stack.enter_context(rasterio.open(tile["path"]))
            footprint = _footprint(src, target_crs, transform, width, height)
            if footprint is None:
                log.warning(
                    "Tile %s does not overlap the project area: tile bounds %s, project bounds %s (lon/lat)",
                    tile["path"].name,
                    tuple(round(v, 6) for v in transform_bounds(src.crs, "EPSG:4326", *src.bounds)),
                    tuple(round(v, 6) for v in project_area.bounds),
                )
                continue
            downsampling = tile["pixel_size_m"] < 0.75 * res
            options = {
                "crs": target_crs, "transform": transform, "width": width, "height": height,
                "resampling": Resampling.average if downsampling else Resampling.bilinear,
                "dtype": dtype, "nodata": 0,     # anything outside the tile's imagery comes back as 0
            }
            if src.nodata is None and ColorInterp.alpha not in src.colorinterp:
                options.update(src_nodata=0, UNIFIED_SRC_NODATA="YES")
            layers.append((stack.enter_context(WarpedVRT(src, **options)), footprint))
        if not layers:
            raise ValueError("The project atlas is empty; none of the source tiles overlap it")
        with rasterio.open(atlas_path, "w", **profile) as dst:
            for row in range(0, height, IO_BLOCK):
                for col in range(0, width, IO_BLOCK):
                    block = Window(col, row, min(IO_BLOCK, width - col), min(IO_BLOCK, height - row))
                    out = np.zeros((3, block.height, block.width), dtype=dtype)
                    for vrt, footprint in layers:
                        if intersect(footprint, block):
                            data = vrt.read([1, 2, 3], window=block)
                            valid = (data != 0).any(axis=0)
                            if valid.any():
                                np.copyto(out, data, where=valid)
                    empty += int(np.count_nonzero(np.all(out == 0, axis=0)))
                    dst.write(out, window=block)
            dst.descriptions = ("red_or_band_1", "green_or_band_2", "blue_or_band_3")
    log.info("Atlas coverage: %.2f%% of the project bounding box has no imagery", 100.0 * empty / (width * height))
    return {
        "path": atlas_path,
        "crs": target_crs,
        "resolution_m": res,
        "width": width,
        "height": height,
        "tile_count": len(tiles),
    }


def process_project_atlas(
    tile_paths: list[Path],
    project_area,
    model,
    processor,
    args,
    device,
    atlas_path: Path,
    on_detections=None,
    storage_crs=None,
    landcover=None,
    landcover_options=None,
    on_landcover=None,
):
    atlas_info = build_project_atlas(
        tile_paths, project_area, atlas_path, margin_m=getattr(args, "edge_margin_m", 0.0),
        min_resolution_m=getattr(args, "training_resolution_m", None),
    )
    log.info(
        "Atlas ready: %dx%d pixels at %.4fm; running one project-wide inference",
        atlas_info["width"], atlas_info["height"], atlas_info["resolution_m"],
    )
    transformer = None
    if storage_crs is not None:
        source = PyprojCRS.from_user_input(atlas_info["crs"])
        destination = PyprojCRS.from_user_input(storage_crs)
        if source != destination:
            transformer = Transformer.from_crs(source, destination, always_xy=True)

    def convert(features):
        if transformer is None:
            return features
        return [dict(f, geometry=transform_geometry(transformer.transform, f["geometry"])) for f in features]

    def callback(features):
        on_detections(convert(features))

    landcover_layers: dict[str, list] = {}
    road_cut = None
    if landcover is not None:
        from .geometry_landcover import road_bands
        from .landcover import detect_landcover

        log.info("Atlas: running land-cover detection")
        landcover_layers, _ = detect_landcover(
            atlas_path, landcover, landcover_options, clip_area=project_area, output_dir=args.output,
        )
        if getattr(args, "road_cut_buildings", True):
            roads = [r for r in landcover_layers.get("road", []) if not r.get("bridged_gap")]
            road_cut = road_bands(roads, margin_m=getattr(args, "building_road_cut_margin_m", 0.0))
            log.info("Atlas: cutting %d road surfaces out of the building mask", len(road_cut))

    features, crs = process_file(
        atlas_path, model, processor, args, device,
        on_detections=callback if on_detections is not None else None,
        clip_area=project_area,
        exclude_geoms=road_cut,
    )
    if landcover_layers:
        landcover_layers = {kind: convert(feats) for kind, feats in landcover_layers.items()}
        if on_landcover is not None:
            for kind, feats in landcover_layers.items():
                on_landcover(kind, feats)

    if storage_crs is not None:
        features, crs = convert(features), storage_crs
    return features, crs, atlas_info, landcover_layers
