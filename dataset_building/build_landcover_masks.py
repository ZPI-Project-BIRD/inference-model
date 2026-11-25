from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.features import rasterize
from shapely.geometry import box

CRS = "EPSG:2180"
IGNORE = 255
CLASSES = {1: "forest", 2: "water", 3: "road"}
PALETTE = {0: (0, 0, 0), 1: (34, 139, 34), 2: (30, 110, 230), 3: (230, 200, 40), IGNORE: (255, 0, 255)}

LAYERS = ["OT_PTLZ_A", "OT_PTWP_A", "OT_SWRS_L", "OT_SWKN_L", "OT_SKJZ_L"]

ROAD_WIDTH_BY_CLASS = {
    "autostrada": 12.0,
    "droga ekspresowa": 10.0,
    "droga główna ruchu przyśpieszonego": 9.0,
    "droga główna": 7.0,
    "droga zbiorcza": 6.5,
    "droga lokalna": 5.5,
    "droga dojazdowa": 5.0,
    "droga wewnętrzna": 3.5,
}
ROAD_WIDTH_DEFAULT = 4.0
RIVER_WIDTH_BY_KIND = {"rzeka": 5.0}
RIVER_WIDTH_DEFAULT = 1.5
MIN_LINE_WIDTH = 1.0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", type=Path, help="Dataset directories (each with imagery/ and _temp/*_GML.zip).")
    p.add_argument("--output-name", default="landcover_masks", help="Mask folder created inside each dataset.")
    p.add_argument("--forest-kinds", nargs="+", default=["las", "zagajnik", "zadrzewienie"],
                   help="OT_PTLZ_A 'rodzaj' values counted as forest.")
    p.add_argument("--skip-unpaved", action="store_true", help="Leave out roads with materialNawierzchni 'grunt naturalny'.")
    p.add_argument("--binary", action="store_true",
                   help="Also write 0/255 per-class masks (<output-name>_<class>/<tile>_mask.png), the format the current training/cropping scripts read.")
    p.add_argument("--previews", type=int, default=20, help="Number of colour overlay previews to write.")
    return p.parse_args()

def extract_layers(dataset: Path) -> dict[str, list[Path]]:
    """Extract the needed layers from every county zip in _temp (skips ones already extracted)."""
    zips = sorted((dataset / "_temp").glob("*_GML.zip"))
    if not zips:
        raise RuntimeError(f"No BDOT10k packages (*_GML.zip) in {dataset / '_temp'}")
    found: dict[str, list[Path]] = {layer: [] for layer in LAYERS}
    for zip_path in zips:
        teryt = zip_path.name.split("_")[0]
        dest = dataset / "_temp" / teryt / "gml"
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                stem = Path(name).name
                for layer in LAYERS:
                    if stem.upper().endswith(f"__{layer}.XML") or stem.upper().endswith(f"__{layer}.GML"):
                        target = dest / name
                        if not target.exists():
                            print(f"  Extracting {stem}")
                            archive.extract(name, dest)
                        found[layer].append(target)
    for layer, files in found.items():
        if not files:
            print(f"  WARNING: {layer} not found in any package")
    return found


def _col(gdf, name):
    """Column lookup tolerant of case / GDAL renaming."""
    for c in gdf.columns:
        if c.lower() == name.lower():
            return gdf[c]
    return pd.Series([None] * len(gdf), index=gdf.index, dtype=object)


def read_layer(files: list[Path], bbox) -> gpd.GeoDataFrame:
    frames = []
    for f in files:
        try:
            gdf = gpd.read_file(f)
        except Exception as exc:
            print(f"  Skipping {f.name}: no readable features ({type(exc).__name__})")
            continue
        if gdf.empty:
            continue
        gdf = gdf.set_crs(CRS) if gdf.crs is None else gdf.to_crs(CRS)
        gdf = gdf[gdf.geometry.notna() & gdf.geometry.intersects(box(*bbox))]
        if not gdf.empty:
            frames.append(gdf)
    if not frames:
        return gpd.GeoDataFrame(geometry=[], crs=CRS)
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=CRS)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    lid = _col(gdf, "lokalnyId")
    if lid.notna().any():
        gdf = gdf[~lid.duplicated() | lid.isna()]
    return gdf


def _underground(gdf):
    return _col(gdf, "polozenie").fillna("").astype(str).str.startswith("pod")


def _numeric(series):
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def buffer_lines(gdf, widths):
    widths = np.maximum(np.asarray(widths, dtype=float), MIN_LINE_WIDTH)
    return gdf.geometry.buffer(widths / 2.0, cap_style="flat")


def load_classes(layers, bbox, args) -> dict[int, gpd.GeoSeries]:
    out = {}

    forest = read_layer(layers["OT_PTLZ_A"], bbox)
    if not forest.empty:
        kinds = _col(forest, "rodzaj").fillna("").astype(str)
        forest = forest[kinds.isin(args.forest_kinds)]
    out[1] = forest.geometry
    print(f"  forest polygons: {len(forest):,}")

    water_parts = []
    lakes = read_layer(layers["OT_PTWP_A"], bbox)
    water_parts.append(lakes.geometry)
    for layer in ("OT_SWRS_L", "OT_SWKN_L"):
        lines = read_layer(layers[layer], bbox)
        if lines.empty:
            continue
        lines = lines[~_underground(lines)]
        width = _numeric(_col(lines, "szerokosc"))
        fallback = _col(lines, "rodzaj").map(RIVER_WIDTH_BY_KIND).fillna(RIVER_WIDTH_DEFAULT)
        water_parts.append(buffer_lines(lines, width.fillna(fallback)))
        print(f"  {layer} lines: {len(lines):,} ({width.notna().mean():.0%} with width)")
    out[2] = gpd.GeoSeries(pd.concat(water_parts, ignore_index=True), crs=CRS)
    print(f"  water polygons: {len(lakes):,}")

    roads = read_layer(layers["OT_SKJZ_L"], bbox)
    if not roads.empty:
        roads = roads[~_underground(roads)]
        if args.skip_unpaved:
            roads = roads[_col(roads, "materialNawierzchni").fillna("") != "grunt naturalny"]
        width = _numeric(_col(roads, "szerokoscNawierzchni"))
        fallback = _col(roads, "klasaDrogi").map(ROAD_WIDTH_BY_CLASS).fillna(ROAD_WIDTH_DEFAULT)
        out[3] = buffer_lines(roads, width.fillna(fallback))
        print(f"  road carriageways: {len(roads):,} ({width.notna().mean():.0%} with width)")
    else:
        out[3] = gpd.GeoSeries([], crs=CRS)

    for k, geoms in out.items():
        geoms = geoms[geoms.notna() & ~geoms.is_empty]
        invalid = ~geoms.is_valid
        if invalid.any():
            geoms = geoms.copy()
            geoms[invalid] = geoms[invalid].buffer(0)
        out[k] = geoms.reset_index(drop=True)
    return out

def palette_image(mask: np.ndarray) -> Image.Image:
    img = Image.frombytes("P", (mask.shape[1], mask.shape[0]), np.ascontiguousarray(mask).tobytes())
    pal = [0] * 768
    for value, rgb in PALETTE.items():
        pal[value * 3:value * 3 + 3] = rgb
    img.putpalette(pal)
    return img


def save_preview(src, mask, path: Path, size=768):
    scale = size / max(src.width, src.height)
    h, w = max(1, round(src.height * scale)), max(1, round(src.width * scale))
    rgb = src.read([1, 2, 3], out_shape=(3, h, w), resampling=Resampling.average).astype(np.float32)
    if rgb.max() > 255:
        rgb = rgb / rgb.max() * 255
    rgb = np.moveaxis(rgb, 0, -1)
    small = np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.NEAREST))
    colour = np.zeros_like(rgb)
    for value, c in PALETTE.items():
        colour[small == value] = c
    alpha = np.where(small > 0, 0.45, 0.0)[..., None]
    blend = (rgb * (1 - alpha) + colour * alpha).clip(0, 255).astype(np.uint8)
    Image.fromarray(np.concatenate([rgb.clip(0, 255).astype(np.uint8), blend], axis=1)).save(path)


def process_dataset(dataset: Path, args):
    print("\n" + "=" * 70 + f"\n{dataset}\n" + "=" * 70)
    images = sorted((dataset / "imagery").glob("*.tif"))
    if not images:
        print("  No imagery - skipping")
        return

    bounds = []
    for p in images:
        with rasterio.open(p) as src:
            if src.crs is None or src.crs.to_epsg() != 2180:
                raise RuntimeError(f"Unexpected CRS for {p}: {src.crs}")
            bounds.append(src.bounds)
    b = np.array(bounds)
    pad = 50.0
    bbox = (b[:, 0].min() - pad, b[:, 1].min() - pad, b[:, 2].max() + pad, b[:, 3].max() + pad)

    print("Loading BDOT10k layers")
    classes = load_classes(extract_layers(dataset), bbox, args)
    sindex = {k: g.sindex for k, g in classes.items()}

    out_dir = dataset / args.output_name
    prev_dir = dataset / "previews" / args.output_name
    out_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    bin_dirs = {}
    if args.binary:
        for k, name in CLASSES.items():
            bin_dirs[k] = dataset / f"{args.output_name}_{name}"
            bin_dirs[k].mkdir(parents=True, exist_ok=True)

    rows = []
    for i, image_path in enumerate(images, 1):
        with rasterio.open(image_path) as src:
            tile = box(*src.bounds)
            mask = np.zeros((src.height, src.width), dtype=np.uint8)
            counts = {}
            for k in sorted(CLASSES):  # burn order: forest, water, road
                hits = classes[k].iloc[sindex[k].query(tile, predicate="intersects")]
                counts[CLASSES[k] + "_objects"] = len(hits)
                if len(hits):
                    burned = rasterize(((g, 1) for g in hits), out_shape=mask.shape, transform=src.transform,
                                       fill=0, dtype="uint8", all_touched=False).astype(bool)
                    mask[burned] = k
            valid = src.dataset_mask() > 0
            mask[~valid] = IGNORE

            mask_path = out_dir / f"{image_path.stem}_mask.png"
            palette_image(mask).save(mask_path)
            for k, d in bin_dirs.items():
                Image.fromarray(((mask == k) * 255).astype(np.uint8)).save(d / f"{image_path.stem}_mask.png")
            if i <= args.previews:
                save_preview(src, mask, prev_dir / f"{image_path.stem}_preview.jpg")

        row = {"image": str(image_path), "mask": str(mask_path), "width": mask.shape[1], "height": mask.shape[0]}
        for k, name in CLASSES.items():
            row[f"{name}_pixels"] = int(np.count_nonzero(mask == k))
            row[f"{name}_percentage"] = 100.0 * row[f"{name}_pixels"] / mask.size
        row["nodata_pixels"] = int(np.count_nonzero(mask == IGNORE))
        row.update(counts)
        rows.append(row)
        summary = ", ".join(f"{n} {row[n + '_percentage']:.1f}%" for n in CLASSES.values())
        print(f"\r  [{i}/{len(images)}] {image_path.name}: {summary}      ", end="", flush=True)
    print()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mask_summary.csv", index=False)
    total = df["width"].mul(df["height"]).sum()
    print(f"  Tiles: {len(df):,}  ->  {out_dir}")
    for name in CLASSES.values():
        print(f"  {name:>6}: {df[name + '_pixels'].sum() / total:6.2%} of pixels, "
              f"present in {(df[name + '_pixels'] > 0).sum():,} tiles")
    print(f"  Previews: {prev_dir}")


def main():
    args = parse_args()
    for dataset in args.datasets:
        process_dataset(dataset, args)


if __name__ == "__main__":
    main()
