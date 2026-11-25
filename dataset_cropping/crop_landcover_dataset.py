from __future__ import annotations

import argparse
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window
from rasterio.windows import transform as window_transform

CLASSES = {0: "background", 1: "forest", 2: "water", 3: "road"}
IGNORE = 255
COUNT_VALUES = [0, 1, 2, 3, IGNORE]

DEFAULT_RESOLUTION_M = 0.5
CROP_SIZE = 512
CELL = 16
CANDIDATE_STRIDE = 2
BLOCK_SIZE_M = 1_000
SPLIT_FRACTIONS = {"test": 0.15, "val": 0.15}
SEED = 67
DEFAULT_CROPS = {"train": 15_000, "val": 2_000, "test": 2_000}

CATEGORY_FRACTIONS = {"water": 0.30, "forest": 0.20, "road": 0.25, "random": 0.25}
CATEGORY_MIN = {"water": 0.05, "forest": 0.15, "road": 0.05}
MAX_NODATA = 0.02

MOSAIC_BLOCK = 1024
TILE_CACHE = 32

def _mosaic_dir(area: Path, res: float) -> Path:
    return area / f"landcover_mosaic_{res:g}m"


@lru_cache(maxsize=TILE_CACHE)
def _read_tile(image: str, mask: str):
    with rasterio.open(image) as src:
        data = src.read([1, 2, 3])
        transform, crs = src.transform, src.crs
    with Image.open(mask) as m:
        if m.mode not in ("P", "L"):
            raise ValueError(f"{mask}: expected a palette/L mask, got mode {m.mode}")
        labels = np.asarray(m)
    if labels.shape != data.shape[1:]:
        raise ValueError(f"{mask} is {labels.shape}, imagery is {data.shape[1:]}")
    return data, labels, transform, crs


def build_mosaic(area: Path, res: float, mask_dir: str, rebuild: bool) -> tuple[Path, Path]:
    out_dir = _mosaic_dir(area, res)
    img_path, msk_path = out_dir / "imagery.tif", out_dir / "mask.tif"
    if img_path.exists() and msk_path.exists() and not rebuild:
        print(f"  Using existing mosaic {out_dir}")
        return img_path, msk_path

    tiles = []
    for image in sorted((area / "imagery").glob("*.tif")):
        mask = area / mask_dir / f"{image.stem}_mask.png"
        if not mask.exists():
            print(f"  WARNING: no mask for {image.name}, skipping")
            continue
        with rasterio.open(image) as src:
            tiles.append({"image": str(image), "mask": str(mask), "bounds": tuple(src.bounds),
                          "crs": src.crs, "dtype": src.dtypes[0], "count": src.count})
    if not tiles:
        raise RuntimeError(f"No imagery/mask pairs in {area} (did you run build_landcover_masks.py?)")
    crs, dtype = tiles[0]["crs"], tiles[0]["dtype"]
    if any(t["crs"] != crs for t in tiles):
        raise RuntimeError(f"Tiles in {area} use more than one CRS")
    if any(t["count"] < 3 for t in tiles):
        raise RuntimeError(f"Some tiles in {area} have fewer than 3 bands")

    b = np.array([t["bounds"] for t in tiles])
    left, bottom = math.floor(b[:, 0].min() / res) * res, math.floor(b[:, 1].min() / res) * res
    right, top = math.ceil(b[:, 2].max() / res) * res, math.ceil(b[:, 3].max() / res) * res
    width, height = int(round((right - left) / res)), int(round((top - bottom) / res))
    transform = from_origin(left, top, res, res)
    print(f"  Mosaicking {len(tiles):,} tiles -> {width:,} x {height:,} px at {res:g} m")

    out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(driver="GTiff", width=width, height=height, crs=crs, transform=transform,
                  compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    tmp_img, tmp_msk = out_dir / "imagery.tif.partial", out_dir / "mask.tif.partial"
    _read_tile.cache_clear()
    with rasterio.open(tmp_img, "w", count=3, dtype=dtype, **common) as dimg, \
            rasterio.open(tmp_msk, "w", count=1, dtype="uint8", nodata=IGNORE, **common) as dmsk:
        n_blocks = math.ceil(height / MOSAIC_BLOCK) * math.ceil(width / MOSAIC_BLOCK)
        done = 0
        for row in range(0, height, MOSAIC_BLOCK):
            for col in range(0, width, MOSAIC_BLOCK):
                win = Window(col, row, min(MOSAIC_BLOCK, width - col), min(MOSAIC_BLOCK, height - row))
                bt = window_transform(win, transform)
                bl, btop = bt.c, bt.f
                br, bb = bl + win.width * res, btop - win.height * res
                hits = np.nonzero((b[:, 0] < br) & (b[:, 2] > bl) & (b[:, 1] < btop) & (b[:, 3] > bb))[0]
                img = np.zeros((3, win.height, win.width), dtype=dtype)
                msk = np.full((win.height, win.width), IGNORE, dtype=np.uint8)
                for i in hits:
                    data, labels, src_tr, src_crs = _read_tile(tiles[i]["image"], tiles[i]["mask"])
                    t_img = np.zeros_like(img)
                    t_msk = np.full_like(msk, IGNORE)
                    cover = np.zeros(msk.shape, dtype=np.uint8)
                    kw = dict(src_transform=src_tr, src_crs=src_crs, dst_transform=bt, dst_crs=crs)
                    reproject(data, t_img, resampling=Resampling.average, **kw)
                    reproject(labels, t_msk, resampling=Resampling.mode, **kw)
                    reproject(np.ones(labels.shape, np.uint8), cover, resampling=Resampling.nearest,
                              src_nodata=0, dst_nodata=0, **kw)
                    sel = cover > 0
                    img[:, sel] = t_img[:, sel]
                    msk[sel] = t_msk[sel]
                dimg.write(img, window=win)
                dmsk.write(msk, 1, window=win)
                done += 1
                print(f"\r  block {done}/{n_blocks}", end="", flush=True)
        print()
    _read_tile.cache_clear()
    tmp_img.replace(img_path)
    tmp_msk.replace(msk_path)
    (out_dir / "cell_counts.npz").unlink(missing_ok=True)
    return img_path, msk_path


def cell_counts(mask_path: Path, cell: int) -> np.ndarray:
    cache = mask_path.parent / "cell_counts.npz"
    if cache.exists():
        z = np.load(cache)
        if int(z["cell"]) == cell:
            return z["counts"]
    with rasterio.open(mask_path) as src:
        h, w = src.height, src.width
        gh, gw = math.ceil(h / cell), math.ceil(w / cell)
        counts = np.zeros((len(COUNT_VALUES), gh, gw), dtype=np.int32)
        strip = 64
        for r0 in range(0, gh, strip):
            r1 = min(gh, r0 + strip)
            y0, y1 = r0 * cell, min(h, r1 * cell)
            data = src.read(1, window=Window(0, y0, w, y1 - y0))
            counts[:, r0:r1] = _count_cells(data, r1 - r0, gw, cell)
    np.savez_compressed(cache, counts=counts, cell=cell)
    return counts


def _count_cells(data: np.ndarray, rows: int, gw: int, cell: int) -> np.ndarray:
    padded = np.full((rows * cell, gw * cell), IGNORE, dtype=np.uint8)
    padded[:data.shape[0], :data.shape[1]] = data
    v = padded.reshape(rows, cell, gw, cell)
    return np.stack([(v == val).sum(axis=(1, 3)) for val in COUNT_VALUES])


def window_sums(a: np.ndarray, k: int) -> np.ndarray:
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.int64)
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def cell_blocks(transform, gh: int, gw: int, cell: int, res: float):
    xs = transform.c + (np.arange(gw) + 0.5) * cell * res
    ys = transform.f - (np.arange(gh) + 0.5) * cell * res
    return np.floor(xs / BLOCK_SIZE_M).astype(np.int64), np.floor(ys / BLOCK_SIZE_M).astype(np.int64)


def split_grid(name: str, bx: np.ndarray, by: np.ndarray, valid: np.ndarray, splits: dict) -> np.ndarray:
    ux, ix = np.unique(bx, return_inverse=True)
    uy, iy = np.unique(by, return_inverse=True)
    table = np.full((len(uy), len(ux)), -1, dtype=np.int8)
    for r, y in enumerate(uy):
        for c, x in enumerate(ux):
            s = splits.get((name, int(x), int(y)))
            if s is not None:
                table[r, c] = SPLIT_CODES[s]
    grid = table[iy][:, ix]
    grid[~valid] = -1
    return grid


def assign_splits(blocks: list[tuple], seed: int) -> dict[tuple, str]:
    blocks = sorted(blocks)
    random.Random(seed).shuffle(blocks)
    if len(blocks) < 6:
        print("WARNING: fewer than 6 geographic blocks; split reliability is limited.")
    n_test = max(1, round(len(blocks) * SPLIT_FRACTIONS["test"]))
    n_val = max(1, round(len(blocks) * SPLIT_FRACTIONS["val"]))
    if n_test + n_val >= len(blocks):
        n_test, n_val = 1, 1
    return {blk: ("test" if i < n_test else "val" if i < n_test + n_val else "train") for i, blk in enumerate(blocks)}


SPLIT_CODES = {"train": 0, "val": 1, "test": 2}


def area_candidates(area: str, counts: np.ndarray, split_grid: np.ndarray, height: int, width: int,
                    crop: int, cell: int, stride: int) -> pd.DataFrame:
    k = crop // cell
    total = float(k * k * cell * cell)
    sums = np.stack([window_sums(c, k) for c in counts])
    max_i, max_j = (height - crop) // cell, (width - crop) // cell
    if max_i < 0 or max_j < 0:
        return pd.DataFrame()
    sums = sums[:, :max_i + 1:stride, :max_j + 1:stride]
    split_of = np.full(sums.shape[1:], -1, dtype=np.int8)
    for code in SPLIT_CODES.values():
        homogeneous = window_sums((split_grid == code).astype(np.int32), k)[:max_i + 1:stride, :max_j + 1:stride]
        split_of[homogeneous == k * k] = code
    nodata = sums[COUNT_VALUES.index(IGNORE)] / total
    ok = (split_of >= 0) & (nodata <= MAX_NODATA)
    ii, jj = np.nonzero(ok)
    df = pd.DataFrame({
        "area": area,
        "y": (ii * stride * cell).astype(np.int64),
        "x": (jj * stride * cell).astype(np.int64),
        "split_code": split_of[ii, jj],
        "nodata_fraction": nodata[ii, jj].astype(np.float32),
    })
    for value, name in CLASSES.items():
        df[f"{name}_fraction"] = (sums[COUNT_VALUES.index(value)][ii, jj] / total).astype(np.float32)
    return df


def matches(df: pd.DataFrame, category: str) -> np.ndarray:
    if category == "random":
        return np.ones(len(df), dtype=bool)
    return (df[f"{category}_fraction"] >= CATEGORY_MIN[category]).to_numpy()


def sample_split(cands: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cats = list(CATEGORY_FRACTIONS)
    targets = {c: int(round(count * CATEGORY_FRACTIONS[c])) for c in cats}
    targets["random"] += count - sum(targets.values())
    picked, used = [], np.zeros(len(cands), dtype=bool)
    for cat in cats:
        n = targets[cat]
        pool = np.nonzero(matches(cands, cat) & ~used)[0]
        if len(pool) == 0:
            print(f"  WARNING: no '{cat}' candidates; moving {n} crops to 'random'")
            targets["random"] += n
            continue
        replace = len(pool) < n
        if replace:
            print(f"  WARNING: only {len(pool):,} distinct '{cat}' positions for {n:,} crops; some repeat")
        take = rng.choice(pool, size=n, replace=replace)
        used[take] = True
        rows = cands.iloc[take].copy()
        rows["category"] = cat
        picked.append(rows)
    out = pd.concat(picked, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

def class_stats(df: pd.DataFrame) -> dict:
    freq = {name: float(df[f"{name}_fraction"].mean()) for name in CLASSES.values()}
    med = float(np.median([f for f in freq.values() if f > 0]))
    weights = {name: (round(min(10.0, med / f), 3) if f > 0 else 0.0) for name, f in freq.items()}
    return {"pixel_frequency": freq, "median_frequency_weights": weights,
            "categories": df["category"].value_counts().to_dict(), "crops": len(df)}


PALETTE = {0: (0, 0, 0), 1: (34, 139, 34), 2: (30, 110, 230), 3: (230, 200, 40), IGNORE: (255, 0, 255)}


def write_previews(df: pd.DataFrame, out_dir: Path, n: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(df.head(n).itertuples()):
        win = Window(row.x, row.y, row.crop_size, row.crop_size)
        with rasterio.open(row.image) as s:
            img = np.moveaxis(s.read([1, 2, 3], window=win), 0, -1)
        with rasterio.open(row.mask) as s:
            msk = s.read(1, window=win)
        img = np.clip(img, 0, 255).astype(np.uint8)
        colour = np.zeros_like(img)
        for v, c in PALETTE.items():
            colour[msk == v] = c
        a = np.where(msk > 0, 0.45, 0.0)[..., None]
        blend = (img * (1 - a) + colour * a).astype(np.uint8)
        Image.fromarray(np.concatenate([img, blend], axis=1)).save(
            out_dir / f"{idx:03d}_{row.split}_{row.category}_{row.area}.jpg")


class LandcoverCropDataset:
    def __init__(self, manifest_csv: str | Path, augment: bool = False):
        self.df = pd.read_csv(manifest_csv)
        self.augment = augment
        self._handles: dict[str, rasterio.io.DatasetReader] = {}

    def __len__(self):
        return len(self.df)

    def _open(self, path: str):
        if path not in self._handles:  # opened lazily, so each DataLoader worker gets its own handles
            self._handles[path] = rasterio.open(path)
        return self._handles[path]

    def _load_crop(self, row):
        win = Window(int(row.x), int(row.y), int(row.crop_size), int(row.crop_size))
        image = np.moveaxis(self._open(row.image).read([1, 2, 3], window=win), 0, -1)
        mask = self._open(row.mask).read(1, window=win)
        return np.clip(image, 0, 255).astype(np.uint8), mask

    @staticmethod
    def _augment(image, mask, rng):
        if rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if rng.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
        turns = rng.randint(0, 3)
        if turns:
            image, mask = np.rot90(image, turns), np.rot90(mask, turns)
        image = image.astype(np.float32)
        image = image * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
        image = 255 * np.power(np.clip(image / 255, 0, 1), rng.uniform(0.85, 1.15))
        return np.clip(image, 0, 255).astype(np.uint8), mask

    def __getitem__(self, index):
        import torch
        row = self.df.iloc[index]
        image, mask = self._load_crop(row)
        if self.augment:
            image, mask = self._augment(image, mask, random)
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        mask = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return image, mask

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--areas", nargs="+", type=Path, required=True, help="Dataset directories (imagery/ + landcover_masks/).")
    p.add_argument("--output", type=Path, default=Path("landcover_training"), help="Directory for manifests and stats.")
    p.add_argument("--resolution", type=float, default=DEFAULT_RESOLUTION_M, help="Target metres per pixel.")
    p.add_argument("--crop-size", type=int, default=CROP_SIZE)
    p.add_argument("--mask-dir", default="landcover_masks", help="Mask folder name inside each dataset.")
    p.add_argument("--train-crops", type=int, default=DEFAULT_CROPS["train"])
    p.add_argument("--val-crops", type=int, default=DEFAULT_CROPS["val"])
    p.add_argument("--test-crops", type=int, default=DEFAULT_CROPS["test"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--rebuild", action="store_true", help="Rebuild mosaics even if they exist.")
    p.add_argument("--previews", type=int, default=24, help="Number of preview crops to save.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.crop_size % CELL:
        raise SystemExit(f"--crop-size must be a multiple of {CELL}")
    args.output.mkdir(parents=True, exist_ok=True)

    areas = []
    for area in args.areas:
        if not (area / "imagery").is_dir() or not any((area / "imagery").glob("*.tif")):
            print(f"Skipping {area}: no imagery")
            continue
        print(f"\n== {area}")
        img, msk = build_mosaic(area, args.resolution, args.mask_dir, args.rebuild)
        counts = cell_counts(msk, CELL)
        with rasterio.open(msk) as src:
            transform, h, w = src.transform, src.height, src.width
        bx, by = cell_blocks(transform, counts.shape[1], counts.shape[2], CELL, args.resolution)
        valid_cells = counts[COUNT_VALUES.index(IGNORE)] < CELL * CELL
        areas.append({"name": area.name, "image": str(img.resolve()), "mask": str(msk.resolve()),
                      "counts": counts, "bx": bx, "by": by, "valid": valid_cells, "h": h, "w": w})

    if not areas:
        raise SystemExit("No usable areas.")

    blocks = set()
    for a in areas:
        rows, cols = np.nonzero(a["valid"])
        blocks |= {(a["name"], int(x), int(y)) for x, y in set(zip(a["bx"][cols], a["by"][rows]))}
    blocks = sorted(blocks)
    splits = assign_splits(blocks, args.seed)

    frames = []
    for a in areas:
        grid = split_grid(a["name"], a["bx"], a["by"], a["valid"], splits)
        cands = area_candidates(a["name"], a["counts"], grid, a["h"], a["w"], args.crop_size, CELL, CANDIDATE_STRIDE)
        if cands.empty:
            continue
        cands["image"], cands["mask"] = a["image"], a["mask"]
        frames.append(cands)
        print(f"  {a['name']}: {len(cands):,} candidate positions")
    cands = pd.concat(frames, ignore_index=True)
    code_to_split = {v: k for k, v in SPLIT_CODES.items()}
    cands["split"] = cands["split_code"].map(code_to_split)

    counts_wanted = {"train": args.train_crops, "val": args.val_crops, "test": args.test_crops}
    stats, manifests = {}, {}
    for split, n in counts_wanted.items():
        pool = cands[cands["split"] == split].reset_index(drop=True)
        print(f"\nSampling {split}: {n:,} crops from {len(pool):,} candidates")
        if pool.empty:
            raise SystemExit(f"No candidates for split '{split}'")
        df = sample_split(pool, n, args.seed + SPLIT_CODES[split])
        df["crop_size"] = args.crop_size
        df["resolution_m"] = args.resolution
        df = df[["area", "image", "mask", "split", "x", "y", "crop_size", "resolution_m", "category"]
                + [f"{n}_fraction" for n in CLASSES.values()] + ["nodata_fraction"]]
        df.to_csv(args.output / f"{split}.csv", index=False)
        manifests[split] = df
        stats[split] = class_stats(df)
        f = stats[split]["pixel_frequency"]
        print("  pixel share: " + ", ".join(f"{k} {v:.1%}" for k, v in f.items()))

    stats["config"] = {"resolution_m": args.resolution, "crop_size": args.crop_size,
                       "category_fractions": CATEGORY_FRACTIONS, "category_min": CATEGORY_MIN,
                       "classes": CLASSES, "ignore_index": IGNORE, "seed": args.seed}
    (args.output / "class_stats.json").write_text(json.dumps(stats, indent=2))
    write_previews(manifests["train"], args.output / "previews", args.previews)
    print(f"\nManifests, class_stats.json and previews written to {args.output}")
    print("Suggested CE weights (train): " + json.dumps(stats["train"]["median_frequency_weights"]))


if __name__ == "__main__":
    main()
