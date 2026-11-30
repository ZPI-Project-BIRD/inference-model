import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# atlas_database_worker reads these at import time; the tests never touch a database or a model.
os.environ.setdefault("MODEL_DIR", str(ROOT / "tests" / "no-model"))
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:1/test")

UTM33 = "EPSG:32633"
ORIGIN = (500000.0, 5650000.0)   # a point in western Poland, UTM zone 33N


def write_rgb(path, data, transform, crs=UTM33, nodata=None):
    """Write a (3, h, w) array as a GeoTIFF."""
    import rasterio

    profile = {"driver": "GTiff", "width": data.shape[2], "height": data.shape[1], "count": 3,
               "dtype": str(data.dtype), "crs": crs, "transform": transform}
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return Path(path)


def utm_to_lonlat(geom):
    from pyproj import Transformer
    from shapely.ops import transform

    to_lonlat = Transformer.from_crs(UTM33, "EPSG:4326", always_xy=True).transform
    return transform(to_lonlat, geom)


def iou(a, b):
    union = a.union(b).area
    return a.intersection(b).area / union if union else 1.0


@pytest.fixture
def grey_raster(tmp_path):
    """Factory: a flat grey RGB GeoTIFF covering [x0, x0 + size_m] x [y0, y0 + size_m] (UTM33)."""
    from rasterio.transform import from_origin

    def make(name="image.tif", size_m=100.0, res=0.25, value=120, x0=ORIGIN[0], y0=ORIGIN[1]):
        n = int(round(size_m / res))
        data = np.full((3, n, n), value, dtype=np.uint8)
        transform = from_origin(x0, y0 + size_m, res, res)
        return write_rgb(tmp_path / name, data, transform), transform

    return make
