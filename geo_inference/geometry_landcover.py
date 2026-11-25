from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

BACKGROUND, FOREST, WATER, ROAD = 0, 1, 2, 3
NODATA = 255
AREA_CLASSES = {FOREST: "forest", WATER: "water"}

_N8 = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
_N4 = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def _padded(mask: np.ndarray, fill=0):
    pad = np.full((mask.shape[0] + 2, mask.shape[1] + 2), fill, dtype=mask.dtype)
    pad[1:-1, 1:-1] = mask
    return pad


def _offsets(width, neighbours):
    return [int(dr * width + dc) for dr, dc in neighbours]


def _gather(flat, idx, offs):
    return np.stack([flat[idx + o] for o in offs])


def fill_class(classes: np.ndarray, target: int = ROAD, nodata: int = NODATA) -> np.ndarray:
    pad = _padded(classes, nodata)
    flat = pad.ravel()
    offs = _offsets(pad.shape[1], _N4)
    todo = np.flatnonzero(flat == target)
    candidates = [v for v in (BACKGROUND, FOREST, WATER) if v != target]
    while todo.size:
        neigh = _gather(flat, todo, offs)                  # (4, n)
        counts = np.stack([(neigh == v).sum(0) for v in candidates])  # (k, n)
        has = counts.max(0) > 0
        if not has.any():
            flat[todo] = BACKGROUND
            break
        best = np.array(candidates, dtype=flat.dtype)[counts.argmax(0)]
        flat[todo[has]] = best[has]   # all reads above came from the previous state
        todo = todo[~has]
    return pad[1:-1, 1:-1].copy()


def edge_distance(mask: np.ndarray) -> np.ndarray:
    pad = _padded(mask.astype(np.uint8))
    flat = pad.ravel()
    dist = np.zeros(flat.shape, dtype=np.int32)
    offs = _offsets(pad.shape[1], _N4)
    idx = np.flatnonzero(flat)
    level = 0
    while idx.size:
        level += 1
        border = (_gather(flat, idx, offs) == 0).any(0)
        dist[idx[border]] = level
        flat[idx[border]] = 0
        idx = idx[~border]
    return dist.reshape(pad.shape)[1:-1, 1:-1]


def thin(mask: np.ndarray) -> np.ndarray:
    pad = _padded(mask.astype(np.uint8))
    flat = pad.ravel()
    offs = _offsets(pad.shape[1], _N8)
    idx = np.flatnonzero(flat)
    while True:
        changed = False
        for step in (0, 1):
            n = _gather(flat, idx, offs)
            b = n.sum(0)
            a = ((n == 0) & (np.roll(n, -1, axis=0) == 1)).sum(0)
            if step == 0:
                c = (n[0] * n[2] * n[4] == 0) & (n[2] * n[4] * n[6] == 0)
            else:
                c = (n[0] * n[2] * n[6] == 0) & (n[0] * n[4] * n[6] == 0)
            delete = (b >= 2) & (b <= 6) & (a == 1) & c
            if delete.any():
                flat[idx[delete]] = 0
                idx = idx[~delete]
                changed = True
        if not changed:
            break
    return pad[1:-1, 1:-1].astype(bool)


def box_blur(a: np.ndarray, radius: int, axis: int) -> np.ndarray:
    if radius < 1:
        return a
    a = np.moveaxis(a, axis, 0)
    n = a.shape[0]
    c = np.concatenate([np.zeros((1,) + a.shape[1:], np.float64), np.cumsum(a, axis=0, dtype=np.float64)])
    i = np.arange(n)
    lo, hi = np.clip(i - radius, 0, n), np.clip(i + radius + 1, 0, n)
    shape = (n,) + (1,) * (a.ndim - 1)
    out = (c[hi] - c[lo]) / (hi - lo).reshape(shape)
    return np.moveaxis(out.astype(np.float32), 0, axis)


def gaussian_like(a: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0:
        return a.astype(np.float32)
    r = max(1, int(round((math.sqrt(4 * sigma_px ** 2 + 1) - 1) / 2)))  # 3 passes of radius r: var = r(r+1)
    out = a.astype(np.float32)
    for _ in range(3):
        out = box_blur(box_blur(out, r, 0), r, 1)
    return out


def smooth_classes(areas: np.ndarray, valid: np.ndarray, sigma_px: float, upsample: int,
                   values=(BACKGROUND, FOREST, WATER)) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    h, w = areas.shape
    H, W = h * upsample, w * upsample
    best = np.full((H, W), -1.0, dtype=np.float32)
    out = np.full((H, W), NODATA, dtype=np.uint8)

    def up(field):
        if upsample == 1:
            return field
        return np.asarray(Image.fromarray(field.astype(np.float32), mode="F").resize((W, H), Image.Resampling.BILINEAR))

    for v in values:
        ind = ((areas == v) & valid)
        if not ind.any():
            continue
        field = up(gaussian_like(ind, sigma_px))
        better = field > best
        best[better] = field[better]
        out[better] = v
    valid_up = up(valid.astype(np.float32)) >= 0.5 if upsample > 1 else valid
    out[~valid_up] = NODATA
    return out, valid_up

class RoadGraph:
    def __init__(self):
        self.pos: dict[int, tuple[float, float]] = {}
        self.edges: dict[int, dict] = {}
        self.adj: dict[int, set[int]] = defaultdict(set)
        self._next_node = self._next_edge = 0

    def add_node(self, pos):
        n = self._next_node
        self._next_node += 1
        self.pos[n] = pos
        return n

    def add_edge(self, a, b, path, gap=False):
        e = self._next_edge
        self._next_edge += 1
        self.edges[e] = {"a": a, "b": b, "path": path, "gap": gap}
        self.adj[a].add(e)
        self.adj[b].add(e)
        return e

    def remove_edge(self, e):
        edge = self.edges.pop(e)
        self.adj[edge["a"]].discard(e)
        self.adj[edge["b"]].discard(e)

    def degree(self, n):
        return sum(2 if self.edges[e]["a"] == self.edges[e]["b"] else 1 for e in self.adj[n])

    def other(self, e, n):
        edge = self.edges[e]
        return edge["b"] if edge["a"] == n else edge["a"]

    def oriented_path(self, e, start):
        edge = self.edges[e]
        return edge["path"] if edge["a"] == start else edge["path"][::-1]

    def drop_isolated_nodes(self):
        for n in [n for n in self.pos if not self.adj[n]]:
            del self.pos[n]
            self.adj.pop(n, None)


def _path_length(path):
    return sum(math.dist(p, q) for p, q in zip(path, path[1:]))


def build_graph(skeleton: np.ndarray) -> RoadGraph:
    rows, cols = np.nonzero(skeleton)
    pixels = set(zip(rows.tolist(), cols.tolist()))
    neighbours = {p: [(p[0] + dr, p[1] + dc) for dr, dc in _N8 if (p[0] + dr, p[1] + dc) in pixels] for p in pixels}
    node_px = {p for p, nb in neighbours.items() if len(nb) != 2}

    g = RoadGraph()
    node_of: dict[tuple[int, int], int] = {}
    for p in node_px:                       # cluster touching node pixels
        if p in node_of:
            continue
        cluster, stack = [], [p]
        node_of[p] = -1
        while stack:
            q = stack.pop()
            cluster.append(q)
            for r in neighbours[q]:
                if r in node_px and r not in node_of:
                    node_of[r] = -1
                    stack.append(r)
        n = g.add_node((float(np.mean([c[0] for c in cluster])), float(np.mean([c[1] for c in cluster]))))
        for q in cluster:
            node_of[q] = n

    visited: set[tuple[int, int]] = set()

    def walk(start_node_px, first):
        path, prev, cur = [start_node_px, first], start_node_px, first
        while cur not in node_px:
            visited.add(cur)
            nxt = [r for r in neighbours[cur] if r != prev and r not in path[-3:-1]]
            if not nxt:
                return path, None
            prev, cur = cur, nxt[0]
            if cur in visited and cur not in node_px:   # closed loop back onto itself
                return path, None
            path.append(cur)
        return path, cur

    for p in node_px:
        for first in neighbours[p]:
            if first in node_px:
                if node_of[first] != node_of[p] and node_of[p] < node_of[first]:
                    g.add_edge(node_of[p], node_of[first], [g.pos[node_of[p]], g.pos[node_of[first]]])
                continue
            if first in visited:
                continue
            path, end = walk(p, first)
            if end is None:
                continue
            a, b = node_of[p], node_of[end]
            g.add_edge(a, b, [g.pos[a]] + [tuple(map(float, q)) for q in path[1:-1]] + [g.pos[b]])

    for p in pixels - visited - node_px:
        if p in visited:
            continue
        n = g.add_node((float(p[0]), float(p[1])))
        visited.add(p)
        loop, prev, cur = [p], p, neighbours[p][0]
        while cur != p:
            visited.add(cur)
            loop.append(cur)
            nxt = [r for r in neighbours[cur] if r != prev]
            prev, cur = cur, nxt[0] if nxt else p
            if len(loop) > len(pixels):
                break
        g.add_edge(n, n, [tuple(map(float, q)) for q in loop] + [(float(p[0]), float(p[1]))])
    return g


def prune_spurs(g: RoadGraph, max_len_px: float, rounds: int = 3):
    for _ in range(rounds):
        removed = False
        for e in list(g.edges):
            if e not in g.edges:
                continue
            edge = g.edges[e]
            a, b = edge["a"], edge["b"]
            if a == b:
                continue
            da, db = g.degree(a), g.degree(b)
            if ((da == 1 and db >= 3) or (db == 1 and da >= 3)) and _path_length(edge["path"]) < max_len_px:
                g.remove_edge(e)
                removed = True
        merge_degree2(g)
        if not removed:
            break
    g.drop_isolated_nodes()


def merge_degree2(g: RoadGraph):
    for n in list(g.pos):
        if n not in g.pos or len(g.adj[n]) != 2:
            continue
        e1, e2 = list(g.adj[n])
        if g.edges[e1]["a"] == g.edges[e1]["b"] or g.edges[e2]["a"] == g.edges[e2]["b"]:
            continue
        u, v = g.other(e1, n), g.other(e2, n)
        p1 = g.oriented_path(e1, u)          # u ... n
        p2 = g.oriented_path(e2, n)          # n ... v
        gap = g.edges[e1]["gap"] or g.edges[e2]["gap"]
        g.remove_edge(e1)
        g.remove_edge(e2)
        g.add_edge(u, v, p1 + p2[1:], gap=gap)
        del g.pos[n]
        g.adj.pop(n, None)


def _end_direction(g, n, look_px):
    (e,) = g.adj[n]
    path = g.oriented_path(e, n)
    tip = np.array(path[0])
    acc, back = 0.0, np.array(path[-1])
    for p, q in zip(path, path[1:]):
        acc += math.dist(p, q)
        if acc >= look_px:
            back = np.array(q)
            break
    v = tip - back
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else None


def bridge_gaps(g: RoadGraph, max_gap_px: float, max_angle_deg: float, look_px: float):
    ends = [n for n in g.pos if g.degree(n) == 1]
    dirs = {n: _end_direction(g, n, look_px) for n in ends}
    cos_tol = math.cos(math.radians(max_angle_deg))
    pts = {n: np.array(g.pos[n]) for n in ends}
    cell = max(max_gap_px, 1.0)
    grid = defaultdict(list)
    for n in ends:
        grid[(int(pts[n][0] // cell), int(pts[n][1] // cell))].append(n)

    candidates = []
    for n in ends:
        if dirs[n] is None:
            continue
        gr, gc = int(pts[n][0] // cell), int(pts[n][1] // cell)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                for m in grid[(gr + dr, gc + dc)]:
                    if m <= n or dirs[m] is None:
                        continue
                    v = pts[m] - pts[n]
                    d = float(np.linalg.norm(v))
                    if d == 0 or d > max_gap_px:
                        continue
                    u = v / d
                    if dirs[n] @ u >= cos_tol and dirs[m] @ (-u) >= cos_tol:
                        candidates.append((d, n, m))
    used = set()
    for d, n, m in sorted(candidates):
        if n in used or m in used:
            continue
        g.add_edge(n, m, [g.pos[n], g.pos[m]], gap=True)
        used.update((n, m))
    merge_degree2(g)


def drop_short_components(g: RoadGraph, min_len_px: float):
    seen = set()
    for start in list(g.pos):
        if start in seen or start not in g.pos:
            continue
        comp_nodes, comp_edges, stack = {start}, set(), [start]
        while stack:
            n = stack.pop()
            for e in g.adj[n]:
                comp_edges.add(e)
                o = g.other(e, n)
                if o not in comp_nodes:
                    comp_nodes.add(o)
                    stack.append(o)
        seen |= comp_nodes
        if sum(_path_length(g.edges[e]["path"]) for e in comp_edges) < min_len_px:
            for e in comp_edges:
                g.remove_edge(e)
    g.drop_isolated_nodes()


def road_graph(road_mask: np.ndarray, res: float, *, spur_m=10.0, gap_m=15.0, gap_angle_deg=35.0,
               min_length_m=20.0) -> tuple[RoadGraph, np.ndarray]:
    dist = edge_distance(road_mask)
    g = build_graph(thin(road_mask))
    merge_degree2(g)
    prune_spurs(g, spur_m / res)
    bridge_gaps(g, gap_m / res, gap_angle_deg, look_px=max(3.0, 5.0 / res))
    prune_spurs(g, spur_m / res, rounds=1)
    drop_short_components(g, min_length_m / res)
    return g, dist

def smooth_path(path, window_px: int):
    pts = np.asarray(path, dtype=np.float64)
    n = len(pts)
    if window_px < 3 or n < 4:
        return [tuple(p) for p in pts]
    half = window_px // 2
    closed = np.allclose(pts[0], pts[-1])
    if closed:
        ring = pts[:-1]
        ext = np.concatenate([ring[-half:], ring, ring[:half]])
        kernel = np.ones(2 * half + 1) / (2 * half + 1)
        sm = np.stack([np.convolve(ext[:, i], kernel, mode="valid") for i in range(2)], axis=1)
        return [tuple(p) for p in np.vstack([sm, sm[:1]])]
    out = pts.copy()
    csum = np.vstack([np.zeros((1, 2)), np.cumsum(pts, axis=0)])
    for i in range(1, n - 1):
        h = min(half, i, n - 1 - i)
        out[i] = (csum[i + h + 1] - csum[i - h]) / (2 * h + 1)
    return [tuple(p) for p in out]


def _to_world(transform, path):
    return [transform * (c + 0.5, r + 0.5) for r, c in path]


def road_centerlines(road_mask, transform, res, *, simplify_m=1.0, smooth_m=3.0, spur_m=10.0, gap_m=15.0,
                     gap_angle_deg=35.0, min_length_m=20.0) -> list[dict]:
    from shapely.geometry import LineString

    g, dist = road_graph(road_mask, res, spur_m=spur_m, gap_m=gap_m,
                         gap_angle_deg=gap_angle_deg, min_length_m=min_length_m)
    features = []
    h, w = dist.shape
    for e, edge in g.edges.items():
        path = edge["path"]
        if len(path) < 2:
            continue
        samples = [dist[min(h - 1, max(0, int(round(r)))), min(w - 1, max(0, int(round(c))))] for r, c in path]
        samples = [s for s in samples if s > 0]
        width = (2 * float(np.median(samples)) - 0.5) * res if samples else float("nan")
        window = int(round(smooth_m / res)) | 1 if smooth_m > 0 else 0
        line = LineString(_to_world(transform, smooth_path(path, window)))
        if simplify_m > 0:
            line = line.simplify(simplify_m, preserve_topology=False)
        if line.is_empty or line.length == 0:
            continue
        features.append({"geometry": line, "class": "road", "width_m": round(width, 2),
                         "length_m": float(line.length), "bridged_gap": bool(edge["gap"])})
    return features


def area_polygons(classes, valid, transform, res, *, min_area_m2=200.0, simplify_m=1.0,
                  absorb_roads=True, smooth_m=3.0, upsample=2, max_upsampled_px=150_000_000) -> list[dict]:
    import shapely
    from affine import Affine
    from rasterio.features import shapes, sieve
    from shapely.geometry import shape

    areas = fill_class(classes, ROAD) if absorb_roads else np.where(classes == ROAD, BACKGROUND, classes)
    areas = areas.astype(np.uint8)
    min_px = max(1, int(round(min_area_m2 / (res * res))))
    if min_px > 1:
        areas = sieve(areas, size=min_px, mask=valid, connectivity=4)
    areas[~valid] = NODATA

    if smooth_m > 0:
        if areas.size * upsample * upsample > max_upsampled_px:
            upsample = 1
        areas, valid = smooth_classes(areas, valid, smooth_m / res, upsample)
        transform = transform * Affine.scale(1 / upsample)
        res = res / upsample
        min_px = max(1, int(round(min_area_m2 / (res * res))))
        if min_px > 1:
            areas = sieve(areas, size=min_px, mask=valid, connectivity=4)
        areas[~valid] = NODATA

    geoms, values = [], []
    for geom, value in shapes(areas, mask=valid, connectivity=4, transform=transform):
        geoms.append(shape(geom))
        values.append(int(value))
    geoms = np.array(geoms, dtype=object)
    values = np.array(values)
    if simplify_m > 0 and len(geoms):
        try:
            geoms = shapely.coverage_simplify(geoms, tolerance=simplify_m, simplify_boundary=False)
        except Exception:
            geoms = shapely.simplify(geoms, simplify_m, preserve_topology=True)
        geoms = shapely.make_valid(geoms)

    features = []
    for geom, value in zip(geoms, values):
        if value not in AREA_CLASSES or geom.is_empty:
            continue
        parts = getattr(geom, "geoms", [geom])
        for part in parts:
            if part.geom_type != "Polygon" or part.area < min_area_m2:
                continue
            features.append({"geometry": part, "class": AREA_CLASSES[value],
                             "area_m2": float(part.area), "perimeter_m": float(part.length)})
    return features


def _polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygons(g)]
    return []


def road_bands(roads, *, margin_m=0.0, default_width_m=3.0):
    bands = []
    for r in roads:
        width = r.get("width_m", float("nan"))
        width = width if np.isfinite(width) and width > 0 else default_width_m
        bands.append(r["geometry"].buffer(width / 2 + margin_m, cap_style="round", join_style="round"))
    return bands


def subtract_roads(features, roads, *, margin_m=0.0, default_width_m=3.0, min_area_m2=200.0):
    import shapely
    from shapely import STRtree
    from shapely.validation import make_valid

    if not roads or not features:
        return features
    bands = road_bands(roads, margin_m=margin_m, default_width_m=default_width_m)
    tree = STRtree(bands)
    out = []
    for f in features:
        geom = f["geometry"]
        hits = tree.query(geom, predicate="intersects")
        if len(hits):
            geom = geom.difference(shapely.union_all([bands[i] for i in hits]))
            if not geom.is_valid:
                geom = make_valid(geom)
        for part in _polygons(geom):
            if part.area < min_area_m2:
                continue
            out.append(dict(f, geometry=part, area_m2=float(part.area), perimeter_m=float(part.length),
                            roads_cut=bool(len(hits))))
    return out


def vectorize_landcover(classes, valid, transform, res, *, min_area_m2=200.0, simplify_m=1.0,
                        absorb_roads=True, area_smooth_m=3.0, area_upsample=2, road_min_area_m2=50.0,
                        cut_roads_from=("forest",), road_cut_margin_m=0.0,
                        **road_options) -> dict[str, list[dict]]:
    from rasterio.features import sieve

    classes = classes.copy()
    classes[~valid] = NODATA
    areas = area_polygons(classes, valid, transform, res, min_area_m2=min_area_m2,
                          simplify_m=simplify_m, absorb_roads=absorb_roads,
                          smooth_m=area_smooth_m, upsample=area_upsample)
    road_mask = classes == ROAD
    min_px = max(1, int(round(road_min_area_m2 / (res * res))))
    if min_px > 1:  # drop road speckle before thinning
        road_mask = sieve(road_mask.astype(np.uint8), size=min_px, connectivity=8).astype(bool) & road_mask
    roads = road_centerlines(road_mask, transform, res, simplify_m=simplify_m, **road_options)
    out = {name: [f for f in areas if f["class"] == name] for name in AREA_CLASSES.values()}
    for name in cut_roads_from:
        out[name] = subtract_roads(out[name], roads, margin_m=road_cut_margin_m, min_area_m2=min_area_m2)
    out["road"] = roads
    return out
