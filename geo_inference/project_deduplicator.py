from __future__ import annotations

"""
Project-wide cross-tile detection deduplication.

The current database format is preserved:
  geoportal.detections.bounds = [polygon_coordinates, polygon_coordinates, ...]

No schema migration is required. The source TIFF is used to recover each job's
CRS because the current worker does not store CRS in the detections table.

Run:
  python -m geo_inference.project_deduplicator --project-id UUID --dry-run
  python -m geo_inference.project_deduplicator --project-id UUID --apply

Assumption: each bounds item is a Polygon coordinate array, as emitted by the
current inference worker. The script aborts rather than guessing otherwise.
"""

import argparse
import logging
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from numbers import Integral

import psycopg
import rasterio
from dotenv import load_dotenv
from minio import Minio
from pyproj import CRS, Transformer
from psycopg.types.json import Jsonb
from shapely.geometry import Polygon
from shapely.ops import unary_union

try:
    # Shapely 2 API (avoids the deprecated shapely.ops.transform call).
    from shapely import transform as _shapely_transform
    _SHAPELY_2 = True
except ImportError:  # Compatibility with Shapely 1.x.
    from shapely.ops import transform as _shapely_transform
    _SHAPELY_2 = False
from shapely.strtree import STRtree

load_dotenv()
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("project-deduplicator")


def transform_geometry(geometry: Any, coordinate_transformer: Any) -> Any:
    """Transform a Shapely geometry with compatibility across Shapely 1 and 2."""
    if _SHAPELY_2:
        return _shapely_transform(
            geometry, coordinate_transformer.transform, interleaved=False
        )
    return _shapely_transform(coordinate_transformer.transform, geometry)


DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://app:app@localhost:5432/app")
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost.floci.io:4566")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "test")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "test")
MINIO_BUCKET = os.getenv("MINIO_SOURCE_BUCKET", "features")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() in {"1", "true", "yes"}
OVERLAP_THRESHOLD = float(os.getenv("PROJECT_DEDUPLICATION_IOU_THRESHOLD", "0.60"))
CONTAINMENT_THRESHOLD = float(os.getenv("PROJECT_DEDUPLICATION_CONTAINMENT_THRESHOLD", "0.85"))


def make_minio() -> Minio:
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )


def project_readiness(conn: psycopg.Connection, project_id: str) -> tuple[int, int, int, int, int, int]:
    """Return project/job counts and consistency checks, without relying on tiled_at."""
    row = conn.execute(
        """
        SELECT
            (SELECT COUNT(*)
               FROM geoportal.project_features pf
              WHERE pf.project_id = %s) AS expected_features,
            (SELECT COUNT(*)
               FROM geoportal.recognition_jobs j
              WHERE j.project_id = %s) AS total_jobs,
            (SELECT COUNT(*)
               FROM geoportal.recognition_jobs j
              WHERE j.project_id = %s AND j.status = '2_FINISHED') AS finished_jobs,
            (SELECT COUNT(*)
               FROM geoportal.recognition_jobs j
              WHERE j.project_id = %s AND j.status <> '2_FINISHED') AS unfinished_jobs,
            (SELECT COUNT(*)
               FROM (
                    SELECT pf.feature_id
                      FROM geoportal.project_features pf
                      LEFT JOIN geoportal.recognition_jobs j
                        ON j.project_id = pf.project_id
                       AND j.feature_id = pf.feature_id
                     WHERE pf.project_id = %s
                     GROUP BY pf.feature_id
                    HAVING COUNT(j.id) <> 1
                        OR COUNT(j.id) FILTER (WHERE j.status = '2_FINISHED') <> 1
               ) mismatched) AS mismatched_features,
            (SELECT COUNT(*)
               FROM geoportal.recognition_jobs j
              WHERE j.project_id = %s
                AND NOT EXISTS (
                    SELECT 1
                      FROM geoportal.project_features pf
                     WHERE pf.project_id = j.project_id
                       AND pf.feature_id = j.feature_id
                )) AS jobs_outside_project
        """,
        (project_id, project_id, project_id, project_id, project_id, project_id),
    ).fetchone()
    return tuple(int(v or 0) for v in row)


def read_job_sources(conn: psycopg.Connection, project_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT j.id::text, j.feature_id, f.object_name
          FROM geoportal.recognition_jobs j
          JOIN geoportal.features f ON f.id = j.feature_id
         WHERE j.project_id = %s
           AND j.status = '2_FINISHED'
         ORDER BY j.created_at, j.id
        """,
        (project_id,),
    ).fetchall()
    return [{"job_id": r[0], "feature_id": r[1], "object_name": r[2]} for r in rows]


def utm_crs_for_jobs(job_crs: list[CRS]) -> CRS:
    # Choose UTM zone from the centre of all source raster bounds in WGS84.
    # Rasterio CRS metadata is mandatory; no coordinates are guessed.
    from pyproj import Transformer as _Transformer

    centres = []
    for crs, bounds in job_crs:
        to_wgs = _Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = to_wgs.transform((bounds.left + bounds.right) / 2,
                                    (bounds.bottom + bounds.top) / 2)
        centres.append((lon, lat))
    lon = sum(p[0] for p in centres) / len(centres)
    lat = sum(p[1] for p in centres) / len(centres)
    zone = max(1, min(60, int((lon + 180) // 6) + 1))
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def polygon_from_coordinates(coords: Any) -> Polygon:
    if not isinstance(coords, (list, tuple)) or not coords:
        raise ValueError("Detection bounds is not a non-empty Polygon coordinate array")
    # A Polygon has rings: [exterior, hole1, ...]. A MultiPolygon has one
    # additional nesting level and is deliberately rejected rather than misread.
    if not isinstance(coords[0], (list, tuple)) or not coords[0]:
        raise ValueError("Unsupported polygon coordinate structure")
    if not isinstance(coords[0][0], (list, tuple)) or len(coords[0][0]) < 2:
        raise ValueError("Unsupported polygon coordinate structure (expected rings of XY points)")
    if not isinstance(coords[0][0][0], (int, float)):
        raise ValueError("MultiPolygon or unsupported geometry coordinates found; aborting safely")
    poly = Polygon(coords[0], coords[1:])
    if poly.is_empty:
        raise ValueError("Empty detection polygon found")
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("Could not repair invalid detection polygon")
    return poly


def coords_from_polygon(geom: Any) -> list[Any]:
    if geom.geom_type == "MultiPolygon":
        # Store each polygon component as its own existing-format item.
        return [list(poly.exterior.coords) for poly in geom.geoms]
    return [list(geom.exterior.coords)] + [list(ring.coords) for ring in geom.interiors]


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def duplicate_pair(a: Any, b: Any) -> bool:
    if not a.intersects(b):
        return False
    inter = a.intersection(b).area
    if inter <= 0:
        return False
    union = a.union(b).area
    iou = inter / union if union else 0.0
    smaller = min(a.area, b.area)
    containment = inter / smaller if smaller else 0.0
    return iou >= OVERLAP_THRESHOLD or containment >= CONTAINMENT_THRESHOLD


def load_detections(conn: psycopg.Connection, jobs: list[dict[str, Any]],
                    minio: Minio) -> tuple[list[dict[str, Any]], list[tuple[CRS, Any]]]:
    all_items: list[dict[str, Any]] = []
    crs_bounds: list[tuple[CRS, Any]] = []

    with tempfile.TemporaryDirectory(prefix="project-dedup-") as tmp:
        for job in jobs:
            if not job["object_name"]:
                raise RuntimeError(f"Feature {job['feature_id']} has no object_name")
            local = Path(tmp) / f'{job["job_id"]}.tif'
            minio.fget_object(MINIO_BUCKET, job["object_name"], str(local))
            with rasterio.open(local) as ds:
                if ds.crs is None:
                    raise RuntimeError(f"No CRS in source TIFF {job['object_name']}")
                source_crs = CRS.from_user_input(ds.crs)
                raster_bounds = ds.bounds
            crs_bounds.append((source_crs, raster_bounds))

            rows = conn.execute(
                """SELECT id::text, bounds
                     FROM geoportal.detections
                    WHERE recognition_job_id = %s
                    ORDER BY id""",
                (job["job_id"],),
            ).fetchall()
            for row_id, bounds in rows:
                if bounds is None:
                    continue
                if not isinstance(bounds, list):
                    raise RuntimeError(
                        f"Detection row {row_id} is not in current list-of-coordinate-arrays format"
                    )
                for coords in bounds:
                    geom = polygon_from_coordinates(coords)
                    all_items.append({
                        "row_id": row_id,
                        "job_id": job["job_id"],
                        "source_crs": source_crs,
                        "geometry": geom,
                    })
    return all_items, crs_bounds


def reconcile(items: list[dict[str, Any]], metric_crs: CRS) -> tuple[list[dict[str, Any]], int]:
    """Merge only mutually consistent cross-job duplicate groups.

    A candidate can join a group only if it is a duplicate of every member
    already in that group and the group contains at most one detection per job.
    This avoids transitive A-B-C merges where A and C are not duplicates.
    """
    if not items:
        return [], 0

    projected = []
    for item in items:
        tx = Transformer.from_crs(item["source_crs"], metric_crs, always_xy=True)
        projected.append(transform_geometry(item["geometry"], tx))

    uf = UnionFind(len(items))
    members: dict[int, set[int]] = {i: {i} for i in range(len(items))}
    tree = STRtree(projected)
    by_identity = {id(g): i for i, g in enumerate(projected)}
    candidate_pairs: list[tuple[float, int, int]] = []

    for i, geom in enumerate(projected):
        for candidate in tree.query(geom):
            if isinstance(candidate, Integral):  # Shapely 2 returns indices
                j = int(candidate)
            else:  # Shapely 1 returns geometry objects
                j = by_identity.get(id(candidate), -1)
            if j <= i or j < 0 or items[i]["job_id"] == items[j]["job_id"]:
                continue
            if duplicate_pair(geom, projected[j]):
                intersection = geom.intersection(projected[j]).area
                union_area = geom.union(projected[j]).area
                score = intersection / union_area if union_area else 0.0
                candidate_pairs.append((score, i, j))

    # Prefer the strongest pairings first; this makes grouping less sensitive
    # to STRtree's iteration order.
    candidate_pairs.sort(reverse=True)
    for _score, i, j in candidate_pairs:
        root_a, root_b = uf.find(i), uf.find(j)
        if root_a == root_b:
            continue
        group_a, group_b = members[root_a], members[root_b]
        jobs_a = {items[k]["job_id"] for k in group_a}
        jobs_b = {items[k]["job_id"] for k in group_b}
        if jobs_a & jobs_b:
            continue
        if not all(duplicate_pair(projected[a], projected[b])
                   for a in group_a for b in group_b):
            continue
        uf.union(root_a, root_b)
        new_root = uf.find(root_a)
        members[new_root] = group_a | group_b
        if root_a != new_root:
            members.pop(root_a, None)
        if root_b != new_root:
            members.pop(root_b, None)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(i)].append(i)

    result = []
    for indices in groups.values():
        owner_index = max(indices, key=lambda k: projected[k].area)
        owner = dict(items[owner_index])
        merged_metric = unary_union([projected[k] for k in indices])
        back = Transformer.from_crs(metric_crs, owner["source_crs"], always_xy=True)
        merged_source = transform_geometry(merged_metric, back)
        geometries = (list(merged_source.geoms)
                      if merged_source.geom_type == "MultiPolygon"
                      else [merged_source])
        for geom in geometries:
            if geom.geom_type != "Polygon" or geom.is_empty:
                raise RuntimeError(
                    f"Unexpected geometry type after duplicate merge: {geom.geom_type}"
                )
            result.append({
                "job_id": owner["job_id"],
                "row_id": owner["row_id"],
                "coordinates": coords_from_polygon(geom),
            })

    return result, len(items) - len(result)


def persist(conn: psycopg.Connection, jobs: list[dict[str, Any]],
            results: list[dict[str, Any]], dry_run: bool) -> None:
    by_job: dict[str, list[list[Any]]] = defaultdict(list)
    for item in results:
        by_job[item["job_id"]].append(item["coordinates"])

    if dry_run:
        return

    # One row per job is sufficient and keeps the existing JSONB structure.
    # Preserve an existing detection UUID where possible; delete only raw model
    # detection rows for these completed jobs. Annotation tables are untouched.
    with conn.transaction():
        for job in jobs:
            job_id = job["job_id"]
            rows = conn.execute(
                """SELECT id::text FROM geoportal.detections
                    WHERE recognition_job_id = %s ORDER BY id""",
                (job_id,),
            ).fetchall()
            coords = by_job.get(job_id, [])
            if not rows:
                if coords:
                    conn.execute(
                        """INSERT INTO geoportal.detections (recognition_job_id, bounds)
                           VALUES (%s, %s)""",
                        (job_id, Jsonb(coords)),
                    )
                continue
            keep_id = rows[0][0]
            if coords:
                conn.execute(
                    """UPDATE geoportal.detections SET bounds = %s WHERE id = %s""",
                    (Jsonb(coords), keep_id),
                )
            else:
                conn.execute("DELETE FROM geoportal.detections WHERE id = %s", (keep_id,))
            if len(rows) > 1:
                conn.execute(
                    """DELETE FROM geoportal.detections
                        WHERE recognition_job_id = %s AND id <> %s""",
                    (job_id, keep_id),
                )


def deduplicate_project(project_id: str, apply: bool = False) -> bool:
    minio = make_minio()
    with psycopg.connect(DATABASE_URL) as conn:
        # Serialize finalization attempts for this project across workers.
        lock_key = int.from_bytes(__import__("hashlib").sha256(project_id.encode()).digest()[:8],
                                  "big", signed=True)
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
        (expected, total, finished, unfinished,
         mismatched_features, jobs_outside_project) = project_readiness(conn, project_id)
        log.info(
            "Project %s jobs: expected_features=%d total_jobs=%d finished=%d "
            "unfinished=%d mismatched_features=%d jobs_outside_project=%d",
            project_id, expected, total, finished, unfinished,
            mismatched_features, jobs_outside_project,
        )
        if expected == 0:
            log.warning("Project %s has no project_features; refusing to finalize", project_id)
            return False
        if (total != expected or finished != total or unfinished != 0
                or mismatched_features != 0 or jobs_outside_project != 0):
            log.info("Project %s is not ready or its feature/job mapping is inconsistent; deduplication skipped", project_id)
            return False

        jobs = read_job_sources(conn, project_id)
        if len(jobs) != expected:
            raise RuntimeError(
                f"Project {project_id}: expected {expected} jobs but loaded {len(jobs)} finished jobs"
            )
        items, crs_bounds = load_detections(conn, jobs, minio)
        if not items:
            log.info("Project %s has no detections; nothing to deduplicate", project_id)
            return True
        metric_crs = utm_crs_for_jobs(crs_bounds)
        results, removed = reconcile(items, metric_crs)
        before = len(items)
        after = len(results)
        log.info(
            "Project %s dedup result: input=%d output=%d removed=%d metric_crs=%s apply=%s",
            project_id, before, after, removed, metric_crs.to_string(), apply,
        )
        if apply:
            persist(conn, jobs, results, dry_run=False)
            log.info("Project %s database detections updated", project_id)
        else:
            log.info("DRY RUN: database was not changed")
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-id", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Write consolidated detections to PostgreSQL")
    mode.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    args = parser.parse_args()
    deduplicate_project(args.project_id, apply=args.apply)


if __name__ == "__main__":
    main()
