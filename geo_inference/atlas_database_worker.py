from __future__ import annotations

import gc
import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import rasterio
import torch
from dotenv import load_dotenv
from minio import Minio
from psycopg.types.json import Jsonb

from .atlas_pipeline import process_project_atlas
from .model import load_model, resolve_device
from .pipeline import lonlat_box

load_dotenv()
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("geo-inference-atlas-worker")


def env_required(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes"}


def env_float(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def env_int(name: str, default: str) -> int:
    return int(os.getenv(name, default))


DATABASE_URL = env_required("DATABASE_URL", "postgresql://app:app@localhost:5432/app")
MINIO_ENDPOINT = env_required("MINIO_ENDPOINT", "localhost.floci.io:4566")
MINIO_ACCESS_KEY = env_required("MINIO_ACCESS_KEY", "test")
MINIO_SECRET_KEY = env_required("MINIO_SECRET_KEY", "test")
MINIO_BUCKET = os.getenv("MINIO_SOURCE_BUCKET", "features")
MINIO_SECURE = env_flag("MINIO_SECURE")
MODEL_DIR = Path(env_required("MODEL_DIR"))
LANDCOVER_MODEL_DIR = Path(os.environ["LANDCOVER_MODEL_DIR"]) if os.getenv("LANDCOVER_MODEL_DIR") else None
LANDCOVER_ROWS_PER_INSERT = max(1, env_int("LANDCOVER_ROWS_PER_INSERT", "1000"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "results/project-atlas-worker")).expanduser()
DEVICE_SETTING = os.getenv("DEVICE_SETTING", "auto")
POLL_SECONDS = max(1.0, env_float("JOB_POLL_SECONDS", "3"))
STALE_JOB_MINUTES = max(1, env_int("ATLAS_STALE_JOB_MINUTES", "30"))
MODEL_IDLE_TIMEOUT = max(0.0, env_float("MODEL_IDLE_TIMEOUT", "120"))


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "item"


def make_model_options(output_dir: Path) -> SimpleNamespace:
    return SimpleNamespace(
        output=output_dir,
        threshold=env_float("MODEL_THRESHOLD", "0.5"),
        tile_size=env_int("MODEL_TILE_SIZE", "512"),
        overlap=env_int("MODEL_OVERLAP", "64"),
        batch_size=env_int("MODEL_BATCH_SIZE", "4"),
        min_area_m2=env_float("MODEL_MIN_AREA_M2", "4.0"),
        hole_area_m2=env_float("MODEL_HOLE_AREA_M2", "1.0"),
        simplify_m=env_float("MODEL_SIMPLIFY_M", "0.05"),
        geometry_mode=os.getenv("GEOMETRY_MODE", "rectangles"),
        max_rectangle_waste=env_float("MODEL_MAX_RECTANGLE_WASTE", "0.18"),
        max_rectangle_parts=env_int("MODEL_MAX_RECTANGLE_PARTS", "8"),
        large_building_area_m2=env_float("MODEL_LARGE_BUILDING_AREA_M2", "2500"),
        rectangle_parts_per_doubling=env_int("MODEL_RECTANGLE_PARTS_PER_DOUBLING", "2"),
        max_rectangle_parts_limit=env_int("MODEL_MAX_RECTANGLE_PARTS_LIMIT", "16"),
        edge_margin_m=env_float("MODEL_EDGE_MARGIN_M", "30"),
        min_rectangle_area_m2=env_float("MODEL_MIN_RECTANGLE_AREA_M2", "2.0"),
        rectangle_snap_distance=env_float("MODEL_RECTANGLE_SNAP_DISTANCE", "0.5"),
        rectangle_snap_angle_deg=env_float("MODEL_RECTANGLE_SNAP_ANGLE_DEG", "8.0"),
        rectangle_gap_close_distance=env_float("MODEL_RECTANGLE_GAP_CLOSE_DISTANCE", "0.5"),
        orthogonalize=env_flag("MODEL_ORTHOGONALIZE"),
        orthogonal_angle_deg=env_float("MODEL_ORTHOGONAL_ANGLE_DEG", "10.0"),
        save_probability=env_flag("MODEL_SAVE_PROBABILITY"),
        save_mask=env_flag("MODEL_SAVE_MASK"),
        training_resolution_m=env_float("MODEL_TRAINING_RESOLUTION_M", "0.10"),
        road_cut_buildings=env_flag("BUILDING_ROAD_CUT", "true"),
        building_road_cut_margin_m=env_float("BUILDING_ROAD_CUT_MARGIN_M", "0"),
    )


def make_landcover_options() -> dict[str, Any]:
    road_cut = os.getenv("LANDCOVER_ROAD_CUT", "forest").strip().lower()
    return {
        "tile_size": env_int("LANDCOVER_TILE_SIZE", "512"),
        "overlap": env_int("LANDCOVER_OVERLAP", "128"),
        "batch_size": env_int("LANDCOVER_BATCH_SIZE", "8"),
        "min_area_m2": env_float("LANDCOVER_MIN_AREA_M2", "200"),
        "simplify_m": env_float("LANDCOVER_SIMPLIFY_M", "1.0"),
        "absorb_roads": not env_flag("LANDCOVER_KEEP_ROAD_GAPS"),
        "area_smooth_m": env_float("LANDCOVER_AREA_SMOOTH_M", "3.0"),
        "area_upsample": env_int("LANDCOVER_AREA_UPSAMPLE", "2"),
        "smooth_m": env_float("LANDCOVER_ROAD_SMOOTH_M", "3.0"),
        "spur_m": env_float("LANDCOVER_SPUR_M", "10"),
        "gap_m": env_float("LANDCOVER_GAP_M", "15"),
        "min_length_m": env_float("LANDCOVER_MIN_ROAD_LENGTH_M", "20"),
        "cut_roads_from": () if road_cut in ("", "none") else tuple(road_cut.split("+")),
        "road_cut_margin_m": env_float("LANDCOVER_ROAD_CUT_MARGIN_M", "0"),
    }


def fetch_project_area(project_id: str):
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            """SELECT ST_X(top_left), ST_Y(top_left),
                      ST_X(bottom_right), ST_Y(bottom_right)
                 FROM public.projects WHERE id = %s""",
            (project_id,),
        ).fetchone()
    if row is None:
        raise ValueError(f"Project {project_id!r} does not exist")
    left, top, right, bottom = (float(v) for v in row)
    return lonlat_box(left, bottom, right, top)


def claim_project(project_id: str) -> dict[str, Any] | None:
    with psycopg.connect(DATABASE_URL) as conn, conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (project_id,))
        features = conn.execute(
            """SELECT pf.feature_id, f.object_name, f.downloaded_at
                 FROM geoportal.project_features pf
                 LEFT JOIN geoportal.features f ON f.id = pf.feature_id
                WHERE pf.project_id = %s
                ORDER BY pf.feature_id""",
            (project_id,),
        ).fetchall()
        jobs = conn.execute(
            """SELECT j.id, j.feature_id, j.status
                 FROM geoportal.recognition_jobs j
                WHERE j.project_id = %s
                ORDER BY j.created_at, j.id
                FOR UPDATE OF j""",
            (project_id,),
        ).fetchall()
        if not features:
            return None
        feature_ids = [str(row[0]) for row in features]
        if len(set(feature_ids)) != len(feature_ids):
            raise RuntimeError(f"Project {project_id} has duplicate project_features rows; refusing atlas run")
        if len(jobs) != len(features) or {str(row[1]) for row in jobs} != set(feature_ids):
            return None
        if any(row[1] is None or row[2] is None for row in features):
            return None
        active = conn.execute(
            """SELECT EXISTS (
                 SELECT 1 FROM geoportal.recognition_jobs
                  WHERE project_id = %s
                    AND status = '1_STARTED'
                    AND started_at >= NOW() - (%s * INTERVAL '1 minute')
               )""",
            (project_id, STALE_JOB_MINUTES),
        ).fetchone()[0]
        if active or all(row[2] in ("2_FINISHED", "3_FAILED") for row in jobs):
            return None
        conn.execute(
            """UPDATE geoportal.recognition_jobs
                  SET status = '1_STARTED', started_at = NOW(), finished_at = NULL, error = NULL
                WHERE project_id = %s""",
            (project_id,),
        )
        job_ids = [str(row[0]) for row in jobs]
        return {
            "project_id": project_id,
            "canonical_job_id": job_ids[0],
            "canonical_feature_id": str(jobs[0][1]),
            "job_ids": job_ids,
            "tiles": [{"feature_id": str(row[0]), "object_name": row[1]} for row in features],
        }


def claim_next_project() -> dict[str, Any] | None:
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT DISTINCT project_id FROM geoportal.project_features ORDER BY project_id"
        ).fetchall()
    for (project_id,) in rows:
        claimed = claim_project(str(project_id))
        if claimed is not None:
            return claimed
    return None


def _present(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [f for f in features if f.get("geometry") is not None and not f["geometry"].is_empty]


def geometry_coordinates(features: list[dict[str, Any]]) -> list[Any]:
    return [f["geometry"].__geo_interface__["coordinates"] for f in _present(features)]


def typed_bounds(kind: str, features: list[dict[str, Any]]) -> dict[str, Any]:
    present = _present(features)
    bounds: dict[str, Any] = {"type": kind,
                              "coordinates": [f["geometry"].__geo_interface__["coordinates"] for f in present]}
    if kind == "road":
        bounds["width_m"] = [
            round(float(f["width_m"]), 2) if f.get("width_m") is not None and f["width_m"] == f["width_m"] else None
            for f in present
        ]
    return bounds


class ProjectDetectionStream:
    def __init__(self, project_id: str, job_ids: list[str], canonical_job_id: str):
        self.project_id = project_id
        self.job_ids = job_ids
        self.canonical_job_id = canonical_job_id
        self.inserted_ids: list[Any] = []
        self.count = 0
        self.counts: dict[str, int] = {}
        self.finished = False
        self.conn = psycopg.connect(DATABASE_URL, autocommit=True)

    def __enter__(self):
        return self

    def add(self, features: list[dict[str, Any]], kind: str = "building") -> None:
        bounds = typed_bounds(kind, features)
        if not bounds["coordinates"]:
            return
        row = self.conn.execute(
            "INSERT INTO geoportal.detections (recognition_job_id, bounds) VALUES (%s, %s) RETURNING id",
            (self.canonical_job_id, Jsonb(bounds)),
        ).fetchone()
        self.inserted_ids.append(row[0])
        n = len(bounds["coordinates"])
        self.count += n
        self.counts[kind] = self.counts.get(kind, 0) + n
        log.info(
            "Project %s: streamed %d %s detections (total %d) to canonical job %s",
            self.project_id, n, kind, self.count, self.canonical_job_id,
        )

    def add_landcover(self, kind: str, features: list[dict[str, Any]]) -> None:
        for start in range(0, len(features), LANDCOVER_ROWS_PER_INSERT):
            self.add(features[start:start + LANDCOVER_ROWS_PER_INSERT], kind)

    def finish(self) -> None:
        with self.conn.transaction():
            self.conn.execute(
                """DELETE FROM geoportal.detections
                    WHERE recognition_job_id = ANY(%s) AND NOT (id = ANY(%s))""",
                (self.job_ids, self.inserted_ids),
            )
            self.conn.execute(
                """UPDATE geoportal.recognition_jobs
                      SET status = '2_FINISHED', finished_at = NOW(), error = NULL
                    WHERE project_id = %s""",
                (self.project_id,),
            )
        self.finished = True

    def __exit__(self, exc_type, exc, tb):
        try:
            if not self.finished and self.inserted_ids:
                self.conn.execute("DELETE FROM geoportal.detections WHERE id = ANY(%s)", (self.inserted_ids,))
        except Exception:
            log.exception("Could not remove partial atlas detections for %s", self.project_id)
        finally:
            self.conn.close()


def mark_project_failed(project_id: str, message: str) -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            """UPDATE geoportal.recognition_jobs
                  SET status = '3_FAILED', finished_at = NOW(), error = %s
                WHERE project_id = %s""",
            (message[:4000], project_id),
        )


def process_project(project: dict[str, Any], model, processor, device, minio: Minio, landcover=None) -> None:
    project_id = project["project_id"]
    tiles = project["tiles"]
    project_area = fetch_project_area(project_id)
    output_dir = RESULTS_DIR / f"project_{safe_name(project_id)}"
    output_dir.mkdir(parents=True, exist_ok=True)
    atlas_path = output_dir / "project_atlas.tif"
    with tempfile.TemporaryDirectory(prefix="project-atlas-tiles-") as temp_dir:
        paths = {}
        for index, tile in enumerate(tiles, start=1):
            object_name = tile["object_name"]
            if not object_name:
                raise ValueError(f"Feature {tile['feature_id']} has no object_name")
            log.info("Project %s: downloading tile %d/%d: %s", project_id, index, len(tiles), object_name)
            path = Path(temp_dir) / f"{index:05d}_{Path(object_name).name}"
            minio.fget_object(MINIO_BUCKET, object_name, str(path))
            paths[tile["feature_id"]] = path
        canonical_path = paths[project["canonical_feature_id"]]
        with rasterio.open(canonical_path) as canonical_source:
            storage_crs = canonical_source.crs
        if storage_crs is None:
            raise ValueError(f"Canonical source tile {canonical_path.name} has no CRS")
        log.info("Project %s: all %d source tiles downloaded; building atlas", project_id, len(paths))
        with ProjectDetectionStream(project_id, project["job_ids"], project["canonical_job_id"]) as stream:
            features, _, atlas_info, landcover_layers = process_project_atlas(
                list(paths.values()), project_area, model, processor, make_model_options(output_dir),
                device, atlas_path, on_detections=stream.add, storage_crs=storage_crs,
                landcover=landcover, landcover_options=make_landcover_options() if landcover else None,
                on_landcover=stream.add_landcover,
            )
            json_path = output_dir / "detections.json"
            temporary_json = json_path.with_suffix(".json.tmp")
            rows = [typed_bounds("building", features)]
            rows += [typed_bounds(kind, feats) for kind, feats in landcover_layers.items()]
            temporary_json.write_text(
                json.dumps([r for r in rows if r["coordinates"]], ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            temporary_json.replace(json_path)
            stream.finish()
        counts = dict(stream.counts)
    log.info(
        "Project %s complete: %d tiles, detections %s; canonical job=%s; atlas=%s (%dx%d, %.4fm)",
        project_id, len(paths), counts or {"building": 0}, project["canonical_job_id"],
        atlas_path, atlas_info["width"], atlas_info["height"], atlas_info["resolution_m"],
    )


def load_models(state: dict[str, Any], device) -> None:
    state["model"], state["processor"] = load_model(MODEL_DIR, device)
    if LANDCOVER_MODEL_DIR is not None:
        from .landcover import load_landcover_model

        state["landcover"] = load_landcover_model(LANDCOVER_MODEL_DIR, device)
        log.info("Land-cover model loaded from %s (%.2f m/px)", LANDCOVER_MODEL_DIR, state["landcover"].resolution_m)
    state["device"] = device


def release_model(state: dict[str, Any]) -> None:
    state.update(model=None, processor=None, landcover=None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    minio = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_KEY, secure=MINIO_SECURE)
    if not minio.bucket_exists(MINIO_BUCKET):
        raise RuntimeError(f"Source bucket {MINIO_BUCKET!r} does not exist")
    with psycopg.connect(DATABASE_URL) as conn:
        tables = conn.execute(
            """SELECT to_regclass('geoportal.project_features'),
                      to_regclass('geoportal.recognition_jobs'),
                      to_regclass('geoportal.detections'),
                      to_regclass('geoportal.features')"""
        ).fetchone()
    if not all(tables):
        raise RuntimeError("Required geoportal project/job/feature tables are missing")
    preferred_device = resolve_device(DEVICE_SETTING)
    state = {"model": None, "processor": None, "landcover": None, "device": preferred_device}
    if LANDCOVER_MODEL_DIR is None:
        log.info("LANDCOVER_MODEL_DIR not set: detecting buildings only")
    elif not (LANDCOVER_MODEL_DIR / "config.json").exists():
        raise RuntimeError(f"LANDCOVER_MODEL_DIR {LANDCOVER_MODEL_DIR} has no config.json; use the saved best_model directory")
    log.info(
        "Project-atlas worker polling every %.1fs; it waits for every project tile "
        "to have downloaded_at and exactly one recognition job",
        POLL_SECONDS,
    )
    idle_since = None
    while True:
        try:
            project = claim_next_project()
            if project is None:
                if state["model"] is not None:
                    idle_since = idle_since or time.monotonic()
                    if time.monotonic() - idle_since >= MODEL_IDLE_TIMEOUT:
                        log.info("No projects for %.0fs; unloading model", MODEL_IDLE_TIMEOUT)
                        release_model(state)
                        idle_since = None
                time.sleep(POLL_SECONDS)
                continue
            idle_since = None
            project_id = project["project_id"]
            log.info(
                "Claimed whole project %s: %d jobs/tiles; detections will be stored under job %s",
                project_id, len(project["job_ids"]), project["canonical_job_id"],
            )
            try:
                if state["model"] is None:
                    load_models(state, preferred_device)
                try:
                    process_project(project, state["model"], state["processor"], state["device"], minio,
                                    landcover=state["landcover"])
                except torch.cuda.OutOfMemoryError:
                    if state["device"].type != "cuda":
                        raise
                    log.warning("CUDA OOM for project %s; retrying complete atlas on CPU", project_id)
                    release_model(state)
                    cpu = torch.device("cpu")
                    load_models(state, cpu)
                    process_project(project, state["model"], state["processor"], cpu, minio,
                                    landcover=state["landcover"])
            except Exception as exc:
                log.exception("Project atlas processing failed for %s", project_id)
                mark_project_failed(project_id, f"{type(exc).__name__}: {exc}")
        except KeyboardInterrupt:
            log.info("Stopping project-atlas worker")
            release_model(state)
            break
        except Exception:
            log.exception("Atlas worker polling failed; retrying in %.1fs", POLL_SECONDS)
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
