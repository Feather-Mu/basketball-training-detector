"""Local workbench HTTP API and buildless frontend."""

from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from boxmot.engine.web.manager import JobManager
from boxmot.engine.web.models import JobRequest
from boxmot.engine.court.config import CourtPreviewRequest, CourtRenderRequest

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def create_app(workspace: Path | None = None, storage: Path | None = None) -> FastAPI:
    """Create a workbench bound to a local model/video workspace."""
    root = (workspace or Path.cwd()).resolve()
    manager = JobManager(root, storage or root / "runs" / "web")

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.close()

    app = FastAPI(title="BoxMOT Workbench", lifespan=lifespan)
    app.state.jobs = manager

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD"} and (
            (origin and origin.rstrip("/") != str(request.base_url).rstrip("/"))
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"detail": "Only same-origin requests are accepted."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(FileNotFoundError)
    async def missing(_: Request, exc: FileNotFoundError):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.get("/api/catalog")
    def catalog():
        from boxmot.trackers.common.manifest import _TRACKER_MANIFEST
        from boxmot.trackers.common.registry import get_tracker_definition

        trackers = []
        for name in _TRACKER_MANIFEST:
            caps = get_tracker_definition(name).capabilities
            if not (caps.requires_masks or caps.requires_detections_3d or caps.requires_camera):
                trackers.append({"name": name, "reid": caps.accepts_embeddings,
                                 "requires_reid": caps.requires_embeddings})
        model_root = root / "models"
        weights = [str(p.relative_to(root)) for p in sorted(model_root.rglob("*"))
                   if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".onnx", ".engine", ".yaml"}]
        videos = [str(p.relative_to(root)) for p in sorted((root / "videos").rglob("*"))
                  if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]
        return {"trackers": trackers, "weights": weights, "videos": videos,
                "workspace": str(root), "python": sys.executable}

    @app.post("/api/uploads", status_code=201)
    async def upload(request: Request, filename: str):
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise HTTPException(422, "请选择 MP4、MOV、AVI、MKV 或 WebM 视频。")
        upload_root = manager.storage / "uploads"
        upload_root.mkdir(exist_ok=True)
        path = upload_root / f"{uuid.uuid4().hex}{suffix}"
        size = 0
        try:
            with path.open("wb") as handle:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 2 * 1024**3:
                        raise HTTPException(413, "视频不能超过 2 GB；较大文件请使用本地路径。")
                    handle.write(chunk)
            if not size:
                raise HTTPException(422, "视频文件为空。")
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return {"source": str(path), "name": Path(filename).name, "size": size}

    @app.get("/api/jobs")
    def jobs():
        return manager.list_jobs()

    @app.post("/api/court/preview")
    def court_preview(request: CourtPreviewRequest):
        from boxmot.engine.court.calibration import preview_source

        try:
            return preview_source(manager.source_path(request.source), request.seconds, request.detect)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/jobs/{job_id}/court/render", status_code=201)
    def render_court(job_id: str, request: CourtRenderRequest):
        path = manager.job_dir(job_id)
        if manager.read(job_id)["status"] != "completed":
            raise HTTPException(409, "请等待原任务完成后再重新渲染。")
        summary = manager.read(job_id)["court"]
        if summary and request.focus_id is not None and request.focus_id not in {item["id"] for item in summary["ids"]}:
            raise HTTPException(422, "所选 ID 不存在，请从任务出现的 ID 中选择。")
        config = JobRequest.model_validate_json((path / "config.json").read_text(encoding="utf-8"))
        court = request.court or config.court
        if court is None:
            raise HTTPException(422, "此任务尚未标定球场，请先完成球场标定。")
        config.court = court.model_copy(update={"focus_id": request.focus_id})
        try:
            return manager.start(config, reuse_job=job_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/jobs", status_code=201)
    def start(request: JobRequest):
        try:
            return manager.start(request)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        return manager.read(job_id)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        return manager.cancel(job_id)

    @app.get("/api/jobs/{job_id}/preview")
    def preview(job_id: str):
        path = manager.job_dir(job_id) / "preview.jpg"
        if not path.exists():
            raise HTTPException(404, "尚无预览帧。")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{job_id}/files/{filename}")
    def artifact(job_id: str, filename: str):
        path = (manager.job_dir(job_id) / "results" / filename).resolve()
        if path.parent != (manager.job_dir(job_id) / "results").resolve() or not path.is_file():
            raise HTTPException(404, "文件不存在。")
        return FileResponse(path, filename=None if path.suffix in {".webm", ".mp4"} else filename)

    @app.get("/api/jobs/{job_id}/config")
    def configuration(job_id: str):
        return FileResponse(manager.job_dir(job_id) / "config.json", filename="config.json")

    assets = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=assets), name="static")

    @app.get("/")
    def index():
        return FileResponse(assets / "index.html")

    return app
