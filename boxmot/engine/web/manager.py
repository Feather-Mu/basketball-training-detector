"""Single-GPU job lifecycle, persisted metadata, and subprocess isolation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from boxmot.engine.web.models import JobRequest


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Atomically replace a JSON file read by the polling API."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


class JobManager:
    """Run at most one model worker, retaining completed jobs on disk."""

    def __init__(self, workspace: Path, storage: Path) -> None:
        self.workspace = workspace.resolve()
        self.storage = storage.resolve()
        self.storage.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.process: subprocess.Popen | None = None
        self.active: str | None = None
        for path in self.storage.glob("*/job.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["status"] in {"running", "cancelling"}:
                record.update(status="interrupted", error="服务已重启，请重新运行。")
                write_json(path, record)

    def source_path(self, value: str) -> Path:
        """Resolve source files within the configured workspace or upload root."""
        path = Path(value).expanduser()
        path = (self.workspace / path).resolve() if not path.is_absolute() else path.resolve()
        if not (path.is_relative_to(self.workspace) or path.is_relative_to(self.storage / "uploads")):
            raise ValueError("视频路径必须位于工作目录内；也可以上传视频。")
        if not path.is_file():
            raise ValueError("视频文件不存在。")
        return path

    def job_dir(self, job_id: str) -> Path:
        """Resolve an opaque job ID without accepting filesystem paths."""
        if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
            raise FileNotFoundError("任务不存在。")
        path = self.storage / job_id
        if not (path / "job.json").is_file():
            raise FileNotFoundError("任务不存在。")
        return path

    def read(self, job_id: str) -> dict[str, Any]:
        """Read persisted state and the worker's latest progress/log tail."""
        path = self.job_dir(job_id)
        record = json.loads((path / "job.json").read_text(encoding="utf-8"))
        progress = path / "progress.json"
        record["progress"] = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else {}
        log = path / "worker.log"
        if log.exists():
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 12000))
                record["log"] = handle.read().decode("utf-8", errors="replace")
        record["files"] = [p.name for p in sorted((path / "results").glob("*")) if p.is_file()]
        record["preview"] = (path / "preview.jpg").exists()
        summary = path / "results" / "court_summary.json"
        record["court"] = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None
        return record

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return recent job metadata without loading model runtimes."""
        paths = sorted(self.storage.glob("*/job.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [json.loads(p.read_text(encoding="utf-8")) for p in paths[:40]]

    def start(self, request: JobRequest, *, reuse_job: str | None = None) -> dict[str, Any]:
        """Persist a configuration, spawn its worker, and monitor completion."""
        source = self.source_path(request.source)
        if request.court is not None and self.source_path(request.court.source) != source:
            raise ValueError("球场标定与当前视频不一致，请重新加载视频帧并标定。")
        reuse_path = self.job_dir(reuse_job) if reuse_job is not None else None
        with self.lock:
            if self.active is not None:
                raise RuntimeError("已有任务正在运行，请等待完成或停止后重试。")
            job_id = uuid.uuid4().hex
            path = self.storage / job_id
            path.mkdir()
            (path / "results").mkdir()
            config = request.model_dump()
            config["source"] = str(source)
            for key in ("detector", "pose_weights", "reid_weights", "smpl_model"):
                if config[key] and (self.workspace / config[key]).is_file():
                    config[key] = str((self.workspace / config[key]).resolve())
            write_json(path / "config.json", config)
            record = {"id": job_id, "status": "running", "created": time.time(),
                      "mode": request.mode, "pose_model": request.pose_model, "source": source.name}
            if reuse_job is not None:
                record["reuse_job"] = reuse_job
            write_json(path / "job.json", record)
            package_root = str(Path(__file__).resolve().parents[3])
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1",
                       PYTHONPATH=os.pathsep.join(filter(None, (package_root, os.environ.get("PYTHONPATH")))))
            try:
                with (path / "worker.log").open("wb") as log:
                    command = [sys.executable, "-m", "boxmot.engine.web.worker", str(path)]
                    if reuse_path is not None:
                        command.append(str(reuse_path))
                    process = subprocess.Popen(
                        command,
                        cwd=self.workspace, env=env, stdout=log, stderr=subprocess.STDOUT,
                    )
            except OSError as exc:
                record.update(status="failed", error=str(exc))
                write_json(path / "job.json", record)
                raise
            self.process, self.active = process, job_id
            threading.Thread(target=self._watch, args=(job_id, process), daemon=True).start()
            return self.read(job_id)

    def _watch(self, job_id: str, process: subprocess.Popen) -> None:
        """Reap the worker and persist its final state."""
        code = process.wait()
        with self.lock:
            path = self.job_dir(job_id)
            record = json.loads((path / "job.json").read_text(encoding="utf-8"))
            cancelled = record["status"] == "cancelling"
            record.update(status="cancelled" if cancelled else ("completed" if code == 0 else "failed"),
                          finished=time.time(), returncode=code)
            if code and not cancelled:
                record["error"] = "推理失败，请查看运行日志。"
            write_json(path / "job.json", record)
            self.process, self.active = None, None

    def cancel(self, job_id: str) -> dict[str, Any]:
        """Terminate a running worker; the watcher records final cancellation."""
        with self.lock:
            path = self.job_dir(job_id)
            if self.active == job_id and self.process is not None:
                record = json.loads((path / "job.json").read_text(encoding="utf-8"))
                record["status"] = "cancelling"
                write_json(path / "job.json", record)
                self.process.terminate()
            return self.read(job_id)

    def close(self) -> None:
        """Release the owned GPU worker on server shutdown."""
        if self.active:
            self.cancel(self.active)
        process = self.process
        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
