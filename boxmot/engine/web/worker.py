"""Subprocess entry point dispatching the canonical person/pose pipelines."""

from __future__ import annotations

import sys
import shutil
import time
from pathlib import Path
from typing import Any

from boxmot.engine.web.manager import write_json
from boxmot.engine.web.models import JobRequest


def make_browser_video(source: Path, destination: Path) -> None:
    """Create a browser-playable VP8 preview; retain the full-size MP4 download."""
    import cv2

    capture = cv2.VideoCapture(str(source))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 1280 / max(width, height, 1))
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    try:
        if not writer.isOpened():
            raise RuntimeError("VP8 encoder unavailable; use MP4 download or frame preview.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            writer.write(cv2.resize(frame, size))
    finally:
        capture.release()
        writer.release()


def run(job_dir: Path, reuse_path: Path | None = None) -> None:
    """Execute a saved configuration and publish throttled frame previews."""
    import cv2

    request = JobRequest.model_validate_json((job_dir / "config.json").read_text(encoding="utf-8"))
    output = job_dir / "results"
    started, last_update = time.monotonic(), 0.0
    latest: dict[str, Any] = {}

    def progress(state: dict[str, Any], frame: Any) -> None:
        nonlocal last_update, latest
        state = {**latest, **state}
        latest = state
        now = time.monotonic()
        if now - last_update < 0.4 and state.get("frame") != state.get("total"):
            return
        last_update = now
        write_json(job_dir / "progress.json", {**state, "elapsed": round(now - started, 1)})
        if frame is not None:
            height, width = frame.shape[:2]
            if width > 1280:
                frame = cv2.resize(frame, (1280, max(1, int(height * 1280 / width))))
            temporary = job_dir / "preview.tmp.jpg"
            if cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_JPEG_QUALITY, 80]):
                temporary.replace(job_dir / "preview.jpg")

    progress({"stage": "loading", "frame": 0, "total": 0}, None)
    common = dict(detector=request.detector, device=request.device, image_size=request.image_size,
                  confidence=request.confidence, max_frames=request.max_frames,
                  save_video=request.save_video, progress=progress)
    if reuse_path is not None:
        if request.court is None:
            raise ValueError("重新渲染需要球场标定。")
        for name in ("pose_tracks.jsonl", "tracks.jsonl", "comotion_tracks.jsonl"):
            if (reuse_path / "results" / name).is_file():
                shutil.copyfile(reuse_path / "results" / name, output / name)
                break
        else:
            raise FileNotFoundError("原任务没有可复用的轨迹文件。")
    elif request.mode == "comotion":
        from boxmot.engine.pose.comotion import run_comotion_pipeline

        run_comotion_pipeline(request.source, output, **common, native=request.native,
                              save_mesh=request.save_mesh, smpl_model=request.smpl_model,
                              focal=request.focal, init_conf_thr=request.init_conf_thr,
                              init_match_thr=request.init_match_thr, min_match_iou=request.min_match_iou,
                              max_tracks=request.max_tracks, cleanup=request.cleanup)
    else:
        from boxmot.engine.pose.pipeline import run_pose_pipeline

        run_pose_pipeline(request.source, output, **common,
                          pose_model=request.pose_model if request.mode == "pose" else "none",
                          pose_weights=request.pose_weights, tracker_name=request.tracker,
                          reid_weights=request.reid_weights, use_reid=request.use_reid)
    if request.court is not None:
        from boxmot.engine.court.render import render_comparison

        tracks = next((output / name for name in ("pose_tracks.jsonl", "tracks.jsonl", "comotion_tracks.jsonl")
                       if (output / name).exists()), None)
        if tracks is None:
            raise FileNotFoundError("没有可映射的轨迹数据。")
        annotation_root = reuse_path / "results" if reuse_path else output
        annotated = next((annotation_root / name for name in ("pose_tracks.mp4", "tracks.mp4", "comotion_meshes.mp4")
                          if (annotation_root / name).exists()), None)
        progress({"stage": "court_render", "frame": 0, "total": 0}, None)
        render_comparison(Path(request.source), tracks, output, request.court, annotated=annotated, progress=progress)
    comparison = output / "basketball_compare.mp4"
    videos = [comparison] if comparison.exists() else list(output.glob("*.mp4"))[:1]
    for video in videos:
        progress({"stage": "encoding"}, None)
        try:
            make_browser_video(video, output / "preview.webm")
        except RuntimeError as exc:
            print(str(exc), flush=True)
            (output / "preview.webm").unlink(missing_ok=True)
    progress({"stage": "done"}, None)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)
