"""Cascade pipeline: person detector -> BoxMOT tracker/ReID -> 2D pose."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from boxmot.engine.pose.media import IMAGE_SUFFIXES, ProgressCallback, source_metadata
from boxmot.pose.detector import PersonDetector
from boxmot.pose.models import RTMPoseTopDown, ViTPoseTopDown, YOLOPose
from boxmot.pose.tracker import BoxMOTTracker
from boxmot.utils import logger as LOGGER
from boxmot.utils.devices import normalize_device


def _track_color(track_id: int) -> tuple[int, int, int]:
    """Return a stable BGR color for one track ID."""
    hue = int((track_id * 37) % 180)
    hsv = np.uint8([[[hue, 220, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _preload_nvidia_libs() -> None:
    """Preload pip-installed CUDA/cuDNN libs for ONNXRuntime's CUDA provider.

    Torch wheels put CUDA libraries under ``site-packages/nvidia/*/lib`` and do
    not add them to the dynamic loader path. ONNXRuntime loads its provider
    library with ``dlopen``, so preloading the dependencies with RTLD_GLOBAL
    lets ``onnxruntime-gpu`` find them without requiring the caller to export
    ``LD_LIBRARY_PATH``.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes
    import glob
    import site

    roots: list[Path] = []
    for directory in site.getsitepackages() if hasattr(site, "getsitepackages") else []:
        roots.append(Path(directory) / "nvidia")
    for root in roots:
        for library in sorted(glob.glob(str(root / "*" / "lib" / "*.so*"))):
            try:
                ctypes.CDLL(library, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


def _pose_device(device: str) -> str:
    """Return the ONNXRuntime device for top-down pose models.

    Falls back to CPU when onnxruntime-gpu (CUDAExecutionProvider) is not
    available, so the command works with either wheel.
    """
    if not device.startswith("cuda"):
        return "cpu"
    _preload_nvidia_libs()
    try:
        import onnxruntime as ort
    except ImportError:
        return "cpu"
    providers = ort.get_available_providers()
    return device if "CUDAExecutionProvider" in providers else "cpu"

def iter_frames(source: Path) -> Iterator[np.ndarray]:
    """Yield BGR frames from a video or an image directory."""
    if source.is_dir():
        for path in sorted(source.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                frame = cv2.imread(str(path))
                if frame is not None:
                    yield frame
        return

    capture = cv2.VideoCapture(str(source))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def run_pose_pipeline(
    source: str | Path,
    output: str | Path,
    *,
    detector: str | Path | None = None,
    pose_model: str = "yolo",
    pose_weights: str | Path | None = None,
    tracker_name: str = "botsort",
    reid_weights: str | Path | None = None,
    use_reid: bool = True,
    device: str = "cuda:0",
    image_size: int = 1280,
    confidence: float = 0.2,
    max_frames: int = 0,
    save_video: bool = False,
    box_thickness: int = 1,
    keypoint_radius: int = 2,
    progress: ProgressCallback | None = None,
) -> Path:
    """Run detector -> BoxMOT tracker/ReID -> pose and write JSON Lines tracks."""
    source_path = Path(source)
    if max_frames < 0 or image_size <= 0 or not 0 <= confidence <= 1:
        raise ValueError("Invalid max_frames, image_size, or confidence.")
    fps, total = source_metadata(source_path, max_frames)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    device = normalize_device(device)

    tracker = BoxMOTTracker(
        tracker_name=tracker_name,
        reid_weights=reid_weights,
        device=device,
        use_reid=use_reid,
    )

    if pose_model == "yolo":
        pose = YOLOPose(
            pose_weights,
            device=device,
            image_size=image_size,
            confidence=confidence,
        )
        person_detector = None
    elif pose_model in {"rtmpose", "vitpose", "none"}:
        pose_device = _pose_device(device) if pose_model != "none" else device
        if pose_device == "cpu" and device.startswith("cuda"):
            LOGGER.warning("ONNXRuntime CUDA provider unavailable; %s will run on CPU", pose_model)
        else:
            LOGGER.info("%s pose device: %s", pose_model, pose_device)
        if pose_model == "none":
            pose = None
        elif pose_model == "rtmpose":
            pose = RTMPoseTopDown(pose_weights, mode="performance", backend="onnxruntime", device=pose_device)
        else:
            pose = ViTPoseTopDown(pose_weights, backend="onnxruntime", device=pose_device)
        person_detector = PersonDetector(
            detector,
            device=device,
            image_size=image_size,
            confidence=confidence,
        )
    else:
        raise ValueError("pose_model must be 'none', 'yolo', 'rtmpose', or 'vitpose'.")

    stem = "tracks" if pose_model == "none" else "pose_tracks"
    jsonl_path = output_path / f"{stem}.jsonl"
    writer: cv2.VideoWriter | None = None
    frame_count = 0
    try:
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for bgr in iter_frames(source_path):
                if max_frames and frame_count >= max_frames:
                    break
                frame_count += 1

                if pose_model == "yolo":
                    boxes, scores, keypoints = pose(bgr)
                else:
                    boxes, scores = person_detector(bgr)
                    keypoints = None

                rows = tracker.update(boxes, scores, bgr)
                records: list[dict[str, object]] = []
                if len(rows):
                    if pose_model in {"rtmpose", "vitpose"}:
                        keypoints, _ = pose(bgr, rows[:, :4])
                    for row_idx, row in enumerate(rows):
                        track_id = int(row[4])
                        # BoxMOT track IDs are non-negative and 0 is valid;
                        # only reject explicitly invalid rows.
                        if track_id < 0:
                            continue
                        kp = None
                        if keypoints is not None:
                            if pose_model == "yolo":
                                det_idx = int(row[7])
                                if 0 <= det_idx < len(keypoints):
                                    kp = keypoints[det_idx]
                            elif row_idx < len(keypoints):
                                kp = keypoints[row_idx]
                        records.append(
                            {
                                "id": track_id,
                                "box": [float(value) for value in row[:4]],
                                "score": float(row[5]),
                                "keypoints": None
                                if kp is None
                                else np.asarray(kp, np.float32).round(3).tolist(),
                            }
                        )
                handle.write(json.dumps({"frame": frame_count, "tracks": records}) + "\n")

                if save_video or progress is not None:
                    if save_video and writer is None:
                        height, width = bgr.shape[:2]
                        writer = cv2.VideoWriter(
                            str(output_path / f"{stem}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (width, height),
                        )
                        if not writer.isOpened():
                            raise RuntimeError("Cannot create output video writer.")
                    canvas = bgr.copy()
                    for record in records:
                        # Keep the overlay light: thin boxes and small points
                        # reduce occlusion, and color is stable per track ID.
                        color = _track_color(int(record["id"]))
                        x1, y1, x2, y2 = [int(value) for value in record["box"]]
                        thickness = max(1, int(box_thickness))
                        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
                        cv2.putText(
                            canvas,
                            f"id={record['id']}",
                            (x1, max(0, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            color,
                            1,
                        )
                        if record["keypoints"]:
                            radius = max(1, int(keypoint_radius))
                            points = record["keypoints"]
                            # COCO-17 skeleton, guarded for other keypoint layouts.
                            for a, b in ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
                                         (5, 11), (6, 12), (11, 12), (11, 13),
                                         (13, 15), (12, 14), (14, 16)):
                                if max(a, b) < len(points) and min(points[a][2], points[b][2]) > 0.2:
                                    cv2.line(canvas, tuple(map(int, points[a][:2])),
                                             tuple(map(int, points[b][:2])), color, thickness)
                            for x, y, score in record["keypoints"]:
                                if score > 0.2:
                                    cv2.circle(canvas, (int(x), int(y)), radius, color, -1)
                    if writer is not None:
                        writer.write(canvas)
                    if progress is not None:
                        progress({"stage": "inference", "frame": frame_count,
                                  "total": total, "tracks": len(records)}, canvas)
    finally:
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise RuntimeError("No readable frames in source.")
    LOGGER.info("pose tracks: %s (%d frames)", jsonl_path, frame_count)
    return jsonl_path


__all__ = ("iter_frames", "run_pose_pipeline")
