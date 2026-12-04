"""Metric player positions and synchronized court/original video rendering."""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from boxmot.engine.court.calibration import court_homography, project_points, reference_points
from boxmot.engine.court.config import CourtConfig
from boxmot.engine.pose.media import ProgressCallback, source_metadata


def ground_point(track: dict[str, Any]) -> tuple[np.ndarray, str, float] | None:
    """Estimate an image-plane foot anchor; this is not measured ground contact."""
    box = np.asarray(track.get("box", []), np.float64)
    if box.shape != (4,) or not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
        return None
    points = track.get("keypoints")
    if points is not None:
        points = np.asarray(points, np.float64)
        if points.ndim == 2 and len(points) >= 17 and points.shape[1] >= 3:
            ankles = points[[15, 16], :3]
            ankles = ankles[np.isfinite(ankles).all(axis=1) & (ankles[:, 2] >= .25)]
            if len(ankles) == 2:
                if abs(ankles[0, 1] - ankles[1, 1]) > .08 * (box[3] - box[1]):
                    lower = ankles[np.argmax(ankles[:, 1])]
                    return lower[:2], "lower_ankle", float(lower[2])
                return ankles[:, :2].mean(axis=0), "ankle_midpoint", float(ankles[:, 2].min())
            if len(ankles) == 1:
                return ankles[0, :2], "single_ankle", float(ankles[0, 2]) * .8
    return np.array([(box[0] + box[2]) / 2, box[3]]), "box_bottom", min(.35, float(track.get("score", .35)))


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Match the person pipeline's stable track colors."""
    bgr = cv2.cvtColor(np.uint8([[[track_id * 37 % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in bgr)


def draw_court(config: CourtConfig, height: int) -> tuple[np.ndarray, Any]:
    """Draw a metric half-court, with baseline at the top of the diagram."""
    width = int(height * config.width / config.length) + 60
    width += width % 2
    canvas = np.full((height, width, 3), (40, 58, 49), np.uint8)
    margin, top = 38, 70
    scale = min((width - 2 * margin) / config.width, (height - top - 50) / config.length)
    left = (width - config.width * scale) / 2

    def pixel(xy):
        return int(left + xy[0] * scale), int(top + xy[1] * scale)

    def path(points, closed=False, thickness=2):
        pts = np.array([pixel(point) for point in points], np.int32)
        cv2.polylines(canvas, [pts], closed, (215, 228, 217), thickness, cv2.LINE_AA)

    w, depth = config.width, config.length
    path([[0, 0], [w, 0], [w, depth], [0, depth]], True)
    path([[w / 2 - 2.45, 0], [w / 2 - 2.45, 5.8], [w / 2 + 2.45, 5.8], [w / 2 + 2.45, 0]])
    for center, radius, angles in (((w / 2, 5.8), 1.8, np.linspace(0, 2 * np.pi, 100)),
                                   ((w / 2, depth), 1.8, np.linspace(np.pi, 2 * np.pi, 70)),
                                   ((w / 2, 1.575), 1.25, np.linspace(0, np.pi, 60))):
        path([[center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)] for a in angles])
    horizontal = min(w / 2 - .9, 6.6)
    angle = np.arccos(np.clip(horizontal / 6.75, 0, 1))
    arc_y = 1.575 + 6.75 * np.sin(angle)
    path([[w / 2 - horizontal, 0], [w / 2 - horizontal, arc_y]])
    path([[w / 2 + horizontal, 0], [w / 2 + horizontal, arc_y]])
    path([[w / 2 + 6.75 * np.cos(a), 1.575 + 6.75 * np.sin(a)] for a in np.linspace(angle, np.pi - angle, 120)])
    path([[w / 2 - .9, 1.2], [w / 2 + .9, 1.2]], thickness=3)
    cv2.circle(canvas, pixel((w / 2, 1.575)), max(2, int(.225 * scale)), (60, 165, 250), 2)
    cv2.putText(canvas, f"COURT  {w:g} x {depth:g} m", (25, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (230, 240, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Estimated floor positions", (25, height - 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (175, 195, 180), 1)
    return canvas, pixel


def render_comparison(source: Path, tracks_path: Path, output: Path, config: CourtConfig,
                      *, annotated: Path | None = None, progress: ProgressCallback | None = None) -> Path:
    """Project cached tracks and write left court/right video without rerunning models.

    Missing/invalid measurements are never filled in. Short-gap EMA smoothing
    reduces jitter, but jumping, occlusion and an ID switch remain uncertainty.
    """
    fps, _ = source_metadata(source)
    capture = cv2.VideoCapture(str(source))
    image_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    matrix = court_homography(config, image_size)
    annotated_capture = cv2.VideoCapture(str(annotated)) if annotated and annotated.exists() else None
    if annotated_capture is not None and not annotated_capture.isOpened():
        annotated_capture.release()
        annotated_capture = None
    height = min(1080, image_size[1]) // 2 * 2
    right_width = int(image_size[0] * height / image_size[1]) // 2 * 2
    template, pixel = draw_court(config, height)
    path = output / "basketball_compare.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (template.shape[1] + right_width, height))
    if not writer.isOpened():
        capture.release()
        if annotated_capture is not None:
            annotated_capture.release()
        raise RuntimeError("无法创建篮球对比视频。")
    with tracks_path.open(encoding="utf-8") as handle:
        total = sum(1 for line in handle if line.strip())
    counts: Counter[int] = Counter()
    inside_counts: Counter[int] = Counter()
    methods: Counter[str] = Counter()
    prior: dict[int, tuple[int, np.ndarray]] = {}
    trails = defaultdict(deque)
    trail_frames = round(config.trail_seconds * fps)
    boundary = project_points(np.array([[0, 0], [config.width, 0], [config.width, config.length], [0, config.length]]), np.linalg.inv(matrix))
    finite_boundary = np.isfinite(boundary).all()
    frames = 0
    try:
        with tracks_path.open(encoding="utf-8") as tracks_file, (output / "basketball_positions.jsonl").open("w", encoding="utf-8") as positions_file:
            for line in tracks_file:
                if not line.strip():
                    continue
                record = json.loads(line)
                frame_index = int(record["frame"])
                if frame_index != frames + 1:
                    raise ValueError("轨迹帧序号必须从 1 连续递增，才能与源视频同步。")
                active_capture = annotated_capture if annotated_capture is not None else capture
                ok, frame = active_capture.read()
                if not ok:
                    raise RuntimeError(f"视频在第 {frame_index} 帧读取失败，无法与轨迹对齐。")
                if (frame.shape[1], frame.shape[0]) != image_size:
                    raise ValueError("标注视频与源视频分辨率不一致，请重新导出原始分辨率结果。")
                frames = frame_index
                canvas = template.copy()
                projected = []
                focus_found = False
                focus_inside = False
                for track in record["tracks"]:
                    track_id = int(track["id"])
                    if track_id < 0:
                        continue
                    counts[track_id] += 1
                    anchor = ground_point(track)
                    if anchor is None:
                        continue
                    point, method, confidence = anchor
                    xy = project_points([point], matrix)[0]
                    if not np.isfinite(xy).all():
                        continue
                    raw_xy = xy.copy()
                    if track_id in prior and frame_index - prior[track_id][0] <= max(1, fps * .5):
                        xy = config.smoothing * xy + (1 - config.smoothing) * prior[track_id][1]
                    prior[track_id] = (frame_index, xy.copy())
                    inside = bool(0 <= xy[0] <= config.width and 0 <= xy[1] <= config.length)
                    if inside:
                        inside_counts[track_id] += 1
                    methods[method] += 1
                    projected.append({"id": track_id, "xy": np.round(xy, 4).tolist(), "raw_xy": np.round(raw_xy, 4).tolist(),
                                      "image_point": np.round(point, 2).tolist(), "method": method,
                                      "confidence": round(confidence, 3), "inside": inside})
                    focused = config.focus_id is None or config.focus_id == track_id
                    focus_found |= config.focus_id == track_id
                    focus_inside |= config.focus_id == track_id and inside
                    color = color_for_id(track_id) if focused else (130, 145, 138)
                    if inside:
                        trail = trails[track_id]
                        if trail and frame_index - trail[-1][0] > fps * .5:
                            trail.clear()
                        trail.append((frame_index, pixel(xy)))
                        while trail and frame_index - trail[0][0] > trail_frames:
                            trail.popleft()
                        if focused and len(trail) > 1 and trail_frames:
                            cv2.polylines(canvas, [np.array([item[1] for item in trail], np.int32)], False, color, 2, cv2.LINE_AA)
                        cv2.circle(canvas, pixel(xy), 9 if focused else 5, color, -1, cv2.LINE_AA)
                        cv2.putText(canvas, str(track_id), (pixel(xy)[0] + 10, pixel(xy)[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                    x1, y1, x2, y2 = map(int, track["box"])
                    if focused or annotated_capture is None:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4 if config.focus_id == track_id else 2)
                        cv2.putText(frame, f"ID {track_id}", (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                    if annotated_capture is None and track.get("keypoints"):
                        points = np.asarray(track["keypoints"])
                        for a, b in ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
                                     (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)):
                            if max(a, b) < len(points) and min(points[a, 2], points[b, 2]) > .2:
                                cv2.line(frame, tuple(points[a, :2].astype(int)), tuple(points[b, :2].astype(int)), color, 2)
                    if focused:
                        cv2.circle(frame, tuple(np.round(point).astype(int)), 7, color, -1)
                # The court plane is projected over the original image as a visual check.
                if finite_boundary:
                    clipped = np.clip(boundary, -1e6, 1e6).astype(np.int32)
                    cv2.polylines(frame, [clipped], True, (80, 230, 220), 3, cv2.LINE_AA)
                if config.focus_id is not None:
                    label = f"ID {config.focus_id}" + (" - not visible" if not focus_found else "" if focus_inside else " - outside court")
                    cv2.putText(canvas, label, (25, 56), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 240, 230), 1)
                cv2.putText(canvas, f"{(frame_index - 1) / fps:.2f}s", (template.shape[1] - 100, 56), cv2.FONT_HERSHEY_SIMPLEX, .5, (210, 220, 210), 1)
                result = np.hstack((canvas, cv2.resize(frame, (right_width, height))))
                writer.write(result)
                positions_file.write(json.dumps({"frame": frame_index, "seconds": (frame_index - 1) / fps,
                                                  "tracks": projected}, allow_nan=False) + "\n")
                if progress:
                    progress({"stage": "court_render", "frame": frame_index, "total": total,
                              "tracks": len(projected)}, result)
    finally:
        writer.release()
        capture.release()
        if annotated_capture is not None:
            annotated_capture.release()
    if not frames:
        raise RuntimeError("轨迹文件没有可渲染的帧。")
    if config.focus_id is not None and config.focus_id not in counts:
        raise ValueError(f"轨迹中不存在 ID {config.focus_id}，请从已出现的 ID 中选择。")
    calibration = {**config.model_dump(), "homography": matrix.tolist(), "image_size": list(image_size),
                   "reference_meters": reference_points(config).tolist()}
    (output / "court_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    summary = {"ids": [{"id": key, "frames": value, "inside_frames": inside_counts[key]} for key, value in sorted(counts.items())],
               "frames": frames, "fps": fps, "focus_id": config.focus_id, "methods": dict(methods),
               "width": config.width, "length": config.length,
               "note": "地面位置为估计值；跳跃、遮挡、标定误差及 ID 切换会影响准确性。"}
    summary_path = output / "court_summary.json"
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    temporary.replace(summary_path)
    return path
