"""Court-plane geometry and classical boundary candidates, with human confirmation."""

from __future__ import annotations

import base64
import itertools
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from boxmot.engine.court.config import CourtConfig


def reference_points(config: CourtConfig) -> np.ndarray:
    """Return the four known ground-plane positions in meters."""
    if config.reference == "key":
        left, right, depth = config.width / 2 - 2.45, config.width / 2 + 2.45, 5.8
    else:
        left, right, depth = 0, config.width, config.length
    return np.array([[left, 0], [right, 0], [right, depth], [left, depth]], np.float64)


def court_homography(config: CourtConfig, image_size: tuple[int, int]) -> np.ndarray:
    """Map original image pixels onto the metric court plane."""
    width, height = image_size
    image = np.asarray(config.image_points, np.float64) * [width, height]
    matrix, _ = cv2.findHomography(image, reference_points(config), method=0)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e12:
        raise ValueError("标定退化，无法计算球场映射，请重新选择四个点。")
    return matrix


def project_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Project pixel coordinates, preserving invalid horizon locations as NaN."""
    values = np.asarray(points, np.float64).reshape(-1, 2)
    homogeneous = np.column_stack((values, np.ones(len(values)))) @ matrix.T
    output = np.full((len(values), 2), np.nan)
    valid = np.abs(homogeneous[:, 2]) > 1e-8
    output[valid] = homogeneous[valid, :2] / homogeneous[valid, 2:3]
    return output


def _ordered_quad(points: np.ndarray) -> np.ndarray:
    """Order a screen quadrilateral clockwise, starting at its upper-left end."""
    points = np.asarray(points, np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    points = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def detect_boundary_candidates(frame: np.ndarray) -> dict[str, Any]:
    """Suggest visible court-like quadrilaterals; never accept a candidate automatically.

    Painted lines and line intersections are geometric evidence only: adjacent
    courts and penalty areas can look alike. UI confirmation fixes correspondence
    and which end of the court is the baseline.
    """
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 130), (179, 100, 255))
    yellow = cv2.inRange(hsv, (15, 90, 120), (40, 255, 255))
    mask = cv2.bitwise_or(white, yellow)
    # Favor paint next to the dominant foreground floor color. This suppresses
    # building windows, fences and adjacent sand courts in outdoor recordings.
    sample = hsv[int(height * .6):int(height * .9), int(width * .3):int(width * .7)]
    median = np.median(sample.reshape(-1, 3), axis=0)
    if median[1] >= 35:
        hue_delta = np.abs(hsv[:, :, 0].astype(float) - median[0])
        hue_delta = np.minimum(hue_delta, 180 - hue_delta)
        floor = ((hue_delta <= 18) & (hsv[:, :, 1] >= 20)).astype(np.uint8) * 255
        components, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.erode(floor, np.ones((3, 3), np.uint8)))
        if components > 1:
            central = labels[int(height * .5):int(height * .83), int(width * .3):int(width * .75)]
            overlap = np.bincount(central.ravel(), minlength=components).astype(float)
            overlap[0] = 0
            selected = int(np.argmax(overlap))
            if selected and stats[selected, cv2.CC_STAT_AREA] > width * height * .025:
                floor = (labels == selected).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, cv2.dilate(floor, np.ones((15, 15), np.uint8)))
    edges = cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 60, 160)
    edges = cv2.bitwise_and(edges, cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    raw = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=45,
                         minLineLength=max(40, width // 12), maxLineGap=25)
    detected = [] if raw is None else sorted(np.asarray(raw).reshape(-1, 4).tolist(),
        key=lambda p: (p[2] - p[0]) ** 2 + (p[3] - p[1]) ** 2, reverse=True)
    lines = []
    for line in detected:
        a, b = np.array(line[:2], float), np.array(line[2:], float)
        direction = (b - a) / max(np.linalg.norm(b - a), 1)
        duplicate = False
        for other in lines:
            oa, ob = np.array(other[:2], float), np.array(other[2:], float)
            od = (ob - oa) / max(np.linalg.norm(ob - oa), 1)
            normal = np.array([-od[1], od[0]])
            if abs(np.dot(direction, od)) > .998 and max(abs(np.dot(a - oa, normal)), abs(np.dot(b - oa, normal))) < 8:
                duplicate = True
                break
        if not duplicate:
            lines.append(line)
        if len(lines) == 60:
            break
    quadrilaterals: list[np.ndarray] = []
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quadrilaterals.append(_ordered_quad(approx))

    # Bridge line gaps using intersections of two roughly transverse line families.
    horizontal = [p for p in lines if abs(p[3] - p[1]) < .45 * abs(p[2] - p[0])][:12]
    transverse = [p for p in lines if abs(p[3] - p[1]) >= .45 * abs(p[2] - p[0])][:12]

    def intersection(a, b):
        la = np.cross([a[0], a[1], 1.], [a[2], a[3], 1.])
        lb = np.cross([b[0], b[1], 1.], [b[2], b[3], 1.])
        point = np.cross(la, lb)
        return None if abs(point[2]) < 1e-8 else point[:2] / point[2]

    for h1, h2 in itertools.combinations(horizontal, 2):
        for s1, s2 in itertools.combinations(transverse, 2):
            corners = [intersection(a, b) for a, b in ((h1, s1), (h1, s2), (h2, s2), (h2, s1))]
            if any(point is None for point in corners):
                continue
            quad = np.array(corners, np.float32)
            if ((quad < [0, 0]).any() or (quad >= [width, height]).any()
                    or not cv2.isContourConvex(quad)):
                continue
            quadrilaterals.append(_ordered_quad(quad))

    distance = cv2.distanceTransform(cv2.bitwise_not(cv2.dilate(mask, np.ones((3, 3), np.uint8))), cv2.DIST_L2, 3)
    candidates = []
    for quad in quadrilaterals:
        area = abs(cv2.contourArea(quad)) / (width * height)
        if not .07 < area < .85:
            continue
        samples = np.concatenate([a + np.linspace(0, 1, 80)[:, None] * (b - a)
                                  for a, b in zip(quad, np.roll(quad, -1, axis=0))]).astype(int)
        support = float(np.mean(distance[samples[:, 1].clip(0, height - 1),
                                         samples[:, 0].clip(0, width - 1)] < 5))
        score = support * .65 + min(area / .4, 1) * .2 + float(quad[:, 1].mean() / height) * .15
        normalized = quad / [width, height]
        if support >= .5 and not any(np.mean(np.linalg.norm(normalized - item["points"], axis=1)) < .035 for item in candidates):
            candidates.append({"points": normalized.tolist(), "score": round(score, 3)})
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return {"candidates": candidates[:8],
            "lines": [[x1 / width, y1 / height, x2 / width, y2 / height] for x1, y1, x2, y2 in lines],
            "message": "候选边界需要人工确认；请核对四个角与底线方向。" if candidates
                       else "未找到可靠四边形，可参考检测线手动点击四个标定点。"}


def preview_source(source: Path, seconds: float, detect: bool) -> dict[str, Any]:
    """Read one calibration frame, resized for interactive point placement."""
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError("无法打开所选视频。")
        fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or not np.isfinite(fps):
            fps = 30.
        index = int(seconds * fps)
        if count > 0 and index >= count:
            raise ValueError("所选时间超过视频时长。")
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError("无法读取该时间的视频帧。")
    finally:
        capture.release()
    height, width = frame.shape[:2]
    if width > 1280:
        frame = cv2.resize(frame, (1280, max(1, round(height * 1280 / width))))
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("无法生成标定预览。")
    result = {"source": str(source), "width": width, "height": height, "fps": fps,
              "duration": count / fps, "seconds": seconds,
              "image": "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")}
    result.update(detect_boundary_candidates(frame) if detect else {"candidates": [], "lines": []})
    return result
