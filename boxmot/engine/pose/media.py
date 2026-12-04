"""Engine-owned source metadata and progress hooks for person pipelines."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ProgressCallback = Callable[[dict[str, Any], np.ndarray | None], None]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def source_metadata(source: Path, max_frames: int = 0) -> tuple[float, int]:
    """Return a valid source FPS and known frame count (zero means unknown)."""
    if not source.exists():
        raise FileNotFoundError(f"Source does not exist: {source}")
    if source.is_dir():
        fps, total = 30.0, sum(p.suffix.lower() in IMAGE_SUFFIXES for p in source.iterdir())
    else:
        capture = cv2.VideoCapture(str(source))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open source: {source}")
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            total = max(0, int(count)) if math.isfinite(count) else 0
        finally:
            capture.release()
        fps = fps if math.isfinite(fps) and fps > 0 else 30.0
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    return fps, total
