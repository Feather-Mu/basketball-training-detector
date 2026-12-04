"""2D pose model adapters used by the pose CLI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


class YOLOPose:
    """Ultralytics pose checkpoint: person boxes and COCO-17 keypoints."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        device: str = "cuda:0",
        image_size: int = 1280,
        confidence: float = 0.25,
        classes: Sequence[int] = (0,),
    ) -> None:
        from ultralytics import YOLO

        self.weights = str(weights or REPO / "models" / "yolo26s-pose.pt")
        self.device = device
        self.image_size = int(image_size)
        self.confidence = float(confidence)
        self.classes = tuple(int(value) for value in classes)
        self.model = YOLO(self.weights)

    def __call__(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return boxes, scores, and ``[N, 17, 3]`` keypoints."""
        result = self.model.predict(
            bgr,
            imgsz=self.image_size,
            conf=self.confidence,
            classes=list(self.classes),
            device=self.device,
            verbose=False,
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return (
                np.zeros((0, 4), np.float32),
                np.zeros((0,), np.float32),
                np.zeros((0, 17, 3), np.float32),
            )
        boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
        keypoints = result.keypoints.data.detach().cpu().numpy().astype(np.float32)
        return boxes.reshape(-1, 4), scores.reshape(-1), keypoints

VITPOSE_COCO_URL = (
    "https://hf-mirror.com/datasets/DavidPagnon/rtmlib_models/resolve/main/"
    "easy_ViTPose/vitpose-b-coco.onnx"
)


class ViTPoseTopDown:
    """rtmlib ViTPose applied to caller-supplied person boxes.

    The default checkpoint (`vitpose-b-coco`) is downloaded on first use into
    rtmlib's checkpoint cache. Pass ``weights`` to use a local ONNX file or
    another URL (for example the larger `vitpose-l-coco`).
    """

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        model_input_size: tuple[int, int] = (192, 256),
        backend: str = "onnxruntime",
        device: str = "cpu",
    ) -> None:
        from rtmlib import ViTPose

        self.model = ViTPose(
            str(weights or VITPOSE_COCO_URL),
            model_input_size=model_input_size,
            backend=backend,
            device=device,
        )

    def __call__(self, bgr: np.ndarray, boxes_xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``[N, 17, 3]`` keypoints and ``[N, 17]`` scores."""
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, 17, 3), np.float32), np.zeros((0, 17), np.float32)
        keypoints, scores = self.model(bgr, bboxes=boxes.tolist())
        keypoints = np.asarray(keypoints, np.float32)
        scores = np.asarray(scores, np.float32)
        if keypoints.ndim == 3 and keypoints.shape[-1] == 2 and scores.shape == keypoints.shape[:2]:
            keypoints = np.concatenate([keypoints, scores[..., None]], axis=-1)
        return keypoints, scores


class RTMPoseTopDown:
    """rtmlib RTMPose applied to caller-supplied person boxes."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        mode: str = "performance",
        backend: str = "onnxruntime",
        device: str = "cpu",
    ) -> None:
        from rtmlib import Body, RTMPose

        # Reuse rtmlib's pose preset without constructing Body's unused YOLOX.
        preset = Body.MODE[mode]
        self.model = RTMPose(
            str(weights or preset["pose"]),
            model_input_size=preset["pose_input_size"],
            backend=backend,
            device=device,
        )

    def __call__(self, bgr: np.ndarray, boxes_xyxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``[N, 17, 3]`` keypoints and ``[N, 17]`` scores."""
        boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, 17, 3), np.float32), np.zeros((0, 17), np.float32)
        keypoints, scores = self.model(bgr, bboxes=boxes.tolist())
        keypoints = np.asarray(keypoints, np.float32)
        scores = np.asarray(scores, np.float32)
        if keypoints.ndim == 3 and keypoints.shape[-1] == 2 and scores.shape == keypoints.shape[:2]:
            keypoints = np.concatenate([keypoints, scores[..., None]], axis=-1)
        return keypoints, scores


__all__ = ("RTMPoseTopDown", "VITPOSE_COCO_URL", "ViTPoseTopDown", "YOLOPose")
