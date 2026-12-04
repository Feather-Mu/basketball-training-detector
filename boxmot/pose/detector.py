"""Person detector backed by the BoxMOT detector factory."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from boxmot.structures import Frame

REPO = Path(__file__).resolve().parents[2]


def _frame_from_bgr(bgr: np.ndarray, sample_id: str = "frame") -> Frame:
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return Frame(image=torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), sample_id=sample_id)


class PersonDetector:
    """Person detector returning ``(boxes_xyxy, scores)`` for one BGR frame."""

    def __init__(
        self,
        weights: str | Path | None = None,
        *,
        device: str = "cuda:0",
        image_size: int = 1280,
        confidence: float = 0.25,
        classes: Sequence[int] = (0,),
    ) -> None:
        self.weights = str(weights or REPO / "models" / "yolo26n.pt")
        self.device = device
        self.image_size = int(image_size)
        self.confidence = float(confidence)
        self.classes = tuple(int(value) for value in classes)
        from boxmot.detectors import create_detector

        self.detector = create_detector(
            self.weights,
            device=device,
            geometry="aabb",
            options={
                "confidence": self.confidence,
                "image_size": (self.image_size, self.image_size),
                "classes": self.classes,
            },
        )

    def __call__(self, bgr: np.ndarray, sample_id: str = "frame") -> tuple[np.ndarray, np.ndarray]:
        """Return person boxes and scores in original-image pixels."""
        detections = self.detector.predict([_frame_from_bgr(bgr, sample_id)])[0]
        boxes = detections.geometry.values.detach().cpu().numpy().astype(np.float32)
        scores = detections.scores.detach().cpu().numpy().astype(np.float32)
        return boxes.reshape(-1, 4), scores.reshape(-1)


__all__ = ("PersonDetector",)
