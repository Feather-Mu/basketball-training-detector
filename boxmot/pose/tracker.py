"""BoxMOT tracker wrapper with optional ReID."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from boxmot import create_tracker

REPO = Path(__file__).resolve().parents[2]


class BoxMOTTracker:
    """A compatible BoxMOT tracker returning packed AABB rows with track IDs."""

    def __init__(
        self,
        *,
        tracker_name: str = "botsort",
        reid_weights: str | Path | None = None,
        device: str = "cuda:0",
        use_reid: bool = True,
    ) -> None:
        from boxmot.trackers.common.registry import get_tracker_definition

        capabilities = get_tracker_definition(tracker_name).capabilities
        if capabilities.requires_masks or capabilities.requires_detections_3d or capabilities.requires_camera:
            raise ValueError(f"{tracker_name} requires inputs unavailable in the person/pose pipeline.")
        if not use_reid and capabilities.requires_embeddings:
            raise ValueError(f"{tracker_name} requires ReID; choose another tracker to disable it.")
        if use_reid and capabilities.accepts_embeddings:
            from boxmot import ReIDConfig

            weights = str(reid_weights or REPO / "models" / "osnet_x0_25_msmt17.pt")
            tracker = create_tracker(tracker_name, reid=ReIDConfig(model=weights, device=device))
        else:
            options = {"use_embeddings": False} if capabilities.accepts_embeddings else {}
            tracker = create_tracker(tracker_name, **options)
        self.tracker = tracker

    def update(self, boxes_xyxy: np.ndarray, scores: np.ndarray, bgr: np.ndarray) -> np.ndarray:
        """Advance the tracker and return ``[M, 8]`` packed AABB rows."""
        boxes = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
        scores = np.asarray(scores, np.float32).reshape(-1)
        if len(boxes) == 0:
            rows = np.zeros((0, 6), np.float32)
        else:
            rows = np.column_stack((boxes, scores, np.zeros(len(boxes), np.float32))).astype(np.float32)
        return self.tracker.update(rows, bgr)


__all__ = ("BoxMOTTracker",)
