"""Validated configuration shared by the web API and inference worker."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from boxmot.engine.court.config import CourtConfig


class JobRequest(BaseModel):
    """One reproducible person tracking, pose, or CoMotion run."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["track", "pose", "comotion"] = "pose"
    source: str = Field(min_length=1)
    detector: str | None = None
    pose_model: Literal["yolo", "rtmpose", "vitpose"] = "yolo"
    pose_weights: str | None = None
    tracker: str = "botsort"
    reid_weights: str | None = None
    use_reid: bool = True
    device: str = "cuda:0"
    image_size: int = Field(default=1280, ge=32, le=4096)
    confidence: float = Field(default=0.2, ge=0, le=1)
    max_frames: int = Field(default=0, ge=0)
    save_video: bool = True
    native: bool = False
    save_mesh: bool = False
    smpl_model: str | None = None
    focal: float | None = Field(default=None, gt=0)
    init_conf_thr: float = Field(default=0.05, ge=0, le=1)
    init_match_thr: float = Field(default=0.5, ge=0, le=1)
    min_match_iou: float = Field(default=0.05, ge=0, le=1.01)
    max_tracks: int = Field(default=100, ge=1, le=1000)
    cleanup: bool = False
    court: CourtConfig | None = None

    @model_validator(mode="after")
    def validate_tracker(self) -> JobRequest:
        """Reject incompatible inputs before a worker allocates GPU memory."""
        if self.mode != "comotion":
            from boxmot.trackers.common.registry import get_tracker_definition

            caps = get_tracker_definition(self.tracker).capabilities
            if caps.requires_masks or caps.requires_detections_3d or caps.requires_camera:
                raise ValueError(f"{self.tracker} requires masks or 3D inputs.")
            if not self.use_reid and caps.requires_embeddings:
                raise ValueError(f"{self.tracker} requires ReID.")
        return self
