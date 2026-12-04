"""Validated, serializable fixed-camera court settings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CourtConfig(BaseModel):
    """Four normalized image points corresponding to a known court rectangle.

    Order: baseline left, baseline right, far right, far left. Court coordinates
    are meters: x runs across the width, y from baseline towards the center line.
    ``key`` references the 4.9 x 5.8 m FIBA lane instead of half-court corners.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source: str = Field(min_length=1)
    image_points: list[tuple[float, float]] = Field(min_length=4, max_length=4)
    width: float = Field(default=15, ge=5, le=30)
    length: float = Field(default=14, ge=6, le=35)
    reference: Literal["boundary", "key"] = "boundary"
    focus_id: int | None = Field(default=None, ge=0)
    trail_seconds: float = Field(default=3, ge=0, le=30)
    smoothing: float = Field(default=0.5, gt=0, le=1)

    @model_validator(mode="after")
    def validate_points(self) -> CourtConfig:
        """Reject crossed, collapsed and out-of-image calibration rectangles."""
        points = self.image_points
        if any(not 0 <= v <= 1 for point in points for v in point):
            raise ValueError("标定点必须位于视频画面内。")
        turns = []
        for i in range(4):
            a, b, c = points[i], points[(i + 1) % 4], points[(i + 2) % 4]
            turns.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        area = abs(sum(points[i][0] * points[(i + 1) % 4][1]
                       - points[i][1] * points[(i + 1) % 4][0] for i in range(4))) / 2
        if area < 0.001 or not (all(t > 1e-6 for t in turns) or all(t < -1e-6 for t in turns)):
            raise ValueError("四个点必须围成凸四边形，不能交叉、重合或近似共线。")
        return self


class CourtPreviewRequest(BaseModel):
    """Select a frame and optional classical line detection for calibration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source: str = Field(min_length=1)
    seconds: float = Field(default=0, ge=0)
    detect: bool = False


class CourtRenderRequest(BaseModel):
    """Re-render cached tracks for another ID without running models again."""

    model_config = ConfigDict(extra="forbid")
    focus_id: int | None = Field(default=None, ge=0)
    court: CourtConfig | None = None
