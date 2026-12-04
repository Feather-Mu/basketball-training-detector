"""Frame-rate, keypoint alignment and empty-source regressions for pose output."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from boxmot.engine.pose import pipeline
from boxmot.engine.pose.media import source_metadata


def test_pose_preserves_fps_and_detection_keypoint_alignment(tmp_path, monkeypatch):
    """Track order need not match detection order; det_ind selects each person's pose."""
    source = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (64, 64))
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()

    class Pose:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, frame):
            return np.zeros((2, 4)), np.ones(2), np.full((2, 17, 3), (10, 20, 0.9)) * np.array([1, 2])[:, None, None]

    class Tracker:
        def __init__(self, **kwargs):
            pass

        def update(self, boxes, scores, frame):
            return np.array([[1, 1, 40, 40, 0, .9, 0, 1], [2, 2, 42, 42, 7, .8, 0, 0]])

    monkeypatch.setattr(pipeline, "YOLOPose", Pose)
    monkeypatch.setattr(pipeline, "BoxMOTTracker", Tracker)
    progress = []
    result = pipeline.run_pose_pipeline(source, tmp_path / "output", max_frames=2, device="cpu",
                                       save_video=True, progress=lambda state, frame: progress.append(state))
    records = [json.loads(line) for line in result.read_text().splitlines()]
    assert len(records) == 2
    assert [track["id"] for track in records[0]["tracks"]] == [0, 7]
    assert records[0]["tracks"][0]["keypoints"][0][:2] == [20, 40]
    assert records[0]["tracks"][1]["keypoints"][0][:2] == [10, 20]
    assert progress[-1] == {"stage": "inference", "frame": 2, "total": 2, "tracks": 2}
    fps, count = source_metadata(tmp_path / "output/pose_tracks.mp4")
    assert fps == pytest.approx(12.5)
    assert count == 2


def test_empty_image_directory_fails_instead_of_succeeding(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "BoxMOTTracker", lambda **kwargs: None)
    monkeypatch.setattr(pipeline, "YOLOPose", lambda *args, **kwargs: None)
    source = tmp_path / "images"
    source.mkdir()
    with pytest.raises(RuntimeError, match="No readable frames"):
        pipeline.run_pose_pipeline(source, tmp_path / "output", device="cpu")

