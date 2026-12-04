"""Known-geometry regression tests for metric court projection and rendering."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from pydantic import ValidationError

from boxmot.engine.court.calibration import court_homography, detect_boundary_candidates, project_points, reference_points
from boxmot.engine.court.config import CourtConfig
from boxmot.engine.court.render import ground_point, render_comparison
from boxmot.engine.web.app import create_app
from boxmot.engine.web.manager import write_json


def calibration(source="video.mp4", **kwargs):
    return CourtConfig(source=source, image_points=[(.25, .15), (.75, .15), (.95, .9), (.05, .9)], **kwargs)


@pytest.mark.parametrize("reference", ["boundary", "key"])
def test_homography_projects_known_corners_and_roundtrips(reference):
    config = calibration(reference=reference)
    matrix = court_homography(config, (1920, 1080))
    points = np.asarray(config.image_points) * [1920, 1080]
    expected = reference_points(config)
    np.testing.assert_allclose(project_points(points, matrix), expected, atol=1e-5)
    ground = np.array([[3, 4], [7.5, 7], [12, 9]])
    np.testing.assert_allclose(project_points(project_points(ground, np.linalg.inv(matrix)), matrix), ground, atol=1e-6)


@pytest.mark.parametrize("points", [[(0, 0)] * 4, [(0, 0), (1, 1), (1, 0), (0, 1)],
    [(0, 0), (.2, .2), (.4, .4), (.6, .6)], [(-.1, 0), (1, 0), (1, 1), (0, 1)]])
def test_invalid_calibration_rejected(points):
    with pytest.raises(ValidationError):
        CourtConfig(source="v.mp4", image_points=points)


def test_ground_anchor_uses_ankles_and_falls_back_without_fabrication():
    track = {"box": [10, 10, 80, 100], "score": .9, "keypoints": np.zeros((17, 3)).tolist()}
    point, method, confidence = ground_point(track)
    assert method == "box_bottom" and confidence == .35
    np.testing.assert_equal(point, [45, 100])
    track["keypoints"][15] = [30, 95, .9]
    track["keypoints"][16] = [50, 97, .8]
    np.testing.assert_equal(ground_point(track)[0], [40, 96])
    assert ground_point(track)[1] == "ankle_midpoint"
    track["keypoints"][16] = [50, 70, .8]
    assert ground_point(track)[1] == "lower_ankle"
    assert ground_point({"box": [0, 0, 0, 0]}) is None


def fixture_video(tmp_path, frames=4):
    """Generate a fixed-camera planar court with known moving ground points."""
    source = tmp_path / "court.mp4"
    config = calibration(str(source), smoothing=1)
    matrix = court_homography(config, (640, 360))
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12.5, (640, 360))
    records = []
    for frame_index in range(1, frames + 1):
        image = np.full((360, 640, 3), (50, 100, 65), np.uint8)
        boundary = (np.asarray(config.image_points) * [640, 360]).astype(np.int32)
        cv2.polylines(image, [boundary], True, (255, 255, 255), 4)
        xy = [3 + frame_index * .1, 7]
        x, y = project_points([xy], np.linalg.inv(matrix))[0]
        box = [float(x - 8), float(y - 35), float(x + 8), float(y)]
        cv2.rectangle(image, (int(x - 8), int(y - 35)), (int(x + 8), int(y)), (30, 60, 240), -1)
        writer.write(image)
        records.append({"frame": frame_index, "tracks": [{"id": 0, "box": box, "score": .9, "keypoints": None}]})
    writer.release()
    tracks = tmp_path / "tracks.jsonl"
    tracks.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return source, tracks, config


def test_line_detector_offers_confirmable_boundary_on_synthetic_court(tmp_path):
    source, _, _ = fixture_video(tmp_path)
    capture = cv2.VideoCapture(str(source))
    _, frame = capture.read()
    capture.release()
    result = detect_boundary_candidates(frame)
    assert result["lines"]
    assert result["candidates"]
    assert "确认" in result["message"]


def test_comparison_preserves_frames_fps_and_metric_positions(tmp_path):
    source, tracks, config = fixture_video(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    progress = []
    video = render_comparison(source, tracks, output, config, progress=lambda s, f: progress.append(s))
    rows = [json.loads(line) for line in (output / "basketball_positions.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    np.testing.assert_allclose(rows[0]["tracks"][0]["xy"], [3.1, 7], atol=1e-4)
    assert rows[0]["tracks"][0]["inside"] is True
    assert rows[0]["tracks"][0]["method"] == "box_bottom"
    capture = cv2.VideoCapture(str(video))
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(12.5)
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 4
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) > 640
    capture.release()
    summary = json.loads((output / "court_summary.json").read_text())
    assert summary["ids"] == [{"id": 0, "frames": 4, "inside_frames": 4}]
    assert progress[-1]["stage"] == "court_render"


def test_sparse_frame_records_cannot_silently_compress_video_time(tmp_path):
    source, tracks, config = fixture_video(tmp_path)
    records = tracks.read_text().splitlines()
    tracks.write_text("\n".join([records[0], records[2]]))
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(ValueError, match="连续递增"):
        render_comparison(source, tracks, output, config)


def test_preview_api_and_genuine_cached_rerender_worker(tmp_path):
    """A real render subprocess must consume cached tracks without a model runtime."""
    source, tracks, config = fixture_video(tmp_path)
    job_id = "a" * 32
    storage = tmp_path / "jobs"
    parent = storage / job_id
    (parent / "results").mkdir(parents=True)
    (parent / "results" / "tracks.jsonl").write_text(tracks.read_text(), encoding="utf-8")
    write_json(parent / "config.json", {"mode": "track", "source": str(source), "court": config.model_dump()})
    write_json(parent / "job.json", {"id": job_id, "status": "completed", "source": source.name})
    with TestClient(create_app(tmp_path, storage)) as client:
        response = client.post("/api/court/preview", json={"source": str(source)})
        assert response.status_code == 200
        assert response.json()["image"].startswith("data:image/jpeg;base64,")
        assert client.post("/api/court/preview", json={"source": str(source), "seconds": 999}).status_code == 422
        assert client.post("/api/court/preview", json={"source": str(source), "seconds": -1}).status_code == 422
        response = client.post(f"/api/jobs/{job_id}/court/render", json={"focus_id": 0})
        assert response.status_code == 201, response.text
        new_id = response.json()["id"]
        deadline = time.monotonic() + 40
        while True:
            job = client.get(f"/api/jobs/{new_id}").json()
            if job["status"] != "running":
                break
            assert time.monotonic() < deadline
            time.sleep(.1)
        assert job["status"] == "completed", job.get("log")
        assert job["court"]["focus_id"] == 0
        assert "basketball_compare.mp4" in job["files"]
        assert "Loaded deployed weights" not in job.get("log", "")


def test_calibration_cannot_be_reused_for_another_video(tmp_path):
    source, _, config = fixture_video(tmp_path)
    other = tmp_path / "other.mp4"
    other.write_bytes(source.read_bytes())
    with TestClient(create_app(tmp_path)) as client:
        response = client.post("/api/jobs", json={"source": str(other), "court": config.model_dump()})
        assert response.status_code == 422
        assert "不一致" in response.json()["detail"]
