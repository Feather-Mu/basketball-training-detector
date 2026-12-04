"""Workbench boundary and job lifecycle tests without downloading models."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from boxmot.engine.web.app import create_app
from boxmot.engine.web.manager import JobManager, write_json
from boxmot.engine.web.models import JobRequest


@pytest.fixture
def client(tmp_path):
    """Use a private workspace so tests cannot affect real videos or jobs."""
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "sample.mp4").write_bytes(b"test")
    with TestClient(create_app(tmp_path)) as test_client:
        yield test_client


def test_catalog_and_static_frontend(client):
    """Offer only trackers that can consume the pipeline's modalities."""
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    catalog = client.get("/api/catalog").json()
    names = {item["name"] for item in catalog["trackers"]}
    assert {"botsort", "bytetrack", "strongsort"} <= names
    assert not {"maf_hda", "eagermot"} & names
    assert catalog["videos"] == ["videos/sample.mp4"]
    assert catalog["python"] == sys.executable


def test_catalog_includes_downloaded_yolox_checkpoint(client):
    """Downloaded YOLOX artifacts must remain available to the model selector."""
    models = client.app.state.jobs.workspace / "models"
    models.mkdir()
    (models / "yolox_x_mot17_test.pt").write_bytes(b"checkpoint")
    assert "models/yolox_x_mot17_test.pt" in client.get("/api/catalog").json()["weights"]


def test_catalog_includes_lmbn_and_osnet_weights(client):
    models = client.app.state.jobs.workspace / "models"
    models.mkdir()
    for filename in ("lmbn_n_duke.pt", "osnet_x0_25_msmt17.pt"):
        (models / filename).write_bytes(b"checkpoint")
    weights = client.get("/api/catalog").json()["weights"]
    assert {"models/lmbn_n_duke.pt", "models/osnet_x0_25_msmt17.pt"} <= set(weights)


@pytest.mark.parametrize("overrides", [{"confidence": 1.1}, {"max_frames": -1},
    {"tracker": "maf_hda"}, {"tracker": "strongsort", "use_reid": False},
    {"tracker": "unknown"}, {"mode": "shell"}, {"extra": True}])
def test_invalid_configuration_is_rejected(client, overrides):
    assert client.post("/api/jobs", json={"source": "videos/sample.mp4", **overrides}).status_code == 422


def test_upload_is_streamed_to_opaque_local_path(client):
    response = client.post("/api/uploads?filename=../../clip.mp4", content=b"video-content")
    assert response.status_code == 201
    source = response.json()["source"]
    assert client.app.state.jobs.source_path(source).read_bytes() == b"video-content"
    assert "clip" not in source
    assert client.post("/api/uploads?filename=x.py", content=b"script").status_code == 422
    assert client.post("/api/uploads?filename=x.mp4", content=b"").status_code == 422


def test_outside_sources_and_cross_origin_mutations_are_rejected(client, tmp_path):
    outside = tmp_path.parent / "outside.mp4"
    outside.write_bytes(b"video")
    assert client.post("/api/jobs", json={"source": str(outside)}).status_code == 422
    assert client.post("/api/uploads?filename=x.mp4", content=b"v",
                       headers={"Origin": "https://example.com"}).status_code == 403


def test_isolated_worker_capacity_cancellation_and_persistence(client, monkeypatch):
    """A real lightweight subprocess exercises process ownership and cancellation."""
    original_popen = subprocess.Popen
    commands = []

    def spawn(command, **kwargs):
        commands.append(command)
        return original_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spawn)
    response = client.post("/api/jobs", json={"source": "videos/sample.mp4"})
    assert response.status_code == 201
    job_id = response.json()["id"]
    assert commands[0][:3] == [sys.executable, "-m", "boxmot.engine.web.worker"]
    assert client.post("/api/jobs", json={"source": "videos/sample.mp4"}).status_code == 409
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
    deadline = time.monotonic() + 5
    while client.get(f"/api/jobs/{job_id}").json()["status"] != "cancelled":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    config = client.get(f"/api/jobs/{job_id}/config").json()
    assert config["source"].endswith("sample.mp4")
    assert len(client.get("/api/jobs").json()) == 1
    assert client.get(f"/api/jobs/{job_id}/files/nonexistent.txt").status_code == 404
    assert client.get("/api/jobs/not-an-id").status_code == 404


def test_restart_marks_unfinished_job_interrupted(tmp_path):
    storage = tmp_path / "runs"
    job = storage / ("a" * 32)
    job.mkdir(parents=True)
    write_json(job / "job.json", {"status": "running", "id": "a" * 32})
    manager = JobManager(tmp_path, storage)
    assert manager.read("a" * 32)["status"] == "interrupted"


def test_byte_track_does_not_require_reid():
    assert JobRequest(source="video.mp4", tracker="bytetrack", use_reid=False)
