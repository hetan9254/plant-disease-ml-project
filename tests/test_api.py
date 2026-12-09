"""Integration tests for PlantCare AI full-stack REST API and SQLite database."""

from __future__ import annotations

import io
import socket
import threading
import time
from pathlib import Path

import pytest
import requests
import uvicorn
from PIL import Image

from app import create_app


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture()
def live_server(tmp_path: Path):
    db_path = tmp_path / "test_plantcare.db"
    models_dir = tmp_path / "models"
    app = create_app(db_path=db_path, models_dir=models_dir)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 5.0
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/api/health", timeout=0.5)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.05)
    yield base_url, models_dir
    server.should_exit = True
    thread.join(timeout=3.0)


def test_frontend_and_diseases(live_server):
    base_url, _ = live_server
    home = requests.get(f"{base_url}/", timeout=5)
    assert home.status_code == 200
    assert "PlantCare AI" in home.text

    js = requests.get(f"{base_url}/static/app.js", timeout=5)
    assert js.status_code == 200
    assert "ensurePretrainedClassifier" in js.text

    res = requests.get(f"{base_url}/api/diseases", timeout=5)
    assert res.status_code == 200
    data = res.json()
    assert len(data["diseases"]) == 28
    assert len(data["plantVillageMeta"]) == 38


def test_history_crud_sqlite(live_server):
    base_url, _ = live_server
    empty = requests.get(f"{base_url}/api/history", timeout=5).json()
    assert empty["items"] == []

    created = requests.post(
        f"{base_url}/api/history",
        json={
            "plantName": "Squash",
            "disease": "Powdery Mildew",
            "confidence": 94.2,
            "isHealthy": False,
            "source": "pretrained",
        },
        timeout=5,
    )
    assert created.status_code == 201
    scan_id = created.json()["item"]["id"]

    listed = requests.get(f"{base_url}/api/history", timeout=5).json()["items"]
    assert len(listed) == 1
    assert listed[0]["disease"] == "Powdery Mildew"

    deleted = requests.delete(f"{base_url}/api/history/{scan_id}", timeout=5)
    assert deleted.status_code == 200
    assert requests.get(f"{base_url}/api/history", timeout=5).json()["items"] == []


def test_saved_model_roundtrip(live_server):
    base_url, models_dir = live_server
    assert requests.get(f"{base_url}/api/models/plant-care", timeout=5).status_code == 404

    sample_payload = {
        "format": "plantcare-tfjs-v1",
        "meta": {
            "classes": [
                {"id": "powdery-mildew", "plant": "Multiple Plants", "disease": "Powdery Mildew", "healthy": False},
                {"id": "tomato-healthy", "plant": "Tomato", "disease": "Healthy", "healthy": True},
            ],
            "trainedAt": "2026-12-08T12:00:00Z",
            "accuracy": 95.0,
            "sampleCount": 8,
        },
        "modelTopology": {"class_name": "Sequential"},
        "weightSpecs": [{"name": "dense/kernel", "shape": [1280, 64], "dtype": "float32"}],
        "weightDataBase64": "AAAA",
    }
    saved = requests.post(f"{base_url}/api/models/plant-care", json=sample_payload, timeout=5)
    assert saved.status_code == 200
    assert (models_dir / "plant-care.json").exists()

    loaded = requests.get(f"{base_url}/api/models/plant-care", timeout=5)
    assert loaded.status_code == 200
    assert loaded.json()["meta"]["accuracy"] == 95.0


def test_predict_validation(live_server):
    base_url, _ = live_server
    missing = requests.post(f"{base_url}/api/predict", timeout=5)
    assert missing.status_code == 400

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (50, 140, 60)).save(buf, format="PNG")
    buf.seek(0)
    resp = requests.post(
        f"{base_url}/api/predict",
        files={"image": ("leaf.png", buf, "image/png")},
        timeout=5,
    )
    assert resp.status_code == 501
    assert resp.json()["preprocessedSize"] == [224, 224]
