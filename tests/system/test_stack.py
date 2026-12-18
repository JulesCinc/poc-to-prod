"""End-to-end checks of the deployed stack: API container, UI container, and the link between them."""

import os
import shutil
import subprocess

import pytest
import requests

TITLE = "How do I parse JSON in Python?"


def test_api_health(api_url):
    body = requests.get(f"{api_url}/health", timeout=10).json()
    assert body["status"] == "ok"
    assert body["model_type"] == "tfidf-logreg"  # the image ships model.joblib
    assert body["n_tags"] > 0


def test_api_predict(api_url):
    r = requests.post(f"{api_url}/predict", json={"title": TITLE}, timeout=10)
    assert r.status_code == 200
    assert "python" in r.json()["tags"]


def test_api_predict_batch(api_url):
    titles = [TITLE, "jQuery click event not firing on dynamically added button"]
    r = requests.post(f"{api_url}/predict/batch", json={"titles": titles}, timeout=10)
    assert r.status_code == 200
    assert [p["title"] for p in r.json()["predictions"]] == titles


def test_api_rejects_bad_input(api_url):
    assert requests.post(f"{api_url}/predict", json={"title": ""}, timeout=10).status_code == 422


def test_api_docs_served(api_url):
    assert requests.get(f"{api_url}/docs", timeout=10).status_code == 200


def test_api_metrics_count_requests(api_url):
    requests.post(f"{api_url}/predict", json={"title": TITLE}, timeout=10)
    routes = requests.get(f"{api_url}/metrics", timeout=10).json()["routes"]
    assert routes["POST /predict"]["requests"] >= 1


def test_ui_serves_the_app(ui_url):
    r = requests.get(ui_url, timeout=10)
    assert r.status_code == 200
    assert "<title>" in r.text.lower() or "streamlit" in r.text.lower()


@pytest.mark.skipif(
    not shutil.which("docker") or os.getenv("SKIP_COMPOSE_CHECKS"), reason="needs the local docker compose stack"
)
def test_ui_container_reaches_api(ui_url, api_url):
    "From inside the UI container, its configured API_URL must answer: this is what the pages call."
    code = "from streamlit_app import client; h = client.health(); print(h['status'], h['model_type'])"
    out = subprocess.run(
        ["docker", "compose", "exec", "-T", "ui", "python", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["ok", "tfidf-logreg"]
