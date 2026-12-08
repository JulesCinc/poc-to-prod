"""API tests, run against the lightweight TF-IDF model (model.joblib) so they need no GPU / torch.

uv run pytest
"""

import os

os.environ["MODEL_PATH"] = "model.joblib"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # `with` triggers the startup event (model loading)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_single(client):
    r = client.post("/predict", json={"title": "How do I parse JSON in Python?"})
    assert r.status_code == 200
    body = r.json()
    assert body["title"] == "How do I parse JSON in Python?"
    assert len(body["tags"]) >= 1  # at least the top-1 tag is always returned
    assert "python" in body["tags"]


def test_predict_batch(client):
    titles = ["How do I parse JSON in Python?", "jQuery click event not firing on dynamically added button"]
    r = client.post("/predict/batch", json={"titles": titles})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert [p["title"] for p in preds] == titles
    assert all(len(p["tags"]) >= 1 for p in preds)


def test_batch_matches_single(client):
    title = "Select rows from a MySQL table where date is between two values"
    single = client.post("/predict", json={"title": title}).json()["tags"]
    batch = client.post("/predict/batch", json={"titles": [title, "other title"]}).json()["predictions"][0]["tags"]
    assert single == batch


@pytest.mark.parametrize(
    "path, payload",
    [
        ("/predict", {"title": ""}),
        ("/predict", {}),
        ("/predict/batch", {"titles": []}),
        ("/predict/batch", {"titles": ["ok", "  "]}),
        ("/predict/batch", {"titles": ["t"] * 1000}),
    ],
)
def test_invalid_input(client, path, payload):
    assert client.post(path, json=payload).status_code == 422
