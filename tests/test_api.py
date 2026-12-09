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


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "/docs"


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


def test_threshold_override(client):
    title = "Select rows from a MySQL table where date is between two values"
    default = client.post("/predict", json={"title": title}).json()["tags"]
    strict = client.post("/predict", json={"title": title, "threshold": 1.0}).json()["tags"]
    loose = client.post("/predict", json={"title": title, "threshold": 0.0}).json()["tags"]
    n_tags = client.get("/health").json()["n_tags"]
    assert len(strict) == 1  # only the always-kept top-1 tag
    assert len(loose) == n_tags  # every probability is >= 0
    assert len(strict) <= len(default) <= len(loose)
    batch = client.post("/predict/batch", json={"titles": [title], "threshold": 0.0}).json()["predictions"][0]["tags"]
    assert batch == loose


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_invalid_threshold(client, threshold):
    assert client.post("/predict", json={"title": "x", "threshold": threshold}).status_code == 422


def test_health_lists_models(client):
    body = client.get("/health").json()
    assert [m["name"] for m in body["models"]] == ["tfidf-logreg"]
    assert len(body["models"][0]["tags"]) == body["n_tags"]


def test_include_all(client):
    title = "How do I parse JSON in Python?"
    body = client.post("/predict", json={"title": title, "include_all": True}).json()
    n_tags = client.get("/health").json()["n_tags"]
    assert len(body["all_tags"]) == n_tags
    assert all(body["all_tags"][t] == p for t, p in body["tags"].items())  # kept tags are a subset
    assert "all_tags" not in client.post("/predict", json={"title": title}).json()


def test_model_selection(client):
    ok = client.post("/predict", json={"title": "x y", "model": "tfidf-logreg"})
    assert ok.status_code == 200 and ok.json()["model"] == "tfidf-logreg"
    assert client.post("/predict", json={"title": "x y", "model": "nope"}).status_code == 404


def test_metrics(client):
    client.post("/predict", json={"title": "How do I parse JSON in Python?"})
    client.get("/does-not-exist")
    routes = client.get("/metrics").json()["routes"]
    assert routes["POST /predict"]["requests"] >= 1
    assert routes["POST /predict"]["latency_ms_p95"] >= 0
    assert routes["GET other"]["errors"] >= 1  # unknown URLs grouped, counted as errors
