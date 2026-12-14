"""Streamlit client tests: the client talks to the real API app through FastAPI's TestClient."""

import os

os.environ["MODEL_PATH"] = "model.joblib"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from streamlit_app import client  # noqa: E402

BASE = "http://testserver"


@pytest.fixture(scope="module")
def http():
    with TestClient(app) as c:
        yield c


def test_health(http):
    assert client.health(BASE, http=http)["status"] == "ok"


def test_predict(http):
    res = client.predict("How do I parse JSON in Python?", base_url=BASE, http=http)
    assert "python" in res["tags"]
    assert "all_tags" not in res


def test_predict_include_all_and_model(http):
    title = "How do I parse JSON in Python?"
    res = client.predict(title, model="tfidf-logreg", include_all=True, base_url=BASE, http=http)
    assert res["model"] == "tfidf-logreg"
    assert len(res["all_tags"]) == client.health(BASE, http=http)["n_tags"]


def test_predict_batch_is_chunked(http):
    titles = [f"How do I parse JSON in Python? {i}" for i in range(client.API_MAX_BATCH + 10)]
    preds = client.predict_batch(titles, base_url=BASE, http=http)
    assert len(preds) == len(titles)
    assert all(len(p) >= 1 for p in preds)


def test_predict_with_threshold(http):
    tags = client.predict("How do I parse JSON in Python?", threshold=0.0, base_url=BASE, http=http)["tags"]
    assert len(tags) == client.health(BASE, http=http)["n_tags"]


def test_metrics(http):
    assert "routes" in client.metrics(BASE, http=http)
