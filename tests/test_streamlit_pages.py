"""End-to-end tests of the Streamlit pages with AppTest.

HTTP calls made by the app (requests.get / requests.post) are routed to the API app in memory.
"""

import os
from pathlib import Path

os.environ["MODEL_PATH"] = "model.joblib"

import pytest  # noqa: E402
import requests  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from api.main import app  # noqa: E402
from streamlit_app import client  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app" / "app.py")


@pytest.fixture(scope="module")
def api():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def at(api, monkeypatch):
    def local(url: str) -> str:
        return url.removeprefix(client.API_URL)

    monkeypatch.setattr(requests, "get", lambda url, timeout=None: api.get(local(url)))
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: api.post(local(url), json=json))
    return AppTest.from_file(APP, default_timeout=60).run()


def no_errors(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_sidebar(at):
    no_errors(at)
    assert at.sidebar.success[0].value == "API online"
    assert at.slider(key="threshold").value == pytest.approx(0.56)


def test_single_prediction_and_journal(at):
    at.text_input(key="single_title").input("How do I parse JSON in Python?")
    at.button[0].click().run()  # form submit
    no_errors(at)
    assert "python" in at.session_state["single_result"]["tags"]
    assert len(at.session_state["history"]) == 1


def test_threshold_change_refreshes_result(at):
    at.text_input(key="single_title").input("Select rows from a MySQL table where date is between two values")
    at.button[0].click().run()
    n_default = len(at.session_state["single_result"]["tags"])
    at.slider(key="threshold").set_value(0.0).run()
    no_errors(at)
    assert len(at.session_state["single_result"]["tags"]) > n_default
    assert len(at.session_state["history"]) == 1  # a refresh is not a new journal entry


def test_random_question(at):
    next(b for b in at.button if "Random" in b.label).click().run()
    no_errors(at)
    assert at.session_state["single_true"]
    assert at.session_state["single_result"]["title"] == at.session_state["single_title"]


def test_batch_dataset_sample_scores(at):
    at.switch_page("views/batch.py").run()
    at.radio[0].set_value("Dataset sample").run()
    next(b for b in at.button if b.label == "Predict tags").click().run()
    no_errors(at)
    labels = [m.label for m in at.metric]
    assert labels == ["Precision", "Recall", "F1", "Exact"]
    assert len(at.dataframe[0].value) == 50


def test_compare_single_model(at):
    at.switch_page("views/compare.py").run()
    no_errors(at)
    assert "single model" in at.info[0].value


def test_stats(at):
    at.switch_page("views/stats.py").run()
    no_errors(at)
    assert [m.label for m in at.metric] == ["Uptime", "Requests", "Errors"]


def test_compare_two_models(at, monkeypatch):
    from api import main

    monkeypatch.setitem(main.models, "tfidf-copy", main.models["tfidf-logreg"])
    at.switch_page("views/compare.py").run()
    at.text_input(key="cmp_title").input("How do I parse JSON in Python?")
    at.button[0].click().run()
    no_errors(at)
    assert [h.value for h in at.subheader] == ["tfidf-logreg", "tfidf-copy"]
