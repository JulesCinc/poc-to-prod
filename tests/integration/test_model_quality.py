"""Quality gate for the served model (model.joblib): a bad retrain must not reach production.

Two checks:
- the held-out score recorded by tag_classifier.ipynb (test split never seen in training);
- a live re-score on the whole dataset. Most of these rows were used for training, so the number is
  optimistic: it is a regression check that the saved artifact (pipeline + tags + threshold) still
  behaves as when it was trained, not a measure of generalisation.

The floors sit a bit under the current scores (0.463 held-out, 0.82 live) to tolerate small changes
from a retrain while catching a broken one.
"""

import csv
from pathlib import Path

import joblib
import pytest

from api.predictor import load_predictor
from streamlit_app.ui import evaluate

MODEL = Path("model.joblib")
DATA = Path("stackoverflow_questions.csv")

MIN_HELD_OUT_MICRO_F1 = 0.43
MIN_LIVE_MICRO_F1 = 0.77
MIN_TAGS = 100


@pytest.fixture(scope="module")
def predictor():
    return load_predictor(MODEL)


def test_held_out_score_recorded_by_training():
    config = joblib.load(MODEL)["config"]
    assert config["test_metrics"]["micro-F1"] >= MIN_HELD_OUT_MICRO_F1


def test_enough_tags(predictor):
    assert len(predictor.tags) >= MIN_TAGS
    assert 0.0 < predictor.threshold < 1.0


def test_live_score_on_dataset(predictor):
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    titles = [r[0] for r in rows]
    true = [[t.strip().lower() for t in r[1:] if t.strip()] for r in rows]
    pred = [list(tags) for tags in predictor.predict(titles)]
    scores = evaluate(true, pred, predictor.tags)
    assert scores["f1"] >= MIN_LIVE_MICRO_F1, scores
