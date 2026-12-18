"""Prediction logic of api/predictor.py, with a fake model returning fixed probabilities.

No model file is loaded: these tests check the rules (threshold, top-1 always kept, ordering,
batch = single) whatever model is served.
"""

import numpy as np
import pytest

from api.predictor import Predictor, load_predictor, probs_to_tags

TAGS = ["python", "json", "java", "sql"]
PROBS = {
    "parse json in python": [0.90, 0.60, 0.05, 0.10],
    "nothing is confident": [0.20, 0.10, 0.30, 0.05],
}


class FakePredictor(Predictor):
    model_type = "fake"
    tags = TAGS
    threshold = 0.5

    def __init__(self):
        self.calls = 0

    def _predict_proba(self, titles):
        self.calls += 1
        return np.array([PROBS[t] for t in titles])


@pytest.fixture
def model():
    return FakePredictor()


def test_probs_to_tags_threshold_and_top1():
    probs = np.array([[0.9, 0.6, 0.1], [0.2, 0.1, 0.3]])
    out = probs_to_tags(probs, threshold=0.5)
    assert out.tolist() == [[1, 1, 0], [0, 0, 1]]  # row 2: nothing >= 0.5, top-1 kept anyway


def test_probs_to_tags_does_not_modify_input():
    probs = np.array([[0.9, 0.1]])
    probs_to_tags(probs, 0.5)
    assert probs.tolist() == [[0.9, 0.1]]


def test_predict_uses_tuned_threshold(model):
    assert model.predict(["parse json in python"]) == [{"python": 0.9, "json": 0.6}]


def test_always_at_least_top1(model):
    assert model.predict(["nothing is confident"]) == [{"java": 0.3}]


def test_threshold_override(model):
    title = ["parse json in python"]
    assert list(model.predict(title, threshold=1.0)[0]) == ["python"]
    assert len(model.predict(title, threshold=0.0)[0]) == len(TAGS)
    assert model.threshold == 0.5  # an override does not change the tuned value


def test_tags_sorted_most_confident_first(model):
    tags = model.predict(["parse json in python"], threshold=0.0)[0]
    assert list(tags) == ["python", "json", "sql", "java"]


def test_batch_matches_single_and_keeps_order(model):
    titles = ["nothing is confident", "parse json in python"]
    batch = model.predict(titles)
    assert batch == [model.predict([t])[0] for t in titles]


def test_predict_with_all_returns_every_tag(model):
    kept, every = model.predict_with_all(["parse json in python"])
    assert set(every[0]) == set(TAGS)
    assert all(every[0][t] == p for t, p in kept[0].items())


def test_empty_input_skips_the_model(model):
    assert model.predict([]) == []
    assert model.calls == 0


def test_load_predictor_rejects_unknown_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "model.pkl")
