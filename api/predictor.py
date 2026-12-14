"""Load a saved tag classifier and predict tags for question titles.

Two kinds of saved models are supported, chosen from MODEL_PATH:
- a folder (e.g. `bert_tagger_model/`) -> fine-tuned BERT exported by bert_tagger.ipynb
- a `.joblib` file (e.g. `model.joblib`) -> TF-IDF + LogReg exported by tag_classifier.ipynb

Both apply the same prediction rule as in the notebooks: probability >= tuned threshold,
and always at least the top-1 tag.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def probs_to_tags(probs: np.ndarray, threshold: float) -> np.ndarray:
    "Binary predictions: probs >= threshold, but always at least the top-1 tag per row."
    pred = (probs >= threshold).astype(int)
    pred[np.arange(len(pred)), probs.argmax(axis=1)] = 1
    return pred


class Predictor:
    "Common interface: subclasses implement `_predict_proba(titles) -> (n_titles, n_tags) array`."

    model_type: str
    tags: list[str]
    threshold: float

    def _predict_proba(self, titles: list[str]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, titles: list[str], threshold: float | None = None) -> list[dict[str, float]]:
        """Return one {tag: probability} dict per title, most confident tag first.

        `threshold` overrides the model's tuned threshold (None = use the tuned one).
        """
        return self.predict_with_all(titles, threshold)[0]

    def predict_with_all(
        self, titles: list[str], threshold: float | None = None
    ) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        "Like `predict`, plus the probability of every tag (most confident first) for each title."
        if not titles:
            return [], []
        probs = self._predict_proba(titles)
        preds = probs_to_tags(probs, self.threshold if threshold is None else threshold)

        def to_dict(p: np.ndarray, idx) -> dict[str, float]:
            return dict(sorted(((self.tags[j], round(float(p[j]), 3)) for j in idx), key=lambda kv: -kv[1]))

        kept = [to_dict(p, np.flatnonzero(row)) for p, row in zip(probs, preds, strict=True)]
        every = [to_dict(p, range(len(self.tags))) for p in probs]
        return kept, every


class BertPredictor(Predictor):
    model_type = "bert"

    def __init__(self, model_dir: Path, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        cfg = json.loads((model_dir / "threshold.json").read_text(encoding="utf-8"))
        self.tags = cfg["tags"]
        self.threshold = float(cfg["threshold"])
        self.max_length = int(cfg["max_length"])
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()

    def _predict_proba(self, titles: list[str]) -> np.ndarray:
        out = []
        with self._torch.no_grad():
            # mini-batches so a large request does not blow up memory
            for start in range(0, len(titles), self.batch_size):
                enc = self.tokenizer(
                    titles[start : start + self.batch_size],
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out.append(self._torch.sigmoid(self.model(**enc).logits).cpu().numpy())
        return np.concatenate(out)


class SklearnPredictor(Predictor):
    model_type = "tfidf-logreg"

    def __init__(self, path: Path):
        import joblib

        artifact = joblib.load(path)
        self.pipeline = artifact["pipeline"]
        self.tags = list(artifact["mlb"].classes_)
        self.threshold = float(artifact["threshold"])

    def _predict_proba(self, titles: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(titles)


def load_predictor(path: str | Path) -> Predictor:
    path = Path(path)
    if path.is_dir():
        return BertPredictor(path)
    if path.suffix == ".joblib":
        return SklearnPredictor(path)
    raise FileNotFoundError(f"No model found at {path} (expected a BERT folder or a .joblib file)")
