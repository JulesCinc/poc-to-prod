"""Thin HTTP client for the tagger API (api/main.py), used by the Streamlit pages.

`http` is anything with requests-style `.get` / `.post` (the `requests` module by default,
a FastAPI TestClient in tests).
"""

from __future__ import annotations

import os

import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_MAX_BATCH = 256  # must not exceed the API's MAX_BATCH_SIZE
# generous: a free Render instance can take ~1 min to wake up
TIMEOUT = float(os.getenv("API_TIMEOUT", "120"))


def _get(path: str, base_url: str, http) -> dict:
    r = http.get(f"{base_url}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _post(path: str, payload: dict, base_url: str, http) -> dict:
    payload = {k: v for k, v in payload.items() if v is not None}  # omitted = API default
    r = http.post(f"{base_url}{path}", json=payload, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def health(base_url: str = API_URL, http=requests) -> dict:
    return _get("/health", base_url, http)


def metrics(base_url: str = API_URL, http=requests) -> dict:
    return _get("/metrics", base_url, http)


def predict(
    title: str,
    threshold: float | None = None,
    model: str | None = None,
    include_all: bool = False,
    base_url: str = API_URL,
    http=requests,
) -> dict:
    """Prediction for one title: {"tags": {tag: prob}, "model": ..., "all_tags": {...} if include_all}.
    threshold / model = None -> the API's defaults."""
    payload = {"title": title, "threshold": threshold, "model": model, "include_all": include_all}
    return _post("/predict", payload, base_url, http)


def predict_batch(
    titles: list[str],
    threshold: float | None = None,
    model: str | None = None,
    base_url: str = API_URL,
    http=requests,
) -> list[dict[str, float]]:
    "Tags of many titles, in order. Sent in chunks so any number of titles is accepted."
    out: list[dict[str, float]] = []
    for start in range(0, len(titles), API_MAX_BATCH):
        payload = {"titles": titles[start : start + API_MAX_BATCH], "threshold": threshold, "model": model}
        out.extend(p["tags"] for p in _post("/predict/batch", payload, base_url, http)["predictions"])
    return out
