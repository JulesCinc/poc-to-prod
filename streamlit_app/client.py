"""Thin HTTP client for the tagger API (api/main.py), used by the Streamlit pages.

`http` is anything with requests-style `.get` / `.post` (the `requests` module by default,
a FastAPI TestClient in tests).
"""

from __future__ import annotations

import os

import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
API_MAX_BATCH = 256  # must not exceed the API's MAX_BATCH_SIZE
TIMEOUT = 60


def health(base_url: str = API_URL, http=requests) -> dict:
    r = http.get(f"{base_url}/health", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def predict(title: str, threshold: float | None = None, base_url: str = API_URL, http=requests) -> dict[str, float]:
    "Tags of one title: {tag: probability}, most confident first. threshold=None -> model default."
    r = http.post(f"{base_url}/predict", json={"title": title, "threshold": threshold}, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()["tags"]


def predict_batch(
    titles: list[str], threshold: float | None = None, base_url: str = API_URL, http=requests
) -> list[dict[str, float]]:
    "Tags of many titles, in order. Sent in chunks so any number of titles is accepted."
    out: list[dict[str, float]] = []
    for start in range(0, len(titles), API_MAX_BATCH):
        chunk = titles[start : start + API_MAX_BATCH]
        r = http.post(f"{base_url}/predict/batch", json={"titles": chunk, "threshold": threshold}, timeout=TIMEOUT)
        r.raise_for_status()
        out.extend(p["tags"] for p in r.json()["predictions"])
    return out
