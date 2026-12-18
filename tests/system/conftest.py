"""System tests: the real Docker stack (docker compose up), reached over real HTTP.

Not part of the default `pytest` run. Start the stack, then run them explicitly:

    docker compose up --build -d
    uv run pytest tests/system

API_URL / UI_URL point them at another deployment (e.g. the Render URLs).
"""

import os
import time

import pytest
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
UI_URL = os.getenv("UI_URL", "http://localhost:8501").rstrip("/")
STARTUP_TIMEOUT = float(os.getenv("STARTUP_TIMEOUT", "120"))


def wait_until_up(url: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while True:
        try:
            if requests.get(url, timeout=5).ok:
                return
        except requests.ConnectionError:
            pass
        if time.monotonic() > deadline:
            pytest.fail(f"{url} not reachable after {STARTUP_TIMEOUT:.0f}s: is the stack running?")
        time.sleep(2)


@pytest.fixture(scope="session")
def api_url():
    wait_until_up(f"{API_URL}/health")
    return API_URL


@pytest.fixture(scope="session")
def ui_url():
    wait_until_up(f"{UI_URL}/_stcore/health")
    return UI_URL
