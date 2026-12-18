"""Integration tests: real components wired together in-process (API + model.joblib, UI client + API).

They use the lightweight TF-IDF model so they need no GPU / torch.
"""

import os

# must be set before api.main is imported: the app reads MODEL_PATH at import time
os.environ["MODEL_PATH"] = "model.joblib"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture(scope="session")
def api():
    "The real API app with model.joblib loaded (`with` runs the startup event that loads the model)."
    with TestClient(app) as c:
        yield c
