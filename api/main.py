"""Tag prediction API.

Run:  uv run uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs

MODEL_PATH may list several models separated by commas (e.g. "bert_tagger_model,model.joblib"):
each is served under its model type ("bert", "tfidf-logreg"); the first one is the default.
"""

import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from api.predictor import Predictor, load_predictor

MODEL_PATH = os.getenv("MODEL_PATH", "bert_tagger_model")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "256"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tagger")

models: dict[str, Predictor] = {}  # model name -> predictor, default model first


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the models once at startup, not on every request
    for path in (p.strip() for p in MODEL_PATH.split(",") if p.strip()):
        predictor = load_predictor(path)
        models[predictor.model_type] = predictor
        log.info("loaded %s model from %s (%d tags)", predictor.model_type, path, len(predictor.tags))
    yield
    models.clear()


app = FastAPI(title="Stack Overflow tagger", version="0.2.0", lifespan=lifespan)


# ---------------------------------------------------------------- monitoring


class Metrics:
    "In-memory request metrics per route: count, errors, latency (mean and p95 over the last 1000 calls)."

    def __init__(self):
        self.started = time.time()
        self.count: dict[str, int] = defaultdict(int)
        self.errors: dict[str, int] = defaultdict(int)
        self.latencies: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))

    def record(self, route: str, status: int, ms: float) -> None:
        self.count[route] += 1
        self.errors[route] += status >= 400
        self.latencies[route].append(ms)

    def snapshot(self) -> dict:
        routes = {}
        for route, n in sorted(self.count.items()):
            lat = sorted(self.latencies[route])
            routes[route] = {
                "requests": n,
                "errors": self.errors[route],
                "latency_ms_mean": round(sum(lat) / len(lat), 2),
                "latency_ms_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2),
            }
        return {"uptime_s": round(time.time() - self.started, 1), "routes": routes}


metrics = Metrics()


@app.middleware("http")
async def measure(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    route = request.scope.get("route")
    path = route.path if route else "other"  # group unknown URLs together
    metrics.record(f"{request.method} {path}", response.status_code, ms)
    log.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, ms)
    return response


# ---------------------------------------------------------------- schemas

ThresholdField = Field(
    default=None, ge=0.0, le=1.0, description="override the model's tuned threshold (omit to use it)"
)
ModelField = Field(default=None, description="model name from /health (omit for the default model)")
IncludeAllField = Field(default=False, description="also return the probability of every tag in `all_tags`")


class PredictRequest(BaseModel):
    title: str = Field(min_length=1, examples=["How do I parse JSON in Python?"])
    threshold: float | None = ThresholdField
    model: str | None = ModelField
    include_all: bool = IncludeAllField


class PredictResponse(BaseModel):
    title: str
    tags: dict[str, float] = Field(description="predicted tags -> probability, most confident first")
    all_tags: dict[str, float] | None = Field(default=None, description="every tag -> probability (if include_all)")
    model: str


class BatchPredictRequest(BaseModel):
    titles: list[str] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        examples=[["How do I parse JSON in Python?", "jQuery click event not firing"]],
    )
    threshold: float | None = ThresholdField
    model: str | None = ModelField
    include_all: bool = IncludeAllField


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


def get_model(name: str | None) -> tuple[str, Predictor]:
    if name is None:
        name = next(iter(models))
    if name not in models:
        raise HTTPException(status_code=404, detail=f"unknown model {name!r}, available: {list(models)}")
    return name, models[name]


def run(titles: list[str], threshold, model, include_all) -> list[PredictResponse]:
    name, predictor = get_model(model)
    kept, every = predictor.predict_with_all(titles, threshold)
    return [
        PredictResponse(title=t, tags=k, all_tags=e if include_all else None, model=name)
        for t, k, e in zip(titles, kept, every, strict=True)
    ]


# ---------------------------------------------------------------- routes


@app.get("/", include_in_schema=False)
def root():
    "The root has no content of its own: send visitors to the interactive docs."
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    name, default = get_model(None)
    return {
        "status": "ok",
        # default model, kept at the top level for backward compatibility
        "model_type": name,
        "n_tags": len(default.tags),
        "threshold": default.threshold,
        "models": [
            {"name": n, "n_tags": len(p.tags), "threshold": p.threshold, "tags": p.tags} for n, p in models.items()
        ],
    }


@app.get("/metrics")
def get_metrics():
    "Request count, errors and latency per route since startup."
    return metrics.snapshot()


@app.post("/predict", response_model=PredictResponse, response_model_exclude_none=True)
def predict(req: PredictRequest):
    return run([req.title], req.threshold, req.model, req.include_all)[0]


@app.post("/predict/batch", response_model=BatchPredictResponse, response_model_exclude_none=True)
def predict_batch(req: BatchPredictRequest):
    if any(not t.strip() for t in req.titles):
        raise HTTPException(status_code=422, detail="titles must not be empty")
    return BatchPredictResponse(predictions=run(req.titles, req.threshold, req.model, req.include_all))
