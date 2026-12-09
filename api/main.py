"""Tag prediction API.

Run:  uv run uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from api.predictor import Predictor, load_predictor

MODEL_PATH = os.getenv("MODEL_PATH", "bert_tagger_model")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "256"))

state: dict[str, Predictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # load the model once at startup, not on every request
    state["predictor"] = load_predictor(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Stack Overflow tagger", version="0.1.0", lifespan=lifespan)


ThresholdField = Field(
    default=None, ge=0.0, le=1.0, description="override the model's tuned threshold (omit to use it)"
)


class PredictRequest(BaseModel):
    title: str = Field(min_length=1, examples=["How do I parse JSON in Python?"])
    threshold: float | None = ThresholdField


class PredictResponse(BaseModel):
    title: str
    tags: dict[str, float] = Field(description="predicted tags -> probability, most confident first")


class BatchPredictRequest(BaseModel):
    titles: list[str] = Field(
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        examples=[["How do I parse JSON in Python?", "jQuery click event not firing"]],
    )
    threshold: float | None = ThresholdField


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


@app.get("/", include_in_schema=False)
def root():
    "The root has no content of its own: send visitors to the interactive docs."
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    p = state["predictor"]
    return {"status": "ok", "model_type": p.model_type, "n_tags": len(p.tags), "threshold": p.threshold}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    tags = state["predictor"].predict([req.title], req.threshold)[0]
    return PredictResponse(title=req.title, tags=tags)


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest):
    if any(not t.strip() for t in req.titles):
        raise HTTPException(status_code=422, detail="titles must not be empty")
    results = state["predictor"].predict(req.titles, req.threshold)
    return BatchPredictResponse(predictions=[PredictResponse(title=t, tags=r) for t, r in zip(req.titles, results)])
