# Stack Overflow tagger — POC to prod

Multi-label tag prediction from a Stack Overflow question title.

## Live demo (Render)

| service | URL |
|---|---|
| **Web UI** (Streamlit) | https://poc-to-prod-api.onrender.com |
| **API** (FastAPI, docs at `/docs`) | https://poc-to-prod.onrender.com |

Both run on Render's free plan: after ~15 min without traffic they go to sleep, and the first visit
takes about a minute to wake them up (if the sidebar says "API unreachable", refresh the page).
Each push to the deployed branch redeploys both services.

| file | role |
|---|---|
| `stackoverflow_questions.csv` | training data: `question;tag1;…;tag5` (4,000 questions) |
| `tag_classifier.ipynb` | baseline TF-IDF + Logistic Regression → `model.joblib` |
| `bert_tagger.ipynb` | BERT fine-tuning on Colab (GPU) → `bert_tagger_model/` |
| `api/` | FastAPI service that serves either model |
| `streamlit_app/` | Streamlit web UI calling the API |
| `tests/` | API tests (run on `model.joblib`, no GPU needed) |

## 1. Train the baseline (TF-IDF + Logistic Regression)

`tag_classifier.ipynb` reads `stackoverflow_questions.csv`, keeps the tags present on at least
`MIN_TAG_COUNT` questions, tunes the model and its threshold, and writes `model.joblib`
(the model served by the API and deployed on Render). To retrain end to end:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace tag_classifier.ipynb
```

(or open it in Jupyter / VS Code and *Run All*). Settings live in the first code cell.

## 1b. Train BERT with checkpoints (Colab)

`bert_tagger.ipynb` mounts Google Drive and writes a **checkpoint at every epoch** to
`MyDrive/poc-to-prod/bert_tagger_checkpoints/` (max 2 kept, the best one is never deleted).
If the Colab session drops, re-run the notebook from the top: training **resumes from the last
checkpoint** (weights, optimizer, scheduler, epoch, early-stopping state).

At the end the best model is **exported** (inference only, ~440 MB) to
`MyDrive/poc-to-prod/bert_tagger_model/` and `MyDrive/poc-to-prod/bert_tagger_model.zip`.

## 2. Hand over the model

Download `bert_tagger_model.zip` from Drive and unzip it at the repo root:

```
bert_tagger_model/
├── config.json          # architecture + tag names
├── model.safetensors    # weights
├── tokenizer files
└── threshold.json       # threshold, tags, max_length, metrics, provenance
```

The model is not committed to git (too large) — Drive/zip is the transfer channel.

## 3. Run the API

```bash
uv sync --extra bert                      # torch + transformers needed for BERT
uv run uvicorn api.main:app --reload      # serves ./bert_tagger_model by default
```

To serve the lightweight baseline instead (no torch needed): `MODEL_PATH=model.joblib uv run uvicorn api.main:app`
(PowerShell: `$env:MODEL_PATH="model.joblib"; uv run uvicorn api.main:app`).

Interactive docs: http://127.0.0.1:8000/docs (the root http://127.0.0.1:8000 redirects there)

| method | route | body | response |
|---|---|---|---|
| GET | `/health` | – | model type, number of tags, threshold |
| POST | `/predict` | `{"title": "...", "threshold": 0.3}` (threshold optional) | `{"title": "...", "tags": {"python": 0.93, "json": 0.71}}` |
| POST | `/predict/batch` | `{"titles": ["...", "..."], "threshold": 0.3}` (max 256, `MAX_BATCH_SIZE`; threshold optional) | `{"predictions": [ {title, tags}, ... ]}` |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"title": "How do I parse JSON in Python?"}'

curl -X POST localhost:8000/predict/batch -H "Content-Type: application/json" \
     -d '{"titles": ["How do I parse JSON in Python?", "jQuery click event not firing"]}'
```

## 4. Web UI (Streamlit)

A small front-end in `streamlit_app/` that calls the API over HTTP (it does not load the model itself).
Start the API first (section 3), then in another terminal:

```bash
uv run streamlit run streamlit_app/app.py   # opens http://localhost:8501
```

- **Single title**: type a question title, see predicted tags with their probabilities.
- **Batch**: paste titles (one per line), upload a CSV (any titles column, or the dataset format, which also
  gives a precision / recall score), or draw a random sample of the dataset; results table + CSV download.
- The sidebar shows the API status and the served model, plus a **threshold slider** (health-bar style)
  that overrides the model's tuned threshold for both pages; "Reset" goes back to the tuned value.

The API address defaults to `http://127.0.0.1:8000`; override with `API_URL`
(PowerShell: `$env:API_URL="http://host:port"`).

## 5. Docker

```bash
docker compose up --build   # API on http://localhost:8000, UI on http://localhost:8501
```

`Dockerfile.api` and `Dockerfile.ui` are the images deployed on Render (they read the `PORT` it injects);
the UI service needs `API_URL` set to the API's URL.

## 6. Tests

```bash
uv run pytest
```
