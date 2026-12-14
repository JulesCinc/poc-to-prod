"""Shared UI pieces for the Streamlit pages: health bars, dataset examples, evaluation, typewriter.

Kept free of API calls so the pure helpers can be unit-tested.
"""

from __future__ import annotations

import html
import os
import random
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_PATH = Path(os.getenv("DATA_PATH", Path(__file__).resolve().parent.parent / "stackoverflow_posts.csv"))


# ---------------------------------------------------------------- health bars


def hp_color(value: float) -> str:
    "RPG health-bar colour: green when high, yellow in the middle, red when low."
    return "#38b838" if value > 0.5 else "#e8c020" if value > 0.2 else "#e03030"


def hp_bars(tags: dict[str, float], muted: bool = False, correct: set[str] | None = None) -> None:
    """One labelled health bar per tag. `muted` = grey bars (tags under the threshold).
    `correct` = true tags: a ✓ / ✗ is shown when known."""
    rows = []
    for tag, prob in tags.items():
        mark = "" if correct is None else (" ✓" if tag in correct else " ✗")
        color = "#a8a898" if muted else hp_color(prob)
        fill = f"width:{prob * 100:.1f}%;background:{color}"
        rows.append(
            f'<div class="hp-row{" hp-muted" if muted else ""}">'
            f'<div class="hp-label"><span>{html.escape(tag)}{mark}</span><span>{prob:.0%}</span></div>'
            f'<div class="hp-track"><div class="hp-fill" style="{fill}"></div></div>'
            "</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def typewriter(text: str, delay: float = 0.015) -> None:
    "Write text letter by letter, like an RPG dialogue box."

    def letters():
        for ch in text:
            yield ch
            time.sleep(delay)

    st.write_stream(letters())


# ---------------------------------------------------------------- dataset examples


@st.cache_data
def load_dataset(path: str = str(DATA_PATH)) -> pd.DataFrame | None:
    "One row per question: title + list of true tags. None if the CSV is not available."
    if not Path(path).exists():
        return None
    return group_long_format(pd.read_csv(path))


def group_long_format(df: pd.DataFrame) -> pd.DataFrame:
    "Dataset format (one row per post and tag) -> one row per post with a list of tags."
    return (
        df.sort_values(["post_id", "tag_position"] if "tag_position" in df else ["post_id"])
        .groupby("post_id", sort=False)
        .agg(title=("title", "first"), true_tags=("tag_name", list))
        .reset_index(drop=True)
    )


def random_examples(n: int, seed: int | None = None) -> pd.DataFrame | None:
    df = load_dataset()
    if df is None:
        return None
    return df.sample(n=min(n, len(df)), random_state=seed if seed is not None else random.randrange(10**6))


# ---------------------------------------------------------------- evaluation


def parse_tags(cell) -> list[str]:
    "'python, json' / 'python;json' / 'python|json' / 'python json' -> ['python', 'json']"
    if not isinstance(cell, str):
        return []
    return [t for t in re.split(r"[,;|\s]+", cell.strip().lower()) if t]


def evaluate(true: list[list[str]], pred: list[list[str]], known_tags: list[str]) -> dict:
    """Micro precision / recall / F1 and exact-match ratio over all titles.
    True tags the model cannot predict (not in `known_tags`) are ignored."""
    known = set(known_tags)
    tp = fp = fn = exact = 0
    for t, p in zip(true, pred, strict=True):
        t, p = set(t) & known, set(p)
        tp += len(t & p)
        fp += len(p - t)
        fn += len(t - p)
        exact += t == p
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "exact_match": exact / len(true) if true else 0.0}


# ---------------------------------------------------------------- page helpers


def require_api() -> dict:
    "Health info stored by app.py; stops the page with a message when the API is down."
    if "health" not in st.session_state:
        st.info("The API is not reachable: see the sidebar.")
        st.stop()
    return st.session_state["health"]


def known_tags(model: str) -> list[str]:
    return next(m["tags"] for m in st.session_state["health"]["models"] if m["name"] == model)
