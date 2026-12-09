"""Streamlit front-end for the Stack Overflow tagger. Talks to the FastAPI service over HTTP.

Run (API must be running, see README):  uv run streamlit run streamlit_app/app.py
"""

from pathlib import Path

import requests
import streamlit as st

import client

st.set_page_config(page_title="Stack Overflow tagger", page_icon="🏷️")
st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>")


def hp_color(value: float) -> str:
    "RPG health-bar colour: green when high, yellow in the middle, red when low."
    return "#38b838" if value > 0.5 else "#e8c020" if value > 0.2 else "#e03030"


def threshold_widget(model_threshold: float) -> None:
    """Slider styled as a health bar; stores the chosen threshold in st.session_state["threshold"],
    which the pages send to the API."""
    st.session_state.setdefault("threshold", model_threshold)
    value = st.session_state["threshold"]
    # colour of the bar follows the value, like a health bar
    st.html(f"<style>:root {{ --hp-slider: {hp_color(value)}; }}</style>")
    with st.container(key="hp_box"):
        st.slider("Threshold", 0.0, 1.0, step=0.01, key="threshold", format="%.2f")
        st.markdown('<div class="hp-ends"><span>◀ more tags</span><span>fewer tags ▶</span></div>', unsafe_allow_html=True)
        st.button(
            f"Reset ({model_threshold:.2f})",
            key="hp_reset",
            disabled=value == model_threshold,
            on_click=lambda: st.session_state.update(threshold=model_threshold),
        )

with st.sidebar:
    st.caption(f"API: `{client.API_URL}`")
    try:
        h = client.health()
        st.success("API online")
        st.write(f"**Model:** {h['model_type']}  \n**Tags:** {h['n_tags']}")
        threshold_widget(round(h["threshold"], 2))
    except requests.RequestException as e:
        st.error(f"API unreachable: {e.__class__.__name__}")
        st.caption("Start it with `uv run uvicorn api.main:app`, or set `API_URL`.")

pg = st.navigation(
    [
        st.Page("views/single.py", title="Single title", default=True),
        st.Page("views/batch.py", title="Batch"),
    ]
)
pg.run()
