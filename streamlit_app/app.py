"""Streamlit front-end for the Stack Overflow tagger. Talks to the FastAPI service over HTTP.

Run (API must be running, see README):  uv run streamlit run streamlit_app/app.py
"""

from pathlib import Path

import client
import requests
import streamlit as st
from ui import hp_color

st.set_page_config(page_title="Stack Overflow tagger", page_icon="🏷️")
st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>")


def model_info(name: str) -> dict:
    return next(m for m in st.session_state["health"]["models"] if m["name"] == name)


def reset_threshold() -> None:
    "Back to the selected model's tuned threshold (also called when the model changes)."
    st.session_state["threshold"] = round(model_info(st.session_state["model"])["threshold"], 2)


def threshold_widget(model_threshold: float) -> None:
    """Slider styled as a health bar; stores the chosen threshold in st.session_state["threshold"],
    which the pages send to the API."""
    st.session_state.setdefault("threshold", model_threshold)
    value = st.session_state["threshold"]
    # colour of the bar follows the value, like a health bar
    st.html(f"<style>:root {{ --hp-slider: {hp_color(value)}; }}</style>")
    with st.container(key="hp_box"):
        st.slider("Threshold", 0.0, 1.0, step=0.01, key="threshold", format="%.2f")
        st.markdown(
            '<div class="hp-ends"><span>◀ more tags</span><span>fewer tags ▶</span></div>', unsafe_allow_html=True
        )
        st.button(
            f"Reset ({model_threshold:.2f})",
            key="hp_reset",
            disabled=value == model_threshold,
            on_click=reset_threshold,
        )


with st.sidebar:
    st.caption(f"API: `{client.API_URL}`")
    try:
        st.session_state["health"] = h = client.health()
        st.success("API online")
        names = [m["name"] for m in h["models"]]
        if st.session_state.get("model") not in names:
            st.session_state["model"] = names[0]
            st.session_state.pop("threshold", None)
        if len(names) > 1:
            st.selectbox("Model", names, key="model", on_change=reset_threshold)
        info = model_info(st.session_state["model"])
        st.write(f"**Model:** {info['name']}  \n**Tags:** {info['n_tags']}")
        threshold_widget(round(info["threshold"], 2))
    except requests.RequestException as e:
        st.session_state.pop("health", None)
        st.error(f"API unreachable: {e.__class__.__name__}")
        st.caption("Start it with `uv run uvicorn api.main:app`, or set `API_URL`.")

pg = st.navigation(
    [
        st.Page("views/single.py", title="Single title", default=True),
        st.Page("views/batch.py", title="Batch"),
        st.Page("views/compare.py", title="Compare"),
        st.Page("views/stats.py", title="Stats"),
    ]
)
pg.run()
