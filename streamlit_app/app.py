"""Streamlit front-end for the Stack Overflow tagger. Talks to the FastAPI service over HTTP.

Run (API must be running, see README):  uv run streamlit run streamlit_app/app.py
"""

from pathlib import Path

import requests
import streamlit as st

import client

st.set_page_config(page_title="Stack Overflow tagger", page_icon="🏷️")
st.html(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>")

with st.sidebar:
    st.caption(f"API: `{client.API_URL}`")
    try:
        h = client.health()
        st.success("API online")
        st.write(f"**Model:** {h['model_type']}  \n**Tags:** {h['n_tags']}  \n**Threshold:** {h['threshold']:.2f}")
    except requests.RequestException as e:
        st.error(f"API unreachable: {e.__class__.__name__}")
        st.caption("Start it with `uv run uvicorn api.main:app`, or set `API_URL`.")

pg = st.navigation(
    [
        st.Page("pages/single.py", title="Single title", icon="🔎", default=True),
        st.Page("pages/batch.py", title="Batch", icon="📋"),
    ]
)
pg.run()
