import client
import requests
import streamlit as st
import ui

st.title("⚔️ Compare models")
health = ui.require_api()
names = [m["name"] for m in health["models"]]

if len(names) < 2:
    st.info(
        f"The API serves a single model ({names[0]}). To compare, start it with several models, e.g.\n\n"
        "`MODEL_PATH=bert_tagger_model,model.joblib uv run uvicorn api.main:app`"
    )
    st.stop()

st.caption("Each model uses its own tuned threshold.")


def pick_random() -> None:
    ex = ui.random_examples(1)
    if ex is not None:
        st.session_state["cmp_title"] = ex.iloc[0]["title"]
        st.session_state["cmp_true"] = ex.iloc[0]["true_tags"]


with st.form("compare"):
    st.text_input("Question title", placeholder="How do I parse JSON in Python?", key="cmp_title")
    st.form_submit_button("Fight!", on_click=lambda: st.session_state.update(cmp_true=None))
st.button("🎲 Random question", on_click=pick_random, disabled=ui.load_dataset() is None)

title = st.session_state.get("cmp_title", "").strip()
if title:
    true = st.session_state.get("cmp_true")
    if true:
        st.caption(f"Real tags: {', '.join(true)}")
    for col, name in zip(st.columns(len(names)), names, strict=True):
        with col:
            st.subheader(name)
            try:
                res = client.predict(title, model=name)
            except requests.RequestException as e:
                st.error(f"Prediction failed: {e}")
                continue
            ui.hp_bars(res["tags"], correct=set(true) if true else None)
