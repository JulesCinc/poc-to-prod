import requests
import streamlit as st

import client
import ui

st.title("🔎 Tag a question")
ui.require_api()
model = st.session_state["model"]
threshold = st.session_state.get("threshold")


def pick_random() -> None:
    ex = ui.random_examples(1)
    if ex is not None:
        st.session_state["single_title"] = ex.iloc[0]["title"]
        st.session_state["single_true"] = ex.iloc[0]["true_tags"]
        st.session_state["single_go"] = True


def typed() -> None:
    st.session_state["single_true"] = None  # a typed title has no known answer
    st.session_state["single_go"] = True


with st.form("single"):
    st.text_input("Question title", placeholder="How do I parse JSON in Python?", key="single_title")
    st.form_submit_button("Predict tags", on_click=typed)
st.button("🎲 Random question", on_click=pick_random, disabled=ui.load_dataset() is None)

fresh = st.session_state.pop("single_go", False)
previous = st.session_state.get("single_result")
# threshold or model changed since the last prediction -> refresh it quietly
stale = previous is not None and (previous["threshold"], previous["model"]) != (threshold, model)
title = st.session_state.get("single_title", "").strip() if fresh else (previous or {}).get("title", "")

if fresh or stale:
    if not title:
        st.warning("Please enter a title.")
        st.stop()
    try:
        with st.spinner("Predicting..."):
            res = client.predict(title, threshold, model, include_all=True)
    except requests.RequestException as e:
        st.error(f"Prediction failed: {e}")
        st.stop()
    st.session_state["single_result"] = {"title": title, **res, "threshold": threshold}
    if fresh:
        st.session_state.setdefault("history", []).insert(
            0, {"title": title, "tags": ", ".join(res["tags"]), "model": res["model"], "threshold": threshold}
        )

result = st.session_state.get("single_result")
if result:
    true = st.session_state.get("single_true")
    tags = result["tags"]
    with st.container(key="dialog"):
        msg = f"▶ {len(tags)} tag{'s' if len(tags) > 1 else ''} found: {', '.join(tags)}."
        if true:
            msg += f" Real tags: {', '.join(true)}."
        if fresh:
            ui.typewriter(msg)
        else:
            st.write(msg)

    st.subheader("Predicted tags")
    ui.hp_bars(tags, correct=set(true) if true else None)
    others = {t: p for t, p in result["all_tags"].items() if t not in tags}
    with st.expander(f"Below the threshold ({len(others)})"):
        ui.hp_bars(others, muted=True)

history = st.session_state.get("history", [])
if history:
    with st.container(key="journal"):
        st.subheader("Journal")
        st.dataframe(history[:10], hide_index=True, width="stretch")
        if st.button("Clear journal"):
            st.session_state["history"] = []
            st.rerun()
