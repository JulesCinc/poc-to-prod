import requests
import streamlit as st

import client

st.title("🔎 Tag a question")

with st.form("single"):
    title = st.text_input("Question title", placeholder="How do I parse JSON in Python?")
    submitted = st.form_submit_button("Predict tags", type="primary")

if submitted:
    if not title.strip():
        st.warning("Please enter a title.")
        st.stop()
    try:
        with st.spinner("Predicting..."):
            tags = client.predict(title.strip(), st.session_state.get("threshold"))
    except requests.RequestException as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    st.subheader("Predicted tags")
    for tag, prob in tags.items():
        st.progress(prob, text=f"**{tag}** — {prob:.1%}")
