import pandas as pd
import requests
import streamlit as st

import client

st.title("📋 Tag many questions")

source = st.radio("Input", ["Paste titles", "Upload CSV"], horizontal=True)

titles: list[str] = []
if source == "Paste titles":
    text = st.text_area(
        "One title per line",
        height=200,
        placeholder="How do I parse JSON in Python?\njQuery click event not firing",
    )
    titles = [line.strip() for line in text.splitlines() if line.strip()]
else:
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        df_in = pd.read_csv(file)
        default = list(df_in.columns).index("title") if "title" in df_in.columns else 0
        col = st.selectbox("Column containing the titles", df_in.columns, index=default)
        titles = [t.strip() for t in df_in[col].dropna().astype(str) if t.strip()]

st.caption(f"{len(titles)} title(s) ready")

if st.button("Predict tags", type="primary", disabled=not titles):
    try:
        with st.spinner(f"Predicting {len(titles)} titles..."):
            preds = client.predict_batch(titles, st.session_state.get("threshold"))
    except requests.RequestException as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    df = pd.DataFrame(
        {
            "title": titles,
            "tags": [", ".join(p) for p in preds],
            "top_tag": [next(iter(p)) for p in preds],
            "top_probability": [next(iter(p.values())) for p in preds],
        }
    )
    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={"top_probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")},
    )
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
