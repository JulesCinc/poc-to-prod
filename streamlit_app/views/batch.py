import pandas as pd
import requests
import streamlit as st

import client
import ui

st.title("📋 Tag many questions")
ui.require_api()
model = st.session_state["model"]
threshold = st.session_state.get("threshold")

source = st.radio("Input", ["Paste titles", "Upload CSV", "Dataset sample"], horizontal=True)

# inputs: a list of titles and, when known, the list of true tags of each title
titles: list[str] = []
true_tags: list[list[str]] | None = None

if source == "Paste titles":
    text = st.text_area(
        "One title per line",
        height=200,
        placeholder="How do I parse JSON in Python?\njQuery click event not firing",
    )
    titles = [line.strip() for line in text.splitlines() if line.strip()]

elif source == "Upload CSV":
    file = st.file_uploader("CSV file", type="csv")
    st.caption(
        "Either one row per title (optional tags column, e.g. `python, json`), "
        "or the dataset format (`post_id`, `tag_name`, `title`)."
    )
    if file is not None:
        df_in = pd.read_csv(file)
        if {"post_id", "tag_name", "title"} <= set(df_in.columns):
            grouped = ui.group_long_format(df_in)
            titles, true_tags = grouped["title"].tolist(), grouped["true_tags"].tolist()
            st.caption("Dataset format detected: tags grouped per post.")
        else:
            cols = list(df_in.columns)
            title_col = st.selectbox("Titles column", cols, index=cols.index("title") if "title" in cols else 0)
            others = ["(none)"] + [c for c in cols if c != title_col]
            guess = next((c for c in others if "tag" in c.lower()), "(none)")
            tags_col = st.selectbox("True tags column (optional, for evaluation)", others, index=others.index(guess))
            df_in = df_in.dropna(subset=[title_col])
            df_in = df_in[df_in[title_col].astype(str).str.strip() != ""]
            titles = df_in[title_col].astype(str).str.strip().tolist()
            if tags_col != "(none)":
                true_tags = [ui.parse_tags(c) for c in df_in[tags_col]]

else:  # dataset sample
    if ui.load_dataset() is None:
        st.warning(f"Dataset not found at `{ui.DATA_PATH}`.")
        st.stop()
    n = st.number_input("Number of questions", 1, 1000, 50, step=10)
    if st.button("🎲 Draw a sample") or "batch_sample" not in st.session_state:
        st.session_state["batch_sample"] = ui.random_examples(int(n))
    sample = st.session_state["batch_sample"]
    titles, true_tags = sample["title"].tolist(), sample["true_tags"].tolist()

st.caption(f"{len(titles)} title(s) ready" + (" with their real tags" if true_tags else ""))

if st.button("Predict tags", type="primary", disabled=not titles):
    try:
        with st.spinner(f"Predicting {len(titles)} titles..."):
            preds = client.predict_batch(titles, threshold, model)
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

    if true_tags:
        scores = ui.evaluate(true_tags, [list(p) for p in preds], ui.known_tags(model))
        with st.container(key="scores"):
            st.subheader("Score")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision", f"{scores['precision']:.0%}")
            c2.metric("Recall", f"{scores['recall']:.0%}")
            c3.metric("F1", f"{scores['f1']:.0%}")
            c4.metric("Exact", f"{scores['exact_match']:.0%}")
            st.caption(f"Threshold {threshold:.2f}. Real tags the model does not know are ignored.")
        df.insert(2, "real_tags", [", ".join(t) for t in true_tags])

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={"top_probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")},
    )
    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
