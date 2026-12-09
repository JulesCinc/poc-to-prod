import pandas as pd
import requests
import streamlit as st

import client
import ui

st.title("📊 API stats")
ui.require_api()

try:
    m = client.metrics()
except requests.RequestException as e:
    st.error(f"Could not read /metrics: {e}")
    st.stop()

minutes, seconds = divmod(int(m["uptime_s"]), 60)
hours, minutes = divmod(minutes, 60)
total = sum(r["requests"] for r in m["routes"].values())
errors = sum(r["errors"] for r in m["routes"].values())

c1, c2, c3 = st.columns(3)
c1.metric("Uptime", f"{hours}h{minutes:02d}m{seconds:02d}s")
c2.metric("Requests", total)
c3.metric("Errors", errors)

if m["routes"]:
    df = pd.DataFrame.from_dict(m["routes"], orient="index").rename_axis("route").reset_index()
    st.dataframe(df, hide_index=True, width="stretch")
st.caption("Since the API started. Latency in ms; p95 over the last 1000 calls per route.")
st.button("Refresh")
