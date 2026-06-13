"""WRIP dashboard — Page 3: Emotion Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import has_data, query  # noqa: E402

st.set_page_config(page_title="Emotion Analysis", page_icon="🎭", layout="wide")
st.title("🎭 Emotion Analysis")

if not has_data():
    st.warning("No processed data found. Run `uv run wrip pipeline` first.")
    st.stop()

dist = query("SELECT * FROM emotion_distribution")
scores = query("SELECT * FROM monthly_scores ORDER BY month")

if dist.empty and scores.empty:
    st.info("No emotion data yet. Run `uv run wrip analyze`.")
    st.stop()

left, right = st.columns(2)

with left:
    st.subheader("Emotion distribution")
    if dist.empty:
        st.info("No emotions to show.")
    else:
        fig = px.pie(dist, names="primary_emotion", values="count", hole=0.5)
        st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Monthly relationship scores")
    if scores.empty:
        st.info("No scores to show.")
    else:
        scores["month"] = scores["month"].astype("datetime64[ns]")
        fig = px.area(
            scores,
            x="month",
            y=["affection_score", "conflict_score", "support_score"],
            labels={"value": "Score (0-10)", "month": "Month", "variable": "Metric"},
        )
        st.plotly_chart(fig, use_container_width=True)
