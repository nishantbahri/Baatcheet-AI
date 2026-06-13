"""WRIP dashboard — Page 2: Sentiment Trends."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import has_data, query  # noqa: E402

st.set_page_config(page_title="Sentiment Trends", page_icon="📈", layout="wide")
st.title("📈 Sentiment Trends")

if not has_data():
    st.warning("No processed data found. Run `uv run wrip pipeline` first.")
    st.stop()

df = query("SELECT * FROM monthly_sentiment ORDER BY month")
if df.empty:
    st.info("No sentiment data yet. Run `uv run wrip analyze`.")
    st.stop()

df["month"] = df["month"].astype("datetime64[ns]")
df["year"] = df["month"].dt.year
years = sorted(df["year"].unique())
selected = st.selectbox("Year", ["All"] + [str(y) for y in years])
view_df = df if selected == "All" else df[df["year"] == int(selected)]

view_df = view_df.sort_values("month").copy()
view_df["rolling_30d"] = view_df["sentiment_score"].rolling(window=2, min_periods=1).mean()

fig = px.line(
    view_df,
    x="month",
    y=["sentiment_score", "rolling_30d"],
    labels={"value": "Sentiment (-1…+1)", "month": "Month", "variable": "Series"},
    title="Monthly sentiment with rolling average",
)
fig.add_hline(y=0, line_dash="dot", line_color="gray")
st.plotly_chart(fig, use_container_width=True)

st.caption("Sentiment score: positive = +1, neutral = 0, negative = -1, averaged per month.")
