"""WRIP dashboard — Page 4: Communication patterns."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import has_data, query  # noqa: E402

st.set_page_config(page_title="Communication", page_icon="📨", layout="wide")
st.title("📨 Communication Patterns")

if not has_data():
    st.warning("No processed data found. Run `uv run wrip pipeline` first.")
    st.stop()

_DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.subheader("Message activity heatmap (hour x weekday)")
heat = query(
    """
    SELECT dayname(timestamp) AS weekday,
           extract(hour FROM timestamp) AS hour,
           COUNT(*) AS messages
    FROM messages
    WHERE NOT is_system
    GROUP BY 1, 2
    """
)
if heat.empty:
    st.info("No messages to plot.")
else:
    pivot = heat.pivot(index="weekday", columns="hour", values="messages").reindex(_DAY_ORDER)
    fig = px.imshow(
        pivot,
        labels={"x": "Hour of day", "y": "Weekday", "color": "Messages"},
        aspect="auto",
        color_continuous_scale="Blues",
    )
    st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Median response time")
    rt = query(
        """
        SELECT responder, median(median_response_minutes) AS median_minutes
        FROM response_times
        GROUP BY 1
        ORDER BY 2
        """
    )
    if rt.empty:
        st.info("No response-time data.")
    else:
        fig = px.bar(rt, x="responder", y="median_minutes", labels={"median_minutes": "Minutes"})
        st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Who starts conversations")
    init = query("SELECT * FROM initiation_rate")
    if init.empty:
        st.info("No initiation data.")
    else:
        fig = px.pie(init, names="initiator", values="conversations_started", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)
