"""WRIP dashboard — Page 1: Overview.

Streamlit multipage entry point. Pages 2-8 live in ``pages/`` and are discovered
automatically. This page shows the headline KPIs and the top emotions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is importable when launched via ``streamlit run``.
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import has_data, query  # noqa: E402

st.set_page_config(page_title="WRIP — Overview", page_icon="💬", layout="wide")

st.title("💬 WhatsApp Relationship Intelligence")
st.caption("All processing is local. No data leaves your machine.")

if not has_data():
    st.warning("No processed data found. Run the pipeline first:  `uv run wrip pipeline`")
    st.stop()

kpis = query(
    """
    SELECT
        (SELECT COUNT(*) FROM messages WHERE NOT is_system) AS messages,
        (SELECT COUNT(*) FROM conversations) AS conversations,
        (SELECT COUNT(DISTINCT date_trunc('year', start_time)) FROM conversations) AS years,
        (SELECT AVG(sentiment_score) FROM monthly_sentiment) AS avg_sentiment
    """
).iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Messages", f"{int(kpis['messages']):,}")
c2.metric("Conversations", f"{int(kpis['conversations']):,}")
c3.metric("Years of history", int(kpis["years"]) if kpis["years"] else 0)
avg_sent = kpis["avg_sentiment"]
c4.metric("Avg sentiment", f"{avg_sent:+.2f}" if avg_sent is not None else "—")

st.divider()
st.subheader("Top 5 emotions")
emotions = query("SELECT * FROM emotion_distribution LIMIT 5")
if emotions.empty:
    st.info("No emotion analysis yet. Run `uv run wrip analyze`.")
else:
    for _, row in emotions.iterrows():
        st.write(f"**{row['primary_emotion'].title()}** — {int(row['count'])} conversations")

st.divider()
st.caption("Use the sidebar to explore sentiment, emotions, communication patterns, and AI chat.")
