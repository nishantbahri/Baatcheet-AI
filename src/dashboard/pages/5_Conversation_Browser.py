"""WRIP dashboard — Page 5: Conversation Browser."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import has_data, query  # noqa: E402

st.set_page_config(page_title="Conversation Browser", page_icon="🗂️", layout="wide")
st.title("🗂️ Conversation Browser")

if not has_data():
    st.warning("No processed data found. Run `uv run wrip pipeline` first.")
    st.stop()

df = query(
    """
    SELECT c.conversation_id,
           c.start_time,
           c.message_count,
           c.duration_minutes,
           COALESCE(e.sentiment, 'n/a') AS sentiment,
           COALESCE(e.primary_emotion, 'n/a') AS primary_emotion,
           COALESCE(e.summary, '') AS summary,
           c.full_text
    FROM conversations c
    LEFT JOIN emotions e USING (conversation_id)
    ORDER BY c.start_time DESC
    """
)
if df.empty:
    st.info("No conversations to browse.")
    st.stop()

sentiments = ["All", *sorted(s for s in df["sentiment"].unique() if s != "n/a")]
choice = st.selectbox("Filter by sentiment", sentiments)
filtered = df if choice == "All" else df[df["sentiment"] == choice]

st.caption(f"{len(filtered)} conversations")
st.dataframe(
    filtered[["start_time", "message_count", "duration_minutes", "sentiment", "primary_emotion"]],
    use_container_width=True,
    hide_index=True,
)

st.divider()
labels = {
    f"{rec['start_time']:%Y-%m-%d %H:%M} · {rec['primary_emotion']} ({rec['message_count']} msgs)": str(
        rec["conversation_id"]
    )
    for rec in filtered.to_dict("records")
}
selected_label = st.selectbox("Expand a conversation", list(labels))
if selected_label:
    cid = labels[selected_label]
    row = filtered[filtered["conversation_id"] == cid].iloc[0]
    if row["summary"]:
        st.info(f"**AI summary:** {row['summary']}")
    st.text_area("Full text", row["full_text"], height=300)
