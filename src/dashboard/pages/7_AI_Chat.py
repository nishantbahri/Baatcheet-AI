"""WRIP dashboard — Page 7: AI Chat (streaming RAG)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import get_rag_engine, has_data  # noqa: E402
from src.exceptions import OllamaUnavailableError  # noqa: E402
from src.rag.prompt import Exchange  # noqa: E402

st.set_page_config(page_title="AI Chat", page_icon="🤖", layout="wide")
st.title("🤖 AI Chat")
st.caption("Ask anything about your relationship history. Answers are grounded in your messages.")

if not has_data():
    st.warning("No processed data found. Run `uv run wrip pipeline` first.")
    st.stop()

# Session-scoped history — never persisted to disk (privacy requirement).
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list[dict]: role, content, sources

if st.button("🧹 Clear conversation"):
    st.session_state.chat_history = []
    st.rerun()

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"][:3]:
                    st.markdown(f"**{src['date']}** · {src['participants']}")
                    st.text(src["preview"])

question = st.chat_input("Ask a question…")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    engine = get_rag_engine()
    history = [
        Exchange(question=h["content"], answer=a["content"])
        for h, a in zip(
            [m for m in st.session_state.chat_history if m["role"] == "user"],
            [m for m in st.session_state.chat_history if m["role"] == "assistant"],
            strict=False,
        )
    ]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your conversation history..."):
                sources, stream = engine.stream_answer(question, history=history)
            answer = st.write_stream(stream)
        except OllamaUnavailableError:
            st.error("AI chat is offline. Run: `ollama serve`")
            st.stop()

        source_meta = [
            {
                "date": f"{s.start_time:%Y-%m-%d}",
                "participants": ", ".join(s.participants),
                "preview": s.full_text[:400],
            }
            for s in sources[:3]
        ]
        if source_meta:
            with st.expander("Sources"):
                for src in source_meta:
                    st.markdown(f"**{src['date']}** · {src['participants']}")
                    st.text(src["preview"])

    st.session_state.chat_history.append({"role": "user", "content": question, "sources": []})
    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "sources": source_meta}
    )
