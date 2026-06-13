"""WRIP dashboard — Page 6: Semantic Search."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.dashboard.data import get_config, get_qdrant, has_data  # noqa: E402
from src.exceptions import OllamaUnavailableError  # noqa: E402
from src.rag.retriever import Retriever  # noqa: E402

st.set_page_config(page_title="Semantic Search", page_icon="🔍", layout="wide")
st.title("🔍 Semantic Search")

if not has_data():
    st.warning("No processed data found. Run `uv run wrip pipeline` first.")
    st.stop()

st.caption("Search your conversation history by meaning, not keywords.")
question = st.text_input("Search", placeholder="e.g. times we planned a trip together")

if question:
    try:
        retriever = Retriever(get_config(), client=get_qdrant())
        with st.spinner("Searching your conversation history..."):
            results = retriever.retrieve_top_k(question, top_k=10)
    except OllamaUnavailableError:
        st.error("Search is offline — embeddings need Ollama. Run: `ollama serve`")
        st.stop()

    if not results:
        st.info("No matching conversations found. Have you run `uv run wrip embed`?")
    for chunk in results:
        with st.container(border=True):
            st.markdown(
                f"**{chunk.start_time:%Y-%m-%d}** · relevance {chunk.score:.3f} · "
                f"{', '.join(chunk.participants)}"
            )
            preview = chunk.full_text[:600]
            st.text(preview + ("…" if len(chunk.full_text) > 600 else ""))
