"""WRIP dashboard — Page 8: Settings & status."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import httpx
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dataclasses import asdict  # noqa: E402

from src.dashboard.data import get_config  # noqa: E402

st.set_page_config(page_title="Settings", page_icon="⚙️", layout="wide")
st.title("⚙️ Settings & Status")

config = get_config()

st.subheader("Ollama model status")
try:
    resp = httpx.get(f"{config.ollama.base_url.rstrip('/')}/api/tags", timeout=5.0)
    resp.raise_for_status()
    names = {m["name"] for m in resp.json().get("models", [])}
    for model in (config.ollama.embed_model, config.ollama.llm_model):
        present = any(model in n for n in names)
        st.write(("✅ " if present else "❌ ") + model)
    if not names:
        st.info("Ollama is running but no models are pulled yet.")
except httpx.HTTPError:
    st.error("Ollama is unreachable. Run: `ollama serve`")

st.divider()
st.subheader("Data freshness")
for name in ["messages.parquet", "conversations.parquet", "emotions.parquet"]:
    path = config.paths.processed_dir / name
    if path.is_file():
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        st.write(f"📄 **{name}** — updated {mtime:%Y-%m-%d %H:%M}")
    else:
        st.write(f"⬜ **{name}** — not generated yet")

st.divider()
st.subheader("Re-run pipeline")
st.caption("Run from a terminal so you can watch progress:")
st.code("uv run wrip pipeline          # incremental\nuv run wrip pipeline --reset  # full rebuild")
if st.button("🔄 Refresh dashboard caches"):
    st.cache_resource.clear()
    st.success("Caches cleared. Navigate to any page to reload fresh data.")

st.divider()
st.subheader("Active configuration")
display = {
    "paths": {k: str(v) for k, v in asdict(config.paths).items()},
    "chunking": asdict(config.chunking),
    "ollama": asdict(config.ollama),
    "qdrant": asdict(config.qdrant),
    "rag": asdict(config.rag),
    "analytics": {k: str(v) for k, v in asdict(config.analytics).items()},
}
st.json(display)
