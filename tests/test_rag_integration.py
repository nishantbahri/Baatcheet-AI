"""Integration test for the RAG engine — requires local Ollama + Qdrant.

Run with: ``uv run pytest -m integration``. Assumes the embed step has populated
the configured Qdrant collection (e.g. via ``uv run wrip pipeline``).
"""

from __future__ import annotations

import pytest

from src.config import load_config
from src.rag.chain import RagEngine


@pytest.mark.integration
def test_rag_returns_nonempty_answer() -> None:
    config = load_config()
    engine = RagEngine(config)
    response = engine.answer("What do we usually talk about?")
    assert isinstance(response.answer, str)
    assert response.answer.strip()
