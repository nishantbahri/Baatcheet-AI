"""Unit tests for RAG prompt assembly and token budgeting (no Ollama/Qdrant)."""

from __future__ import annotations

from datetime import datetime

from src.rag.prompt import (
    SYSTEM_PROMPT,
    Exchange,
    RetrievedChunk,
    assemble_context,
    build_rag_prompt,
)


def _chunk(text: str, day: int = 1, score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        conversation_id=f"c{day}",
        full_text=text,
        start_time=datetime(2024, 1, day, 12, 0),
        score=score,
        participants=["Alice", "Bob"],
    )


def test_assemble_context_includes_dates() -> None:
    ctx = assemble_context([_chunk("hello world", day=5)], context_window=8000)
    assert "2024-01-05" in ctx
    assert "hello world" in ctx


def test_assemble_context_respects_budget() -> None:
    big = "word " * 1000  # ~1250 tokens
    chunks = [_chunk(big, day=d) for d in range(1, 6)]
    ctx = assemble_context(chunks, context_window=1300)
    # Budget only admits the first chunk.
    assert ctx.count("---") == 0


def test_assemble_context_keeps_at_least_one_chunk() -> None:
    big = "word " * 5000
    ctx = assemble_context([_chunk(big)], context_window=10)
    assert ctx  # never returns empty when a chunk exists


def test_build_prompt_contains_system_and_question() -> None:
    prompt = build_rag_prompt("When did we argue?", [_chunk("some text")], context_window=8000)
    assert SYSTEM_PROMPT in prompt
    assert "User question: When did we argue?" in prompt


def test_build_prompt_includes_history() -> None:
    history = [Exchange(question="Q1", answer="A1")]
    prompt = build_rag_prompt("follow up", [_chunk("text")], context_window=8000, history=history)
    assert "Q1" in prompt
    assert "A1" in prompt


def test_build_prompt_limits_history_to_three() -> None:
    history = [Exchange(question=f"Q{i}", answer=f"A{i}") for i in range(1, 6)]
    prompt = build_rag_prompt("now", [_chunk("text")], context_window=8000, history=history)
    assert "Q5" in prompt
    assert "Q1" not in prompt  # only the last 3 exchanges are kept
