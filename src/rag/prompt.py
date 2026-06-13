"""RAG prompt construction: system prompt, context assembly, and token budget."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

SYSTEM_PROMPT = """You are a thoughtful relationship analyst with access to excerpts from a \
private WhatsApp conversation. Answer the user's question using ONLY the conversation excerpts \
provided below. If the answer is not in the excerpts, say so clearly. Be empathetic and specific. \
Do not invent events or emotions not in the text."""

_CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class RetrievedChunk:
    """A single conversation chunk retrieved for RAG.

    Attributes:
        conversation_id: Source conversation id.
        full_text: Assembled conversation text.
        start_time: Conversation start time, used for dating and recency.
        score: Final ranking score (relevance x recency weight).
        participants: Distinct participants in the conversation.
    """

    conversation_id: str
    full_text: str
    start_time: datetime
    score: float
    participants: list[str]


@dataclass(frozen=True)
class Exchange:
    """One prior question/answer turn kept in session memory."""

    question: str
    answer: str


def _estimate_tokens(text: str) -> int:
    """Estimate token count from character length."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def assemble_context(chunks: list[RetrievedChunk], context_window: int) -> str:
    """Concatenate retrieved chunks (with date metadata) within a token budget.

    Args:
        chunks: Retrieved chunks, most relevant first.
        context_window: Maximum tokens the assembled context may consume.

    Returns:
        The assembled context block. Chunks are added until the budget is hit.
    """
    parts: list[str] = []
    used = 0
    for chunk in chunks:
        date = chunk.start_time.strftime("%Y-%m-%d")
        block = f"[Conversation on {date}]\n{chunk.full_text}"
        cost = _estimate_tokens(block)
        if used + cost > context_window and parts:
            break
        parts.append(block)
        used += cost
    return "\n\n---\n\n".join(parts)


def build_rag_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    context_window: int,
    history: list[Exchange] | None = None,
) -> str:
    """Build the full RAG prompt: system prompt, prior turns, context, question.

    Args:
        question: The user's current question.
        chunks: Retrieved conversation chunks, most relevant first.
        context_window: Token budget for the assembled excerpt context.
        history: Up to the last few prior exchanges for follow-up grounding.

    Returns:
        The complete prompt string to send to the LLM.
    """
    history_block = ""
    if history:
        recent = history[-3:]
        turns = "\n".join(f"User: {ex.question}\nAssistant: {ex.answer}" for ex in recent)
        history_block = f"\n\nPrior conversation (for follow-up context):\n{turns}\n"

    context = assemble_context(chunks, context_window)
    return (
        f"{SYSTEM_PROMPT}{history_block}\n\n"
        f"Conversation excerpts (most relevant first):\n{context}\n\n"
        f"User question: {question}"
    )
