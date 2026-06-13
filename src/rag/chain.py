"""RAG chain: retrieve → assemble prompt → stream answer from the local LLM.

Orchestrates the retriever, prompt builder, and Ollama generation. Streaming and
non-streaming entry points are provided; conversation memory is passed in by the
caller (the dashboard keeps it in Streamlit session state, never on disk).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from qdrant_client import QdrantClient

from src.config import Config
from src.logger import get_logger
from src.ollama_client import OllamaClient
from src.rag.prompt import Exchange, RetrievedChunk, build_rag_prompt
from src.rag.retriever import Retriever

log = get_logger(__name__)


@dataclass(frozen=True)
class RagResponse:
    """A completed (non-streamed) RAG answer with its supporting chunks."""

    answer: str
    sources: list[RetrievedChunk]


class RagEngine:
    """End-to-end retrieval-augmented generation over the conversation history."""

    def __init__(self, config: Config, client: QdrantClient | None = None) -> None:
        """Initialise the engine.

        Args:
            config: Loaded pipeline configuration.
            client: Optional pre-opened Qdrant client shared with the dashboard.
        """
        self._config = config
        self._retriever = Retriever(config, client=client)
        self._ollama = OllamaClient(config.ollama)

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Retrieve the top conversation chunks for a question."""
        return self._retriever.retrieve_top_k(question)

    def build_prompt(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[Exchange] | None = None,
    ) -> str:
        """Assemble the full RAG prompt for a question and retrieved chunks."""
        return build_rag_prompt(question, chunks, self._config.rag.context_window, history=history)

    def answer(self, question: str, history: list[Exchange] | None = None) -> RagResponse:
        """Produce a complete answer for a question (non-streaming).

        Args:
            question: The user's question.
            history: Optional prior exchanges for follow-up grounding.

        Returns:
            A :class:`RagResponse` with the answer text and its source chunks.
        """
        chunks = self.retrieve(question)
        prompt = self.build_prompt(question, chunks, history=history)
        text = self._ollama.generate(prompt) or "AI chat is offline. Run: ollama serve"
        return RagResponse(answer=text, sources=chunks)

    def stream_answer(
        self, question: str, history: list[Exchange] | None = None
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        """Retrieve sources and return a token stream for the answer.

        Args:
            question: The user's question.
            history: Optional prior exchanges for follow-up grounding.

        Returns:
            A tuple of ``(sources, token_iterator)``. Sources are resolved before
            streaming begins so the UI can show a spinner then render citations.
        """
        chunks = self.retrieve(question)
        prompt = self.build_prompt(question, chunks, history=history)
        return chunks, self._ollama.stream(prompt)
