"""RAG retriever: embed a query, search Qdrant, and re-rank by recency."""

from __future__ import annotations

from datetime import datetime

from qdrant_client import QdrantClient

from src.config import Config
from src.logger import get_logger
from src.ollama_client import OllamaClient
from src.qdrant_store import open_client
from src.rag.prompt import RetrievedChunk

log = get_logger(__name__)


def _parse_dt(value: str) -> datetime:
    """Parse a payload timestamp string, tolerating pandas/ISO formats."""
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return datetime.fromisoformat(value.split(".")[0].replace(" ", "T"))


def _recency_weights(times: list[datetime]) -> list[float]:
    """Linear recency weights in ``[0.5, 1.0]``; newest conversations score 1.0."""
    if not times:
        return []
    oldest = min(times).timestamp()
    newest = max(times).timestamp()
    span = newest - oldest
    if span <= 0:
        return [1.0] * len(times)
    return [0.5 + 0.5 * ((t.timestamp() - oldest) / span) for t in times]


class Retriever:
    """Embeds questions and retrieves the most relevant conversation chunks."""

    def __init__(self, config: Config, client: QdrantClient | None = None) -> None:
        """Initialise the retriever.

        Args:
            config: Loaded pipeline configuration.
            client: Optional pre-opened Qdrant client (shared by the dashboard).
        """
        self._config = config
        self._ollama = OllamaClient(config.ollama)
        self._client = client or open_client(config.paths.qdrant_dir)

    def embed_query(self, question: str) -> list[float]:
        """Embed a natural-language question into a 768-dim vector."""
        return self._ollama.embed(question)

    def retrieve_top_k(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve and recency-re-rank the top conversation chunks for a question.

        Args:
            question: The user's natural-language question.
            top_k: Number of chunks to retrieve; defaults to configured ``top_k``.

        Returns:
            Chunks sorted by ``relevance x recency_weight``, highest first.
        """
        k = top_k or self._config.rag.top_k
        vector = self.embed_query(question)
        hits = self._client.query_points(
            collection_name=self._config.qdrant.collection,
            query=vector,
            limit=k,
            with_payload=True,
        ).points
        if not hits:
            return []

        payloads = [hit.payload or {} for hit in hits]
        times = [_parse_dt(str(p.get("start_time", ""))) for p in payloads]
        weights = _recency_weights(times)

        chunks = [
            RetrievedChunk(
                conversation_id=str(payload.get("conversation_id", "")),
                full_text=str(payload.get("full_text", "")),
                start_time=t,
                score=(hit.score or 0.0) * w,
                participants=list(payload.get("participants", [])),
            )
            for hit, payload, t, w in zip(hits, payloads, times, weights, strict=True)
        ]
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks
