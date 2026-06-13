"""Embeddings stage.

Encodes every conversation window into a 768-dim vector via ``nomic-embed-text``
(through Ollama) and upserts it into the local Qdrant collection. Processing is
checkpointed: already-embedded conversation ids are skipped on re-run.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from qdrant_client.http import models as qmodels

from src.config import Config
from src.exceptions import InputTooLongError
from src.logger import get_logger
from src.ollama_client import OllamaClient
from src.qdrant_store import ensure_collection, open_client

log = get_logger(__name__)

_CHECKPOINT_NAME = ".embed_checkpoint"


def _load_checkpoint(path: Path) -> set[str]:
    """Return the set of conversation ids already embedded."""
    if not path.is_file():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _append_checkpoint(path: Path, ids: list[str]) -> None:
    """Append newly-embedded conversation ids to the checkpoint file."""
    with path.open("a", encoding="utf-8") as fh:
        for cid in ids:
            fh.write(f"{cid}\n")


def _batched(items: list[int], size: int) -> list[list[int]]:
    """Split a list of row indices into fixed-size batches."""
    return [items[i : i + size] for i in range(0, len(items), size)]


# Floor below which we stop shrinking and give up on a single conversation.
_MIN_EMBED_CHARS = 500


def _embed_with_shrink(ollama: OllamaClient, text: str, conversation_id: str) -> list[float]:
    """Embed ``text``, halving it on context-length errors until it fits.

    nomic-embed-text rejects inputs longer than its context window. Token counts
    vary by content (dense, short-word text tokenises into more tokens per
    character), so rather than guess a fixed cap we shrink adaptively.

    Args:
        ollama: Connected Ollama client.
        text: The conversation text to embed.
        conversation_id: Id used for logging when truncation happens.

    Returns:
        The embedding vector for the (possibly truncated) text.
    """
    budget = len(text)
    while True:
        try:
            return ollama.embed(text[:budget])
        except InputTooLongError:
            if budget <= _MIN_EMBED_CHARS:
                raise
            budget = max(_MIN_EMBED_CHARS, budget * 3 // 4)
            log.warning(
                "Conversation %s too long to embed; retrying with first %d chars",
                conversation_id,
                budget,
            )


def run(config: Config, *, reset: bool = False) -> int:
    """Embed conversations and upsert them into Qdrant.

    Args:
        config: Loaded pipeline configuration.
        reset: If ``True``, drop the collection and clear the checkpoint first.

    Returns:
        The number of conversations embedded in this run.

    Raises:
        FileNotFoundError: If ``conversations.parquet`` is missing.
        OllamaUnavailableError: If the embedding model cannot be reached.
    """
    conv_path = config.paths.processed_dir / "conversations.parquet"
    if not conv_path.is_file():
        raise FileNotFoundError(f"{conv_path} not found — run `wrip chunk` first.")

    frame = pd.read_parquet(conv_path)
    checkpoint_path = config.paths.processed_dir / _CHECKPOINT_NAME

    ollama = OllamaClient(config.ollama)
    ollama.health_check()

    client = open_client(config.paths.qdrant_dir)
    if reset and checkpoint_path.exists():
        checkpoint_path.unlink()
    ensure_collection(client, config.qdrant, reset=reset)

    done = _load_checkpoint(checkpoint_path)
    pending = [i for i in range(len(frame)) if str(frame.iloc[i]["conversation_id"]) not in done]
    if not pending:
        log.info("Nothing to embed — all %d conversations already embedded.", len(frame))
        return 0

    embedded = 0
    for batch in _batched(pending, config.qdrant.batch_size):
        points: list[qmodels.PointStruct] = []
        batch_ids: list[str] = []
        for idx in batch:
            row = frame.iloc[idx]
            cid = str(row["conversation_id"])
            vector = _embed_with_shrink(ollama, str(row["full_text"]), cid)
            points.append(
                qmodels.PointStruct(
                    id=cid,
                    vector=vector,
                    payload={
                        "conversation_id": cid,
                        "start_time": str(row["start_time"]),
                        "end_time": str(row["end_time"]),
                        "participants": list(row["participants"]),
                        "message_count": int(row["message_count"]),
                        "full_text": str(row["full_text"]),
                    },
                )
            )
            batch_ids.append(cid)
        client.upsert(collection_name=config.qdrant.collection, points=points)
        _append_checkpoint(checkpoint_path, batch_ids)
        embedded += len(batch_ids)
        log.info("Embedded %d/%d conversations", embedded, len(pending))

    return embedded
