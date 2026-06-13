"""Helpers for the local on-disk Qdrant vector store.

Qdrant runs in embedded on-disk mode (no network, no server) so that no data ever
leaves the machine.
"""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.config import QdrantConfig
from src.exceptions import QdrantConnectionError
from src.logger import get_logger

log = get_logger(__name__)


def open_client(qdrant_dir: Path) -> QdrantClient:
    """Open (or create) an embedded on-disk Qdrant client.

    Args:
        qdrant_dir: Directory for Qdrant's on-disk storage.

    Returns:
        A connected :class:`QdrantClient`.

    Raises:
        QdrantConnectionError: If the store cannot be opened.
    """
    try:
        qdrant_dir.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(qdrant_dir))
    except (OSError, RuntimeError) as exc:
        raise QdrantConnectionError(f"Could not open Qdrant store at {qdrant_dir}: {exc}") from exc


def ensure_collection(client: QdrantClient, config: QdrantConfig, *, reset: bool = False) -> None:
    """Ensure the configured collection exists with the right vector size.

    Args:
        client: An open Qdrant client.
        config: The ``[qdrant]`` configuration section.
        reset: If ``True``, drop and recreate the collection from scratch.
    """
    exists = client.collection_exists(config.collection)
    if exists and reset:
        client.delete_collection(config.collection)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=config.collection,
            vectors_config=qmodels.VectorParams(
                size=config.vector_size, distance=qmodels.Distance.COSINE
            ),
        )
        log.info("Created Qdrant collection '%s' (dim=%d)", config.collection, config.vector_size)
