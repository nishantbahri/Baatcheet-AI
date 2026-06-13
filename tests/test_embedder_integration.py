"""Integration test for the embedder — requires local Ollama + Qdrant.

Run with: ``uv run pytest -m integration``
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config
from src.embeddings import embed


@pytest.mark.integration
def test_embeds_fixture_conversations(tmp_path: Path) -> None:
    base = load_config()
    processed = tmp_path / "processed"
    processed.mkdir(parents=True)
    config = replace(
        base,
        paths=replace(base.paths, processed_dir=processed, qdrant_dir=tmp_path / "qdrant"),
    )

    rows = [
        {
            "conversation_id": f"conv-{i}",
            "start_time": datetime(2024, 1, i + 1, 9, 0),
            "end_time": datetime(2024, 1, i + 1, 9, 30),
            "participants": ["Alice", "Bob"],
            "message_count": 2,
            "full_text": f"Alice: message {i}\nBob: reply {i}",
            "duration_minutes": 30,
            "was_truncated": False,
            "token_count": 10,
        }
        for i in range(10)
    ]
    pd.DataFrame(rows).to_parquet(processed / "conversations.parquet", index=False)

    count = embed.run(config, reset=True)
    assert count == 10
