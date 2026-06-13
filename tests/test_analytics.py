"""Unit tests for the analytics engine (DuckDB views)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from src.analytics.analytics import build_views
from src.config import (
    AnalyticsConfig,
    ChunkingConfig,
    Config,
    OllamaConfig,
    PathsConfig,
    QdrantConfig,
    RagConfig,
)


def _make_config(processed: Path) -> Config:
    return Config(
        project_root=processed.parent,
        paths=PathsConfig(
            raw_chat=processed / "raw.txt",
            processed_dir=processed,
            qdrant_dir=processed / "qdrant",
        ),
        chunking=ChunkingConfig(gap_hours=6, min_messages=2, max_tokens=6000),
        ollama=OllamaConfig(
            base_url="http://localhost:11434",
            embed_model="nomic-embed-text",
            llm_model="qwen3:8b",
            temperature=0.1,
            llm_timeout_s=120,
        ),
        qdrant=QdrantConfig(collection="conversations", vector_size=768, batch_size=32),
        rag=RagConfig(top_k=20, context_window=8000, stream=True),
        analytics=AnalyticsConfig(duckdb_path=processed / "analytics.duckdb"),
    )


def _seed(processed: Path) -> None:
    processed.mkdir(parents=True, exist_ok=True)
    messages = pd.DataFrame(
        {
            "message_id": ["m1", "m2", "m3", "m4"],
            "timestamp": [
                datetime(2024, 1, 1, 9, 0),
                datetime(2024, 1, 1, 9, 5),
                datetime(2024, 1, 2, 10, 0),
                datetime(2024, 1, 2, 10, 30),
            ],
            "sender": ["Alice", "Bob", "Alice", "Bob"],
            "message": ["hi", "hey", "morning", "hello"],
            "message_length": [2, 3, 7, 5],
            "contains_emoji": [False, False, False, False],
            "contains_media": [False, False, False, False],
            "is_deleted": [False, False, False, False],
            "is_system": [False, False, False, False],
        }
    )
    conversations = pd.DataFrame(
        {
            "conversation_id": ["c1", "c2"],
            "start_time": [datetime(2024, 1, 1, 9, 0), datetime(2024, 1, 2, 10, 0)],
            "end_time": [datetime(2024, 1, 1, 9, 5), datetime(2024, 1, 2, 10, 30)],
            "participants": [["Alice", "Bob"], ["Alice", "Bob"]],
            "message_count": [2, 2],
            "full_text": ["Alice: hi\nBob: hey", "Alice: morning\nBob: hello"],
            "duration_minutes": [5, 30],
            "was_truncated": [False, False],
            "token_count": [5, 6],
        }
    )
    emotions = pd.DataFrame(
        {
            "conversation_id": ["c1", "c2"],
            "sentiment": ["positive", "negative"],
            "primary_emotion": ["joy", "frustration"],
            "secondary_emotions": [["love"], ["anger"]],
            "affection_score": [8.0, 2.0],
            "conflict_score": [1.0, 7.0],
            "support_score": [6.0, 3.0],
            "summary": ["happy chat", "tense chat"],
            "analysis_model": ["qwen3:8b", "qwen3:8b"],
            "processed_at": [datetime(2024, 1, 3), datetime(2024, 1, 3)],
            "parse_attempts": [1, 1],
            "parse_failed": [False, False],
        }
    )
    messages.to_parquet(processed / "messages.parquet", index=False)
    conversations.to_parquet(processed / "conversations.parquet", index=False)
    emotions.to_parquet(processed / "emotions.parquet", index=False)


def test_all_views_created(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    _seed(processed)
    config = _make_config(processed)
    con = duckdb.connect()
    views = build_views(con, config)
    assert len(views) == 8


def test_daily_activity_row_counts(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    _seed(processed)
    con = duckdb.connect()
    build_views(con, _make_config(processed))
    df = con.execute("SELECT * FROM daily_activity").fetchdf()
    # 2 days x 2 senders = 4 rows.
    assert len(df) == 4
    assert set(df.columns) == {"day", "sender", "message_count"}


def test_emotion_distribution(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    _seed(processed)
    con = duckdb.connect()
    build_views(con, _make_config(processed))
    df = con.execute("SELECT * FROM emotion_distribution").fetchdf()
    assert set(df["primary_emotion"]) == {"joy", "frustration"}


def test_monthly_sentiment_values(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    _seed(processed)
    con = duckdb.connect()
    build_views(con, _make_config(processed))
    df = con.execute("SELECT * FROM monthly_sentiment").fetchdf()
    # One month, sentiment = avg(+1, -1) = 0.
    assert len(df) == 1
    assert abs(float(df.iloc[0]["sentiment_score"])) < 1e-9


def test_views_build_without_emotions(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    _seed(processed)
    (processed / "emotions.parquet").unlink()
    con = duckdb.connect()
    build_views(con, _make_config(processed))
    # Emotion-dependent views still exist and simply return no rows.
    assert con.execute("SELECT * FROM emotion_distribution").fetchdf().empty
    assert not con.execute("SELECT * FROM daily_activity").fetchdf().empty
