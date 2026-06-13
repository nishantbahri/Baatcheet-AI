"""Conversation chunker.

Groups parsed messages into conversation sessions for meaningful AI analysis.
A new session starts whenever the gap between consecutive messages exceeds
``gap_hours``. Tiny "orphan" sessions (fewer than ``min_messages`` messages) are
merged into an adjacent session, and each session's assembled ``full_text`` is
capped at ``max_tokens``.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from itertools import pairwise

import pandas as pd

from src.config import Config
from src.logger import get_logger
from src.models import Conversation, Message

log = get_logger(__name__)

_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

# Characters-per-token heuristic for the lightweight token estimator.
_CHARS_PER_TOKEN = 4


def _estimate_tokens(text: str) -> int:
    """Estimate token count from character length (no tokenizer dependency)."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _split_by_gap(messages: list[Message], gap_hours: int) -> list[list[Message]]:
    """Split chronologically-sorted messages into sessions by silence gap."""
    if not messages:
        return []
    gap_seconds = gap_hours * 3600
    sessions: list[list[Message]] = [[messages[0]]]
    for prev, cur in pairwise(messages):
        delta = (cur.timestamp - prev.timestamp).total_seconds()
        if delta > gap_seconds:
            sessions.append([cur])
        else:
            sessions[-1].append(cur)
    return sessions


def _merge_orphans(sessions: list[list[Message]], min_messages: int) -> list[list[Message]]:
    """Merge sessions smaller than ``min_messages`` into an adjacent session.

    Orphans merge into the preceding session when one exists, otherwise into the
    following session, preserving chronological message order.
    """
    if not sessions:
        return []
    merged: list[list[Message]] = []
    for session in sessions:
        if merged and len(session) < min_messages:
            merged[-1].extend(session)
        else:
            merged.append(session)
    # A leading orphan may remain at index 0; fold it into its successor.
    if len(merged) > 1 and len(merged[0]) < min_messages:
        merged[1] = merged[0] + merged[1]
        merged.pop(0)
    return merged


def _build_full_text(messages: list[Message], max_tokens: int) -> tuple[str, bool, int]:
    """Assemble ``"Sender: message\\n"`` text, truncating at ``max_tokens``.

    Returns:
        A tuple of ``(full_text, was_truncated, token_count)`` where
        ``token_count`` is the estimate of the *untruncated* text.
    """
    lines = [f"{m.sender}: {m.message}" for m in messages]
    full = "\n".join(lines)
    token_count = _estimate_tokens(full)
    if token_count <= max_tokens:
        return full, False, token_count
    char_budget = max_tokens * _CHARS_PER_TOKEN
    return full[:char_budget], True, token_count


def chunk_messages(
    messages: list[Message], gap_hours: int, min_messages: int, max_tokens: int
) -> list[Conversation]:
    """Group messages into conversation sessions by time gap.

    Args:
        messages: Parsed messages; sorted by timestamp ascending internally.
        gap_hours: Silence gap in hours that starts a new session.
        min_messages: Sessions smaller than this are merged into a neighbour.
        max_tokens: Hard cap on estimated tokens in each session's ``full_text``.

    Returns:
        One :class:`Conversation` per session, in chronological order.

    Raises:
        ValueError: If ``messages`` is empty.
    """
    if not messages:
        raise ValueError("Cannot chunk an empty message list")

    ordered = sorted(messages, key=lambda m: m.timestamp)
    sessions = _merge_orphans(_split_by_gap(ordered, gap_hours), min_messages)

    conversations: list[Conversation] = []
    for session in sessions:
        start_time = session[0].timestamp
        end_time = session[-1].timestamp
        participants = sorted({m.sender for m in session})
        full_text, was_truncated, token_count = _build_full_text(session, max_tokens)
        duration_minutes = int((end_time - start_time).total_seconds() // 60)
        conversation_id = str(
            uuid.uuid5(_UUID_NAMESPACE, f"{start_time.isoformat()}|{'|'.join(participants)}")
        )
        conversations.append(
            Conversation(
                conversation_id=conversation_id,
                start_time=start_time,
                end_time=end_time,
                participants=participants,
                message_count=len(session),
                full_text=full_text,
                duration_minutes=duration_minutes,
                was_truncated=was_truncated,
                token_count=token_count,
            )
        )

    log.info("Chunked %d messages into %d conversations", len(messages), len(conversations))
    return conversations


def conversations_to_frame(conversations: list[Conversation]) -> pd.DataFrame:
    """Convert conversations into a typed :class:`pandas.DataFrame`."""
    columns = [
        "conversation_id",
        "start_time",
        "end_time",
        "participants",
        "message_count",
        "full_text",
        "duration_minutes",
        "was_truncated",
        "token_count",
    ]
    if not conversations:
        # Typed empty frame so downstream parquet carries usable column types
        # (e.g. start_time stays a timestamp for DuckDB's date_trunc).
        empty = pd.DataFrame(columns=columns)
        return empty.astype(
            {
                "conversation_id": "object",
                "start_time": "datetime64[ns]",
                "end_time": "datetime64[ns]",
                "participants": "object",
                "message_count": "int64",
                "full_text": "object",
                "duration_minutes": "int64",
                "was_truncated": "bool",
                "token_count": "int64",
            }
        )
    return pd.DataFrame([vars(c) for c in conversations])[columns]


def _to_datetime(value: object) -> datetime:
    """Coerce a parquet timestamp cell to a Python :class:`datetime`."""
    to_py = getattr(value, "to_pydatetime", None)
    if callable(to_py):
        return to_py()  # type: ignore[no-any-return]
    if isinstance(value, datetime):
        return value
    return pd.Timestamp(value).to_pydatetime()  # type: ignore[arg-type]


def _frame_to_messages(frame: pd.DataFrame) -> list[Message]:
    """Reconstruct :class:`Message` objects from a ``messages.parquet`` frame."""
    messages: list[Message] = []
    for rec in frame.to_dict("records"):
        messages.append(
            Message(
                message_id=str(rec["message_id"]),
                timestamp=_to_datetime(rec["timestamp"]),
                sender=str(rec["sender"]),
                message=str(rec["message"]),
                message_length=int(rec["message_length"]),
                contains_emoji=bool(rec["contains_emoji"]),
                contains_media=bool(rec["contains_media"]),
                is_deleted=bool(rec["is_deleted"]),
                is_system=bool(rec["is_system"]),
            )
        )
    return messages


def run(config: Config) -> pd.DataFrame:
    """Read ``messages.parquet`` and write ``conversations.parquet``.

    Args:
        config: Loaded pipeline configuration.

    Returns:
        The conversations as a DataFrame (also persisted to ``processed_dir``).

    Raises:
        FileNotFoundError: If ``messages.parquet`` is missing (run parse first).
    """
    messages_path = config.paths.processed_dir / "messages.parquet"
    if not messages_path.is_file():
        raise FileNotFoundError(f"{messages_path} not found — run `wrip parse` first.")

    frame = pd.read_parquet(messages_path)
    # Exclude pure system notices from conversation analysis.
    human = frame[~frame["is_system"].astype(bool)]
    messages = _frame_to_messages(human)
    if not messages:
        log.warning("No human messages found to chunk.")
        out = conversations_to_frame([])
    else:
        conversations = chunk_messages(
            messages,
            gap_hours=config.chunking.gap_hours,
            min_messages=config.chunking.min_messages,
            max_tokens=config.chunking.max_tokens,
        )
        out = conversations_to_frame(conversations)

    out_path = config.paths.processed_dir / "conversations.parquet"
    out.to_parquet(out_path, index=False)
    log.info("Wrote %d conversations to %s", len(out), out_path)
    return out
