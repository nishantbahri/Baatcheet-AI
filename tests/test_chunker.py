"""Unit tests for the conversation chunker."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.chunking.chunk import chunk_messages
from src.models import Message

_BASE = datetime(2024, 5, 12, 20, 0, 0)


def _msg(offset_minutes: float, sender: str = "Alice", text: str = "hi") -> Message:
    ts = _BASE + timedelta(minutes=offset_minutes)
    return Message(
        message_id=f"{sender}-{offset_minutes}",
        timestamp=ts,
        sender=sender,
        message=text,
        message_length=len(text),
        contains_emoji=False,
        contains_media=False,
        is_deleted=False,
        is_system=False,
    )


def test_empty_raises() -> None:
    with pytest.raises(ValueError):
        chunk_messages([], gap_hours=6, min_messages=2, max_tokens=6000)


def test_gap_rule_splits_sessions() -> None:
    msgs = [
        _msg(0, "Alice"),
        _msg(1, "Bob"),
        _msg(7 * 60 + 1, "Alice"),  # > 6h later → new session
        _msg(7 * 60 + 2, "Bob"),
    ]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=6000)
    assert len(convs) == 2
    assert convs[0].message_count == 2
    assert convs[1].message_count == 2


def test_orphan_merged_into_previous() -> None:
    msgs = [
        _msg(0, "Alice"),
        _msg(1, "Bob"),
        _msg(7 * 60 + 1, "Alice"),  # lone message after a gap → orphan
    ]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=6000)
    assert len(convs) == 1
    assert convs[0].message_count == 3


def test_leading_orphan_merged_into_next() -> None:
    msgs = [
        _msg(0, "Alice"),  # lone leading message
        _msg(7 * 60 + 1, "Alice"),
        _msg(7 * 60 + 2, "Bob"),
    ]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=6000)
    assert len(convs) == 1
    assert convs[0].message_count == 3


def test_token_cap_truncates() -> None:
    long_text = "word " * 5000
    msgs = [_msg(0, "Alice", long_text), _msg(1, "Bob", long_text)]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=100)
    conv = convs[0]
    assert conv.was_truncated
    assert conv.token_count > 100
    assert len(conv.full_text) <= 100 * 4


def test_no_truncation_for_short_text() -> None:
    msgs = [_msg(0, "Alice", "short"), _msg(1, "Bob", "also short")]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=6000)
    assert not convs[0].was_truncated


def test_participants_and_duration() -> None:
    msgs = [_msg(0, "Alice"), _msg(30, "Bob")]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=6000)
    assert convs[0].participants == ["Alice", "Bob"]
    assert convs[0].duration_minutes == 30


def test_full_text_format() -> None:
    msgs = [_msg(0, "Alice", "hello"), _msg(1, "Bob", "hi")]
    convs = chunk_messages(msgs, gap_hours=6, min_messages=2, max_tokens=6000)
    assert convs[0].full_text == "Alice: hello\nBob: hi"
