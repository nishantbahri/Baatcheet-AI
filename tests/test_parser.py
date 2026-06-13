"""Unit tests for the WhatsApp parser — all documented edge cases."""

from __future__ import annotations

from pathlib import Path

from src.parser.parse import parse_chat

_FIXTURES = Path(__file__).parent / "fixtures"


def test_android_basic_message() -> None:
    msgs = parse_chat("12/05/2024, 20:15 - Alice: Hello there")
    assert len(msgs) == 1
    assert msgs[0].sender == "Alice"
    assert msgs[0].message == "Hello there"
    assert not msgs[0].is_system


def test_iphone_basic_message() -> None:
    msgs = parse_chat("[12/05/2024, 20:15:30] Bob: Hi there")
    assert len(msgs) == 1
    assert msgs[0].sender == "Bob"
    assert msgs[0].message == "Hi there"
    assert msgs[0].timestamp.second == 30


def test_multiline_message_is_folded() -> None:
    raw = "12/05/2024, 20:15 - Alice: line one\nstill line one\nand more"
    msgs = parse_chat(raw)
    assert len(msgs) == 1
    assert msgs[0].message == "line one\nstill line one\nand more"


def test_media_placeholder_detected() -> None:
    for body in ["<Media omitted>", "<image omitted>", "<video omitted>", "image omitted"]:
        msgs = parse_chat(f"12/05/2024, 20:15 - Alice: {body}")
        assert msgs[0].contains_media, body


def test_deleted_message_detected() -> None:
    msgs = parse_chat("12/05/2024, 20:15 - Bob: This message was deleted")
    assert msgs[0].is_deleted
    msgs2 = parse_chat("12/05/2024, 20:15 - Bob: You deleted this message")
    assert msgs2[0].is_deleted


def test_system_message_detected() -> None:
    msgs = parse_chat("12/05/2024, 20:15 - Messages and calls are end-to-end encrypted.")
    assert msgs[0].is_system
    assert msgs[0].sender == "System"


def test_emoji_in_message_detected() -> None:
    msgs = parse_chat("12/05/2024, 20:15 - Alice: good morning ☀️ 😊")
    assert msgs[0].contains_emoji


def test_sender_with_hyphen() -> None:
    msgs = parse_chat("12/05/2024, 20:15 - Anna-Marie: hi")
    assert msgs[0].sender == "Anna-Marie"
    assert msgs[0].message == "hi"


def test_compact_format_hyphen_date() -> None:
    # Format: "DD-MM-YYYY HH:MM:SS: Sender: Message"
    msgs = parse_chat("25-05-2016 02:09:51: Sharad: Hey there")
    assert len(msgs) == 1
    assert msgs[0].sender == "Sharad"
    assert msgs[0].message == "Hey there"
    assert msgs[0].timestamp.year == 2016
    assert msgs[0].timestamp.month == 5
    assert msgs[0].timestamp.day == 25
    assert msgs[0].timestamp.hour == 2
    assert msgs[0].timestamp.second == 51


def test_compact_format_message_with_colon() -> None:
    msgs = parse_chat('25-05-2016 02:30:28: Sharad: If u wanna reply just send this " :)"')
    assert msgs[0].sender == "Sharad"
    assert msgs[0].message == 'If u wanna reply just send this " :)"'


def test_compact_format_multiline() -> None:
    raw = "25-05-2016 02:09:51: Sharad: line one\ncontinued line"
    msgs = parse_chat(raw)
    assert len(msgs) == 1
    assert msgs[0].message == "line one\ncontinued line"


def test_us_locale_month_first() -> None:
    # 12/25 forces MM/DD interpretation (no 25th month exists).
    msgs = parse_chat("12/25/2024, 14:30 - Alice: Merry Christmas")
    assert msgs[0].timestamp.month == 12
    assert msgs[0].timestamp.day == 25


def test_international_day_first() -> None:
    # 25/12 forces DD/MM interpretation.
    msgs = parse_chat("25/12/2024, 14:30 - Alice: Merry Christmas")
    assert msgs[0].timestamp.month == 12
    assert msgs[0].timestamp.day == 25


def test_zero_width_chars_stripped() -> None:
    msgs = parse_chat("12/05/2024, 20:15 - Alice: he\u200bllo\u200b")
    assert msgs[0].message == "hello"


def test_iphone_pm_time_conversion() -> None:
    msgs = parse_chat("[12/05/2024, 08:30:00 PM] Bob: evening")
    assert msgs[0].timestamp.hour == 20


def test_no_message_loss_android_fixture() -> None:
    raw = (_FIXTURES / "sample_android.txt").read_text(encoding="utf-8")
    msgs = parse_chat(raw)
    # 8 logical messages (the multiline counts once); 1 system, 7 human.
    assert len(msgs) == 8
    assert sum(m.is_system for m in msgs) == 1
    assert any(m.contains_media for m in msgs)
    assert any(m.is_deleted for m in msgs)


def test_no_message_loss_iphone_fixture() -> None:
    raw = (_FIXTURES / "sample_iphone.txt").read_text(encoding="utf-8")
    msgs = parse_chat(raw)
    assert len(msgs) == 6
    assert sum(m.is_system for m in msgs) == 1
    assert any(m.contains_emoji for m in msgs)


def test_deterministic_message_id() -> None:
    a = parse_chat("12/05/2024, 20:15 - Alice: Hello")
    b = parse_chat("12/05/2024, 20:15 - Alice: Hello")
    assert a[0].message_id == b[0].message_id
