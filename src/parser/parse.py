"""WhatsApp export parser.

Converts a raw ``.txt`` WhatsApp export (Android or iPhone format) into a clean,
queryable list of :class:`~src.models.Message` objects with zero message loss.

Handles the documented edge cases:
    * Multiline messages (continuation lines without a timestamp prefix)
    * Media placeholders (``<Media omitted>`` and friends)
    * Deleted messages (``<This message was deleted>``)
    * System messages (encryption notices, contact changes)
    * Android (``DD/MM/YYYY``) and iPhone (``[DD/MM/YYYY, HH:MM:SS]``) formats
    * Sender names containing colons, hyphens, or Unicode emoji
    * US-locale exports (``MM/DD/YYYY``)
    * Zero-width spaces and other invisible Unicode in message bodies
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime

import pandas as pd

from src.config import Config
from src.logger import get_logger
from src.models import Message

log = get_logger(__name__)

# Stable namespace for deterministic UUID5 message ids.
_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

# Android: "12/05/2024, 20:15 - Sender: Message"  (time may carry seconds / AM-PM)
_ANDROID_HEADER = re.compile(
    r"^(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\s+-\s+"
    r"(?P<body>.*)$"
)

# iPhone: "[12/05/2024, 20:15:30] Sender: Message"
_IPHONE_HEADER = re.compile(
    r"^\[(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\]\s*"
    r"(?P<body>.*)$"
)

# Compact: "25-05-2016 02:09:51: Sender: Message"
# Hyphen or slash date, space (no comma) before the time, and a ":" separator.
_COMPACT_HEADER = re.compile(
    r"^(?P<date>\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?):\s+"
    r"(?P<body>.*)$"
)

# All supported header formats, tried in order.
_HEADERS = (_ANDROID_HEADER, _IPHONE_HEADER, _COMPACT_HEADER)

# Invisible / zero-width characters stripped from message bodies and senders.
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u200e\u200f\u202a\u202c\u202f\u2060\ufeff]")

# Media placeholders across Android and iPhone exports.
_MEDIA = re.compile(
    r"(<\s*(?:media|image|video|audio|gif|sticker|document|contact card)\s+omitted\s*>"
    r"|\b(?:media|image|video|audio|gif|sticker|document)\s+omitted\b)",
    re.IGNORECASE,
)

_DELETED = re.compile(
    r"(this message was deleted|you deleted this message)",
    re.IGNORECASE,
)

# Emoji codepoint ranges used to flag ``contains_emoji``.
_EMOJI = re.compile(
    "["
    "\U0001f300-\U0001faff"  # symbols, pictographs, emoji extensions
    "\U00002600-\U000027bf"  # misc symbols + dingbats
    "\U0001f1e6-\U0001f1ff"  # regional indicators (flags)
    "\U00002190-\U000021ff"  # arrows
    "\U00002b00-\U00002bff"  # misc symbols and arrows
    "\U0000fe00-\U0000fe0f"  # variation selectors
    "\U00002700-\U000027bf"
    "\u2764\u2122\u2139\u3030\u303d"
    "]"
)


def _clean(text: str) -> str:
    """Strip invisible Unicode and trailing whitespace from a string."""
    return _INVISIBLE.sub("", text).strip()


def _contains_emoji(text: str) -> bool:
    """Return ``True`` if the text contains at least one emoji codepoint."""
    return bool(_EMOJI.search(text))


def _is_media(text: str) -> bool:
    """Return ``True`` if the message body is a media placeholder."""
    return bool(_MEDIA.search(text))


def _is_deleted(text: str) -> bool:
    """Return ``True`` if the message body marks a deleted message."""
    return bool(_DELETED.search(text))


def _match_header(line: str) -> re.Match[str] | None:
    """Return the first matching header pattern for a line, or ``None``."""
    for pattern in _HEADERS:
        match = pattern.match(line)
        if match:
            return match
    return None


def _detect_date_order(date_strings: list[str]) -> str:
    """Infer whether dates are day-first (``DMY``) or month-first (``MDY``).

    Args:
        date_strings: Raw ``D/M/Y`` or ``M/D/Y`` date components seen in the export.

    Returns:
        ``"MDY"`` if any second component exceeds 12 (US locale), otherwise
        ``"DMY"`` (the international default, which also wins ambiguous cases).
    """
    saw_first_gt_12 = False
    saw_second_gt_12 = False
    for ds in date_strings:
        parts = re.split(r"[-/]", ds)
        if len(parts) != 3:
            continue
        first, second = int(parts[0]), int(parts[1])
        if first > 12:
            saw_first_gt_12 = True
        if second > 12:
            saw_second_gt_12 = True
    if saw_second_gt_12 and not saw_first_gt_12:
        return "MDY"
    return "DMY"


def _parse_timestamp(date_str: str, time_str: str, order: str) -> datetime:
    """Parse a date/time pair into a naive UTC-normalised :class:`datetime`.

    Args:
        date_str: ``D/M/Y`` or ``M/D/Y`` date component.
        time_str: ``HH:MM`` or ``HH:MM:SS`` time, optionally with AM/PM.
        order: ``"DMY"`` or ``"MDY"`` as returned by :func:`_detect_date_order`.

    Returns:
        A :class:`datetime`. Two-digit years are interpreted as ``20YY``.

    Raises:
        ValueError: If the components cannot be parsed.
    """
    d1, d2, d3 = (int(p) for p in re.split(r"[-/]", date_str))
    if order == "MDY":
        month, day, year = d1, d2, d3
    else:
        day, month, year = d1, d2, d3
    if year < 100:
        year += 2000

    time_clean = time_str.strip().lower()
    meridian: str | None = None
    if time_clean.endswith(("am", "pm")):
        meridian = time_clean[-2:]
        time_clean = time_clean[:-2].strip()
    bits = [int(b) for b in time_clean.split(":")]
    hour, minute = bits[0], bits[1]
    second = bits[2] if len(bits) > 2 else 0
    if meridian == "pm" and hour != 12:
        hour += 12
    elif meridian == "am" and hour == 12:
        hour = 0

    return datetime(year, month, day, hour, minute, second)


def _make_id(timestamp: datetime, sender: str, message: str) -> str:
    """Return a deterministic UUID5 string for a message."""
    return str(uuid.uuid5(_UUID_NAMESPACE, f"{timestamp.isoformat()}|{sender}|{message}"))


def _split_body(body: str) -> tuple[str | None, str]:
    """Split a message body into ``(sender, message)``.

    A real message is ``"Sender: text"``; sender-less bodies (system notices)
    return ``(None, body)``. Splitting on the first ``": "`` tolerates senders
    that themselves contain colons or hyphens.
    """
    sender, sep, message = body.partition(": ")
    if not sep:
        return None, body
    return sender, message


def parse_chat(raw_text: str) -> list[Message]:
    """Parse a raw WhatsApp export into a list of messages.

    Args:
        raw_text: Full contents of the exported ``.txt`` file.

    Returns:
        Messages in file order. Continuation lines are folded into the message
        they belong to, so no message content is lost.
    """
    raw_lines = raw_text.splitlines()

    # First pass: collect raw date components for locale detection.
    date_samples: list[str] = []
    for line in raw_lines:
        m = _match_header(line)
        if m:
            date_samples.append(m.group("date"))
    order = _detect_date_order(date_samples)

    messages: list[Message] = []
    # Mutable accumulator for the message currently being assembled.
    cur: dict[str, object] | None = None

    def flush() -> None:
        """Finalise the accumulated message and append it to ``messages``."""
        if cur is None:
            return
        timestamp: datetime = cur["timestamp"]  # type: ignore[assignment]
        sender: str = cur["sender"]  # type: ignore[assignment]
        body = _clean(str(cur["message"]))
        is_system = bool(cur["is_system"])
        messages.append(
            Message(
                message_id=_make_id(timestamp, sender, body),
                timestamp=timestamp,
                sender=sender,
                message=body,
                message_length=len(body),
                contains_emoji=_contains_emoji(body),
                contains_media=_is_media(body),
                is_deleted=_is_deleted(body),
                is_system=is_system,
            )
        )

    for line in raw_lines:
        header = _match_header(line)
        if header:
            flush()
            timestamp = _parse_timestamp(header.group("date"), header.group("time"), order)
            sender, message = _split_body(_clean(header.group("body")))
            # A sender-less body is a system notice; sender-bearing media/deleted
            # lines stay attributed to their sender.
            cur = {
                "timestamp": timestamp,
                "sender": sender if sender is not None else "System",
                "message": message,
                "is_system": sender is None,
            }
        elif cur is not None:
            # Continuation line of a multiline message.
            cur["message"] = f"{cur['message']}\n{line}"
        # Lines before the first header (rare export preamble) are ignored.

    flush()

    distinct_senders = {m.sender for m in messages if not m.is_system}
    if len(distinct_senders) > 2:
        log.warning(
            "Expected two participants but found %d: %s. V1 targets 1:1 chats.",
            len(distinct_senders),
            sorted(distinct_senders),
        )

    log.info("Parsed %d messages (date order: %s)", len(messages), order)
    return messages


def messages_to_frame(messages: list[Message]) -> pd.DataFrame:
    """Convert parsed messages into a typed :class:`pandas.DataFrame`."""
    frame = pd.DataFrame([vars(m) for m in messages])
    if frame.empty:
        frame = pd.DataFrame(
            columns=[
                "message_id",
                "timestamp",
                "sender",
                "message",
                "message_length",
                "contains_emoji",
                "contains_media",
                "is_deleted",
                "is_system",
            ]
        ).astype(
            {
                "message_id": "object",
                "timestamp": "datetime64[ns]",
                "sender": "object",
                "message": "object",
                "message_length": "int64",
                "contains_emoji": "bool",
                "contains_media": "bool",
                "is_deleted": "bool",
                "is_system": "bool",
            }
        )
    return frame


def run(config: Config) -> pd.DataFrame:
    """Parse the configured raw export and write ``messages.parquet``.

    Args:
        config: Loaded pipeline configuration.

    Returns:
        The parsed messages as a DataFrame (also persisted to ``processed_dir``).

    Raises:
        WRIPConfigError: Implicitly via config; FileNotFoundError if the raw
            export is missing.
    """
    raw_path = config.paths.raw_chat
    if not raw_path.is_file():
        raise FileNotFoundError(
            f"Raw chat export not found at {raw_path}. Drop your export there first."
        )
    raw_text = raw_path.read_text(encoding="utf-8")
    messages = parse_chat(raw_text)
    frame = messages_to_frame(messages)

    config.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.paths.processed_dir / "messages.parquet"
    frame.to_parquet(out_path, index=False)
    log.info("Wrote %d messages to %s", len(frame), out_path)
    return frame
