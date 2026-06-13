"""Immutable domain objects shared across pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Message:
    """A single parsed WhatsApp message.

    Attributes:
        message_id: UUID5 derived from timestamp, sender, and message body.
        timestamp: UTC-normalised send time.
        sender: Sender name exactly as it appears in the export.
        message: Cleaned message body text.
        message_length: Character count of the cleaned message.
        contains_emoji: Whether any Unicode emoji codepoint is present.
        contains_media: Whether the message is a media placeholder.
        is_deleted: Whether the message was deleted.
        is_system: Whether this is a WhatsApp system message.
    """

    message_id: str
    timestamp: datetime
    sender: str
    message: str
    message_length: int
    contains_emoji: bool
    contains_media: bool
    is_deleted: bool
    is_system: bool


@dataclass(frozen=True)
class Conversation:
    """A conversation session produced by the chunker.

    Attributes:
        conversation_id: UUID5 derived from start time and participants.
        start_time: Timestamp of the first message in the session.
        end_time: Timestamp of the last message in the session.
        participants: Distinct sender names in the session.
        message_count: Total messages in the session.
        full_text: ``"Sender: message\\n"`` joined text, possibly truncated.
        duration_minutes: Whole minutes between start and end.
        was_truncated: Whether ``full_text`` was capped at ``max_tokens``.
        token_count: Estimated token count before truncation.
    """

    conversation_id: str
    start_time: datetime
    end_time: datetime
    participants: list[str]
    message_count: int
    full_text: str
    duration_minutes: int
    was_truncated: bool
    token_count: int


@dataclass(frozen=True)
class EmotionResult:
    """Structured emotion/sentiment analysis for one conversation.

    Attributes:
        conversation_id: Foreign key to :class:`Conversation`.
        sentiment: One of ``"positive"``, ``"neutral"``, ``"negative"``.
        primary_emotion: Dominant emotion label (e.g. ``"joy"``).
        secondary_emotions: Up to three additional emotion labels.
        affection_score: Affection intensity, 0.0-10.0.
        conflict_score: Conflict intensity, 0.0-10.0.
        support_score: Support intensity, 0.0-10.0.
        summary: One-sentence LLM summary (max 30 words).
        analysis_model: Model name used for analysis.
        processed_at: UTC timestamp of the analysis run.
        parse_attempts: Number of JSON parse attempts (1-3).
        parse_failed: Whether all retries failed.
    """

    conversation_id: str
    sentiment: str
    primary_emotion: str
    secondary_emotions: list[str]
    affection_score: float
    conflict_score: float
    support_score: float
    summary: str
    analysis_model: str
    processed_at: datetime
    parse_attempts: int
    parse_failed: bool
