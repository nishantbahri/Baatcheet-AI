"""Emotion analysis engine.

For each conversation window, prompts Qwen3 8B (via Ollama) to return structured
emotion and sentiment scores as JSON. Output is appended to ``emotions.parquet``;
already-analysed conversations are skipped on re-run. Each conversation gets up to
three JSON parse attempts before being marked ``parse_failed``.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from src.config import Config
from src.logger import get_logger
from src.models import EmotionResult
from src.ollama_client import OllamaClient

log = get_logger(__name__)

_VALID_SENTIMENTS = {"positive", "neutral", "negative"}

PROMPT_TEMPLATE = """You are a relationship analyst. Analyze the following conversation.
Return ONLY valid JSON. No preamble, no markdown fences.

Conversation:
{full_text}

Return exactly this schema:
{{
  "sentiment": "positive" | "neutral" | "negative",
  "primary_emotion": string,
  "secondary_emotions": string[],
  "affection_score": number,
  "conflict_score": number,
  "support_score": number,
  "summary": string
}}"""

# Strips Qwen3 chain-of-thought blocks that precede the JSON answer.
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def build_prompt(full_text: str) -> str:
    """Return the emotion-analysis prompt for a conversation."""
    return PROMPT_TEMPLATE.format(full_text=full_text)


def _extract_json(raw: str) -> dict[str, Any] | None:
    """Best-effort extraction of a JSON object from a model response."""
    cleaned = _THINK.sub("", raw).strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _clamp(value: Any, lo: float = 0.0, hi: float = 10.0) -> float:
    """Coerce a value to a float clamped to ``[lo, hi]``; default ``lo`` on error."""
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return lo


def _normalise(
    data: dict[str, Any], conversation_id: str, attempts: int, model: str
) -> EmotionResult:
    """Build a validated :class:`EmotionResult` from a parsed JSON dict."""
    sentiment = str(data.get("sentiment", "neutral")).lower().strip()
    if sentiment not in _VALID_SENTIMENTS:
        sentiment = "neutral"
    secondary = data.get("secondary_emotions") or []
    if not isinstance(secondary, list):
        secondary = []
    secondary = [str(s) for s in secondary][:3]
    return EmotionResult(
        conversation_id=conversation_id,
        sentiment=sentiment,
        primary_emotion=str(data.get("primary_emotion", "unknown")).strip() or "unknown",
        secondary_emotions=secondary,
        affection_score=_clamp(data.get("affection_score")),
        conflict_score=_clamp(data.get("conflict_score")),
        support_score=_clamp(data.get("support_score")),
        summary=str(data.get("summary", "")).strip(),
        analysis_model=model,
        processed_at=datetime.now(UTC),
        parse_attempts=attempts,
        parse_failed=False,
    )


def _failed_result(conversation_id: str, attempts: int, model: str) -> EmotionResult:
    """Build a sentinel :class:`EmotionResult` for a conversation that never parsed."""
    return EmotionResult(
        conversation_id=conversation_id,
        sentiment="neutral",
        primary_emotion="unknown",
        secondary_emotions=[],
        affection_score=0.0,
        conflict_score=0.0,
        support_score=0.0,
        summary="",
        analysis_model=model,
        processed_at=datetime.now(UTC),
        parse_attempts=attempts,
        parse_failed=True,
    )


def analyze_conversation(
    ollama: OllamaClient, conversation_id: str, full_text: str, model: str
) -> EmotionResult:
    """Analyse a single conversation, retrying JSON parsing up to three times.

    Args:
        ollama: Connected Ollama client.
        conversation_id: Id of the conversation being analysed.
        full_text: Assembled conversation text.
        model: Model name recorded on the result.

    Returns:
        An :class:`EmotionResult`; ``parse_failed`` is ``True`` if no attempt
        produced valid JSON.
    """
    prompt = build_prompt(full_text)
    for attempt in range(1, 4):
        response = ollama.generate(prompt)
        if response is not None:
            parsed = _extract_json(response)
            if parsed is not None:
                return _normalise(parsed, conversation_id, attempt, model)
        log.warning("parse_failed for conv %s, attempt %d", conversation_id, attempt)
    return _failed_result(conversation_id, 3, model)


def _emotions_to_frame(results: list[EmotionResult]) -> pd.DataFrame:
    """Convert emotion results to a typed DataFrame."""
    columns = [
        "conversation_id",
        "sentiment",
        "primary_emotion",
        "secondary_emotions",
        "affection_score",
        "conflict_score",
        "support_score",
        "summary",
        "analysis_model",
        "processed_at",
        "parse_attempts",
        "parse_failed",
    ]
    if not results:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([vars(r) for r in results])[columns]


def run(config: Config) -> int:
    """Analyse all not-yet-processed conversations and append to ``emotions.parquet``.

    Args:
        config: Loaded pipeline configuration.

    Returns:
        The number of conversations analysed in this run.

    Raises:
        FileNotFoundError: If ``conversations.parquet`` is missing.
        OllamaUnavailableError: If the LLM cannot be reached.
    """
    conv_path = config.paths.processed_dir / "conversations.parquet"
    if not conv_path.is_file():
        raise FileNotFoundError(f"{conv_path} not found — run `wrip chunk` first.")
    emotions_path = config.paths.processed_dir / "emotions.parquet"

    frame = pd.read_parquet(conv_path)
    done: set[str] = set()
    if emotions_path.is_file():
        existing = pd.read_parquet(emotions_path)
        done = {str(c) for c in existing["conversation_id"]}

    pending = frame[~frame["conversation_id"].astype(str).isin(done)]
    if pending.empty:
        log.info("Nothing to analyse — all %d conversations already processed.", len(frame))
        return 0

    ollama = OllamaClient(config.ollama)
    ollama.health_check()

    results: list[EmotionResult] = []
    total = len(pending)
    for n, (_, row) in enumerate(pending.iterrows(), start=1):
        result = analyze_conversation(
            ollama,
            conversation_id=str(row["conversation_id"]),
            full_text=str(row["full_text"]),
            model=config.ollama.llm_model,
        )
        results.append(result)
        log.info("Analysed %d/%d conversations", n, total)

    new_frame = _emotions_to_frame(results)
    if emotions_path.is_file():
        combined = pd.concat([pd.read_parquet(emotions_path), new_frame], ignore_index=True)
    else:
        combined = new_frame
    # Guard against duplicates from overlapping runs: keep the latest row per
    # conversation so analytics never double-counts.
    combined = combined.drop_duplicates(subset="conversation_id", keep="last", ignore_index=True)
    combined.to_parquet(emotions_path, index=False)

    failed = int(new_frame["parse_failed"].sum())
    log.info(
        "Wrote %d emotion results (%d parse failures) to %s", len(results), failed, emotions_path
    )
    return len(results)
