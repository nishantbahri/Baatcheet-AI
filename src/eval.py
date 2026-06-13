"""LLM output quality evaluation.

Runs the emotion engine against a fixture set of conversations with expected
``primary_emotion`` labels and reports the match rate. Emotion labelling is
subjective, so the target is a 70% match rate rather than perfect accuracy.
"""

from __future__ import annotations

import json

from src.config import Config
from src.emotions.analyze import analyze_conversation
from src.logger import get_logger
from src.ollama_client import OllamaClient

log = get_logger(__name__)

TARGET_MATCH_RATE = 0.70


def run_eval(config: Config) -> float:
    """Evaluate emotion-label accuracy against the fixture set.

    Args:
        config: Loaded pipeline configuration.

    Returns:
        The fraction of samples whose predicted primary emotion matched (or was
        contained in) the expected label.

    Raises:
        FileNotFoundError: If the eval fixture file is missing.
    """
    fixture = config.project_root / "tests" / "fixtures" / "eval_conversations.json"
    if not fixture.is_file():
        raise FileNotFoundError(f"Eval fixtures not found at {fixture}")

    samples = json.loads(fixture.read_text(encoding="utf-8"))
    ollama = OllamaClient(config.ollama)
    ollama.health_check()

    matches = 0
    for i, sample in enumerate(samples, start=1):
        expected = str(sample["expected_primary_emotion"]).lower()
        result = analyze_conversation(
            ollama,
            conversation_id=f"eval-{i}",
            full_text=sample["full_text"],
            model=config.ollama.llm_model,
        )
        predicted = result.primary_emotion.lower()
        hit = expected in predicted or predicted in expected
        matches += int(hit)
        log.info("[%2d] expected=%s predicted=%s %s", i, expected, predicted, "✓" if hit else "✗")

    rate = matches / len(samples) if samples else 0.0
    verdict = "PASS" if rate >= TARGET_MATCH_RATE else "BELOW TARGET"
    log.info("Match rate: %.0f%% (%d/%d) — %s", rate * 100, matches, len(samples), verdict)
    return rate
