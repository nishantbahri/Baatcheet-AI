"""Thin client for the local Ollama server.

Wraps the embeddings and generate endpoints with startup reachability checks and
retry-with-exponential-backoff, per the error-handling standards. All calls go to
the configured localhost ``base_url`` — WRIP never contacts an external service.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import httpx

from src.config import OllamaConfig
from src.exceptions import InputTooLongError, OllamaUnavailableError
from src.logger import get_logger

log = get_logger(__name__)

# Substrings Ollama uses when the prompt exceeds the model's context window.
_CONTEXT_ERROR_HINTS = ("exceeds the context length", "input length exceeds")


def _is_context_error(exc: httpx.HTTPStatusError) -> bool:
    """Return ``True`` if an HTTP error is an Ollama context-length rejection."""
    if exc.response.status_code != 500:
        return False
    body = exc.response.text.lower()
    return any(hint in body for hint in _CONTEXT_ERROR_HINTS)


class OllamaClient:
    """Minimal wrapper around the local Ollama HTTP API."""

    def __init__(self, config: OllamaConfig) -> None:
        """Initialise the client from Ollama configuration.

        Args:
            config: The ``[ollama]`` configuration section.
        """
        self._config = config
        self._base_url = config.base_url.rstrip("/")

    def health_check(self) -> None:
        """Verify the Ollama server is reachable.

        Raises:
            OllamaUnavailableError: If the server cannot be reached.
        """
        try:
            resp = httpx.get(f"{self._base_url}/api/tags", timeout=5.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Ollama is not reachable at {self._base_url}. Run: ollama serve"
            ) from exc

    def embed(self, text: str, max_attempts: int = 3) -> list[float]:
        """Return an embedding vector for ``text`` with retry/backoff.

        Args:
            text: The text to embed.
            max_attempts: Maximum attempts before giving up.

        Returns:
            The embedding vector.

        Raises:
            InputTooLongError: If the text exceeds the model's context length
                (not retried — the caller should shorten the text).
            OllamaUnavailableError: If all attempts fail for other reasons.
        """
        payload = {"model": self._config.embed_model, "prompt": text}
        for attempt in range(1, max_attempts + 1):
            try:
                resp = httpx.post(
                    f"{self._base_url}/api/embeddings",
                    json=payload,
                    timeout=self._config.llm_timeout_s,
                )
                resp.raise_for_status()
                return list(resp.json()["embedding"])
            except httpx.HTTPStatusError as exc:
                if _is_context_error(exc):
                    raise InputTooLongError(
                        f"Embed input of {len(text)} chars exceeds the model context length"
                    ) from exc
                log.warning("Embed attempt %d/%d failed: %s", attempt, max_attempts, exc)
                if attempt < max_attempts:
                    time.sleep(2 ** (attempt - 1))
            except (httpx.HTTPError, KeyError) as exc:
                log.warning("Embed attempt %d/%d failed: %s", attempt, max_attempts, exc)
                if attempt < max_attempts:
                    time.sleep(2 ** (attempt - 1))
        raise OllamaUnavailableError(
            f"Failed to embed text after {max_attempts} attempts via {self._base_url}"
        )

    def generate(self, prompt: str, temperature: float | None = None) -> str | None:
        """Generate a completion for ``prompt`` with retry/backoff.

        Args:
            prompt: The full prompt to send.
            temperature: Optional sampling temperature override.

        Returns:
            The generated text, or ``None`` if all attempts failed.
        """
        payload = {
            "model": self._config.llm_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self._config.temperature if temperature is None else temperature
            },
        }
        for attempt in range(1, 4):
            try:
                resp = httpx.post(
                    f"{self._base_url}/api/generate",
                    json=payload,
                    timeout=self._config.llm_timeout_s,
                )
                resp.raise_for_status()
                return str(resp.json()["response"])
            except (httpx.HTTPError, KeyError) as exc:
                log.warning("Generate attempt %d/3 failed: %s", attempt, exc)
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1))
        return None

    def stream(self, prompt: str, temperature: float | None = None) -> Iterator[str]:
        """Yield generated tokens for ``prompt`` as they arrive.

        Args:
            prompt: The full prompt to send.
            temperature: Optional sampling temperature override.

        Yields:
            Response text fragments in order.

        Raises:
            OllamaUnavailableError: If the streaming request cannot be made.
        """
        import json

        payload = {
            "model": self._config.llm_model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": self._config.temperature if temperature is None else temperature
            },
        }
        try:
            with httpx.stream(
                "POST",
                f"{self._base_url}/api/generate",
                json=payload,
                timeout=self._config.llm_timeout_s,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield str(chunk["response"])
                    if chunk.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Ollama streaming failed at {self._base_url}. Run: ollama serve"
            ) from exc
