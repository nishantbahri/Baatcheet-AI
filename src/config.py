"""Configuration loader with TOML source and ``WRIP_`` environment overrides.

All tuneable values live in ``config.toml`` at the project root. No configuration
is hardcoded in source files. Any value can be overridden at runtime with an
environment variable of the form ``WRIP_<SECTION>_<KEY>`` (e.g.
``WRIP_OLLAMA_LLM_MODEL=llama3:8b`` or ``WRIP_CHUNKING_GAP_HOURS=4``).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.exceptions import WRIPConfigError

# Maps a TOML section name to the set of keys it is allowed to contain. Used to
# route ``WRIP_<SECTION>_<KEY>`` overrides, since section names are single words.
_SECTIONS: dict[str, set[str]] = {
    "paths": {"raw_chat", "processed_dir", "qdrant_dir"},
    "chunking": {"gap_hours", "min_messages", "max_tokens"},
    "ollama": {"base_url", "embed_model", "llm_model", "temperature", "llm_timeout_s"},
    "qdrant": {"collection", "vector_size", "batch_size"},
    "rag": {"top_k", "context_window", "stream"},
    "analytics": {"duckdb_path"},
}


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem locations, resolved relative to the project root."""

    raw_chat: Path
    processed_dir: Path
    qdrant_dir: Path


@dataclass(frozen=True)
class ChunkingConfig:
    """Conversation chunker tuneables."""

    gap_hours: int
    min_messages: int
    max_tokens: int


@dataclass(frozen=True)
class OllamaConfig:
    """Local Ollama server and model settings."""

    base_url: str
    embed_model: str
    llm_model: str
    temperature: float
    llm_timeout_s: int


@dataclass(frozen=True)
class QdrantConfig:
    """Local Qdrant vector-store settings."""

    collection: str
    vector_size: int
    batch_size: int


@dataclass(frozen=True)
class RagConfig:
    """Retrieval-augmented-generation settings."""

    top_k: int
    context_window: int
    stream: bool


@dataclass(frozen=True)
class AnalyticsConfig:
    """Analytics (DuckDB) settings."""

    duckdb_path: Path


@dataclass(frozen=True)
class Config:
    """Top-level immutable configuration object for the whole pipeline."""

    project_root: Path
    paths: PathsConfig
    chunking: ChunkingConfig
    ollama: OllamaConfig
    qdrant: QdrantConfig
    rag: RagConfig
    analytics: AnalyticsConfig


def _coerce(value: str, template: Any) -> Any:
    """Coerce a string env-var override to the type of its TOML default."""
    if isinstance(template, bool):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(template, int):
        try:
            return int(value)
        except ValueError as exc:
            raise WRIPConfigError(f"Expected integer for override, got {value!r}") from exc
    if isinstance(template, float):
        try:
            return float(value)
        except ValueError as exc:
            raise WRIPConfigError(f"Expected float for override, got {value!r}") from exc
    return value


def _apply_env_overrides(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Apply ``WRIP_<SECTION>_<KEY>`` overrides onto the parsed TOML mapping."""
    for env_key, env_val in os.environ.items():
        if not env_key.startswith("WRIP_"):
            continue
        remainder = env_key[len("WRIP_") :].lower()
        section, _, key = remainder.partition("_")
        if section not in _SECTIONS or key not in _SECTIONS[section]:
            continue
        template = raw.get(section, {}).get(key)
        raw.setdefault(section, {})[key] = (
            _coerce(env_val, template) if template is not None else env_val
        )
    return raw


def _require(section: dict[str, Any], key: str, section_name: str) -> Any:
    """Return ``section[key]`` or raise a clear :class:`WRIPConfigError`."""
    if key not in section:
        raise WRIPConfigError(f"Missing required config key [{section_name}].{key}")
    return section[key]


def load_config(config_path: str | Path | None = None) -> Config:
    """Load and validate configuration from ``config.toml``.

    Args:
        config_path: Optional explicit path to a TOML config file. When omitted,
            ``config.toml`` at the project root (two levels above this file) is used.

    Returns:
        A fully validated, immutable :class:`Config`.

    Raises:
        WRIPConfigError: If the file is missing, unparseable, or a value is invalid.
    """
    project_root = Path(__file__).resolve().parent.parent
    path = Path(config_path) if config_path else project_root / "config.toml"
    if not path.is_file():
        raise WRIPConfigError(f"Config file not found: {path}")

    try:
        with path.open("rb") as fh:
            raw: dict[str, dict[str, Any]] = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise WRIPConfigError(f"Could not parse {path}: {exc}") from exc

    raw = _apply_env_overrides(raw)

    paths_raw = raw.get("paths", {})
    chunking_raw = raw.get("chunking", {})
    ollama_raw = raw.get("ollama", {})
    qdrant_raw = raw.get("qdrant", {})
    rag_raw = raw.get("rag", {})
    analytics_raw = raw.get("analytics", {})

    config = Config(
        project_root=project_root,
        paths=PathsConfig(
            raw_chat=project_root / _require(paths_raw, "raw_chat", "paths"),
            processed_dir=project_root / _require(paths_raw, "processed_dir", "paths"),
            qdrant_dir=project_root / _require(paths_raw, "qdrant_dir", "paths"),
        ),
        chunking=ChunkingConfig(
            gap_hours=int(_require(chunking_raw, "gap_hours", "chunking")),
            min_messages=int(_require(chunking_raw, "min_messages", "chunking")),
            max_tokens=int(_require(chunking_raw, "max_tokens", "chunking")),
        ),
        ollama=OllamaConfig(
            base_url=str(_require(ollama_raw, "base_url", "ollama")),
            embed_model=str(_require(ollama_raw, "embed_model", "ollama")),
            llm_model=str(_require(ollama_raw, "llm_model", "ollama")),
            temperature=float(_require(ollama_raw, "temperature", "ollama")),
            llm_timeout_s=int(_require(ollama_raw, "llm_timeout_s", "ollama")),
        ),
        qdrant=QdrantConfig(
            collection=str(_require(qdrant_raw, "collection", "qdrant")),
            vector_size=int(_require(qdrant_raw, "vector_size", "qdrant")),
            batch_size=int(_require(qdrant_raw, "batch_size", "qdrant")),
        ),
        rag=RagConfig(
            top_k=int(_require(rag_raw, "top_k", "rag")),
            context_window=int(_require(rag_raw, "context_window", "rag")),
            stream=bool(_require(rag_raw, "stream", "rag")),
        ),
        analytics=AnalyticsConfig(
            duckdb_path=project_root / _require(analytics_raw, "duckdb_path", "analytics"),
        ),
    )
    _validate(config)
    return config


def _validate(config: Config) -> None:
    """Validate cross-field invariants, raising :class:`WRIPConfigError` on failure."""
    if config.chunking.gap_hours <= 0:
        raise WRIPConfigError("[chunking].gap_hours must be positive")
    if config.chunking.max_tokens <= 0:
        raise WRIPConfigError("[chunking].max_tokens must be positive")
    if config.chunking.min_messages < 1:
        raise WRIPConfigError("[chunking].min_messages must be >= 1")
    if config.qdrant.vector_size <= 0:
        raise WRIPConfigError("[qdrant].vector_size must be positive")
    if config.qdrant.batch_size <= 0:
        raise WRIPConfigError("[qdrant].batch_size must be positive")
    if config.rag.top_k <= 0:
        raise WRIPConfigError("[rag].top_k must be positive")
    if not 0.0 <= config.ollama.temperature <= 2.0:
        raise WRIPConfigError("[ollama].temperature must be between 0.0 and 2.0")
    if not config.ollama.base_url.startswith(("http://localhost", "http://127.0.0.1")):
        raise WRIPConfigError(
            "[ollama].base_url must point to localhost — WRIP never calls external services"
        )
