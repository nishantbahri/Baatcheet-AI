"""Unit tests for configuration loading and WRIP_ env-var overrides."""

from __future__ import annotations

import pytest

from src.config import load_config
from src.exceptions import WRIPConfigError


def test_loads_defaults_from_toml() -> None:
    config = load_config()
    assert config.chunking.gap_hours == 6
    assert config.ollama.llm_model == "qwen3:8b"
    assert config.qdrant.vector_size == 768


def test_env_override_int(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRIP_CHUNKING_GAP_HOURS", "4")
    config = load_config()
    assert config.chunking.gap_hours == 4


def test_env_override_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRIP_OLLAMA_LLM_MODEL", "llama3:8b")
    config = load_config()
    assert config.ollama.llm_model == "llama3:8b"


def test_env_override_float(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRIP_OLLAMA_TEMPERATURE", "0.5")
    config = load_config()
    assert config.ollama.temperature == 0.5


def test_env_override_bool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRIP_RAG_STREAM", "false")
    config = load_config()
    assert config.rag.stream is False


def test_unknown_env_var_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRIP_NONSENSE_KEY", "x")
    config = load_config()  # should not raise
    assert config.chunking.gap_hours == 6


def test_missing_config_file_raises() -> None:
    with pytest.raises(WRIPConfigError):
        load_config("/nonexistent/config.toml")


def test_paths_resolved_absolute() -> None:
    config = load_config()
    assert config.paths.processed_dir.is_absolute()
    assert config.analytics.duckdb_path.is_absolute()
