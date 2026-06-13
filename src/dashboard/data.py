"""Shared data-access helpers for the Streamlit dashboard.

Centralises cached resources (config, DuckDB connection, Qdrant client, RAG
engine) so every page reuses a single connection. The Qdrant on-disk store only
permits one writer/reader process, so the whole dashboard shares one client.
"""

from __future__ import annotations

import duckdb
import pandas as pd
import streamlit as st
from qdrant_client import QdrantClient

from src.analytics.analytics import build_views
from src.config import Config, load_config
from src.qdrant_store import open_client
from src.rag.chain import RagEngine


@st.cache_resource
def get_config() -> Config:
    """Return the loaded, cached pipeline configuration."""
    return load_config()


@st.cache_resource
def get_duckdb() -> duckdb.DuckDBPyConnection:
    """Return a cached DuckDB connection with all analytics views built."""
    config = get_config()
    con = duckdb.connect(str(config.analytics.duckdb_path))
    build_views(con, config)
    return con


@st.cache_resource
def get_qdrant() -> QdrantClient:
    """Return the single shared on-disk Qdrant client for the dashboard."""
    return open_client(get_config().paths.qdrant_dir)


@st.cache_resource
def get_rag_engine() -> RagEngine:
    """Return a cached RAG engine bound to the shared Qdrant client."""
    return RagEngine(get_config(), client=get_qdrant())


def query(sql: str) -> pd.DataFrame:
    """Run a SQL query against the dashboard DuckDB connection.

    Args:
        sql: The SQL statement to execute.

    Returns:
        The result as a pandas DataFrame.
    """
    return get_duckdb().execute(sql).fetchdf()


def view(name: str) -> pd.DataFrame:
    """Return the full contents of a named analytics view."""
    return query(f"SELECT * FROM {name}")


def has_data() -> bool:
    """Return ``True`` if the messages parquet exists (pipeline has run)."""
    return (get_config().paths.processed_dir / "messages.parquet").is_file()
