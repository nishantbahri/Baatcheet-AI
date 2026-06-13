"""Analytics engine.

Pre-computes every metric the dashboard needs as DuckDB views so the UI never
calls the LLM. All views use ``CREATE OR REPLACE`` and read directly from the
parquet files, making the stage fully idempotent.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.config import Config
from src.logger import get_logger

log = get_logger(__name__)

# Empty-but-typed stand-ins so downstream views still build when a stage has not
# run yet (e.g. emotions before the emotion engine has been executed).
_EMPTY_MESSAGES = """
SELECT * FROM (VALUES (NULL::VARCHAR, NULL::TIMESTAMP, NULL::VARCHAR, NULL::VARCHAR,
    NULL::BIGINT, NULL::BOOLEAN, NULL::BOOLEAN, NULL::BOOLEAN, NULL::BOOLEAN))
AS t(message_id, timestamp, sender, message, message_length,
     contains_emoji, contains_media, is_deleted, is_system)
WHERE FALSE
"""

_EMPTY_CONVERSATIONS = """
SELECT * FROM (VALUES (NULL::VARCHAR, NULL::TIMESTAMP, NULL::TIMESTAMP, NULL::VARCHAR[],
    NULL::BIGINT, NULL::VARCHAR, NULL::BIGINT, NULL::BOOLEAN, NULL::BIGINT))
AS t(conversation_id, start_time, end_time, participants, message_count,
     full_text, duration_minutes, was_truncated, token_count)
WHERE FALSE
"""

_EMPTY_EMOTIONS = """
SELECT * FROM (VALUES (NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR, NULL::VARCHAR[],
    NULL::DOUBLE, NULL::DOUBLE, NULL::DOUBLE, NULL::VARCHAR, NULL::VARCHAR,
    NULL::TIMESTAMP, NULL::BIGINT, NULL::BOOLEAN))
AS t(conversation_id, sentiment, primary_emotion, secondary_emotions,
     affection_score, conflict_score, support_score, summary, analysis_model,
     processed_at, parse_attempts, parse_failed)
WHERE FALSE
"""


def _base_view_sql(name: str, parquet_path: Path, empty_sql: str) -> str:
    """Return SQL creating a base view from parquet, or an empty typed view."""
    if parquet_path.is_file():
        return (
            f"CREATE OR REPLACE VIEW {name} AS "
            f"SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
        )
    return f"CREATE OR REPLACE VIEW {name} AS {empty_sql}"


# The eight analytic views, defined against the base views.
_VIEW_SQL: dict[str, str] = {
    "daily_activity": """
        CREATE OR REPLACE VIEW daily_activity AS
        SELECT CAST(timestamp AS DATE) AS day,
               sender,
               COUNT(*) AS message_count
        FROM messages
        WHERE NOT is_system
        GROUP BY 1, 2
        ORDER BY 1, 2
    """,
    "monthly_sentiment": """
        CREATE OR REPLACE VIEW monthly_sentiment AS
        SELECT date_trunc('month', c.start_time) AS month,
               AVG(CASE e.sentiment WHEN 'positive' THEN 1
                                    WHEN 'negative' THEN -1
                                    ELSE 0 END) AS sentiment_score,
               COUNT(*) AS conversation_count
        FROM emotions e
        JOIN conversations c USING (conversation_id)
        WHERE NOT e.parse_failed
        GROUP BY 1
        ORDER BY 1
    """,
    "monthly_scores": """
        CREATE OR REPLACE VIEW monthly_scores AS
        SELECT date_trunc('month', c.start_time) AS month,
               AVG(e.affection_score) AS affection_score,
               AVG(e.conflict_score) AS conflict_score,
               AVG(e.support_score) AS support_score
        FROM emotions e
        JOIN conversations c USING (conversation_id)
        WHERE NOT e.parse_failed
        GROUP BY 1
        ORDER BY 1
    """,
    "emotion_distribution": """
        CREATE OR REPLACE VIEW emotion_distribution AS
        SELECT primary_emotion,
               COUNT(*) AS count
        FROM emotions
        WHERE NOT parse_failed AND primary_emotion <> 'unknown'
        GROUP BY 1
        ORDER BY count DESC
        LIMIT 10
    """,
    "response_times": """
        CREATE OR REPLACE VIEW response_times AS
        WITH ordered AS (
            SELECT timestamp,
                   sender,
                   LAG(sender) OVER (ORDER BY timestamp) AS prev_sender,
                   LAG(timestamp) OVER (ORDER BY timestamp) AS prev_timestamp
            FROM messages
            WHERE NOT is_system
        ),
        replies AS (
            SELECT date_trunc('month', timestamp) AS month,
                   sender AS responder,
                   date_diff('minute', prev_timestamp, timestamp) AS response_minutes
            FROM ordered
            WHERE prev_sender IS NOT NULL
              AND prev_sender <> sender
              AND date_diff('minute', prev_timestamp, timestamp) BETWEEN 0 AND 1440
        )
        SELECT month,
               responder,
               median(response_minutes) AS median_response_minutes,
               COUNT(*) AS reply_count
        FROM replies
        GROUP BY 1, 2
        ORDER BY 1, 2
    """,
    "initiation_rate": """
        CREATE OR REPLACE VIEW initiation_rate AS
        WITH initiators AS (
            SELECT c.conversation_id,
                   (
                       SELECT m.sender
                       FROM messages m
                       WHERE m.timestamp BETWEEN c.start_time AND c.end_time
                         AND NOT m.is_system
                       ORDER BY m.timestamp
                       LIMIT 1
                   ) AS initiator
            FROM conversations c
        )
        SELECT initiator,
               COUNT(*) AS conversations_started
        FROM initiators
        WHERE initiator IS NOT NULL
        GROUP BY 1
        ORDER BY conversations_started DESC
    """,
    "conversation_lengths": """
        CREATE OR REPLACE VIEW conversation_lengths AS
        SELECT message_count,
               COUNT(*) AS num_conversations
        FROM conversations
        GROUP BY 1
        ORDER BY 1
    """,
    "yearly_summary": """
        CREATE OR REPLACE VIEW yearly_summary AS
        SELECT date_trunc('year', c.start_time) AS year,
               COUNT(*) AS conversation_count,
               AVG(e.affection_score) AS avg_affection,
               AVG(e.conflict_score) AS avg_conflict,
               AVG(e.support_score) AS avg_support,
               AVG(CASE e.sentiment WHEN 'positive' THEN 1
                                    WHEN 'negative' THEN -1
                                    ELSE 0 END) AS avg_sentiment
        FROM conversations c
        LEFT JOIN emotions e USING (conversation_id)
        GROUP BY 1
        ORDER BY 1
    """,
}


def build_views(con: duckdb.DuckDBPyConnection, config: Config) -> list[str]:
    """Create all base and analytic views on an open DuckDB connection.

    Args:
        con: An open DuckDB connection.
        config: Loaded pipeline configuration.

    Returns:
        The names of the analytic views created.
    """
    processed = config.paths.processed_dir
    con.execute(_base_view_sql("messages", processed / "messages.parquet", _EMPTY_MESSAGES))
    con.execute(
        _base_view_sql("conversations", processed / "conversations.parquet", _EMPTY_CONVERSATIONS)
    )
    con.execute(_base_view_sql("emotions", processed / "emotions.parquet", _EMPTY_EMOTIONS))

    for sql in _VIEW_SQL.values():
        con.execute(sql)
    return list(_VIEW_SQL)


def run(config: Config) -> list[str]:
    """Build all analytics views into the configured DuckDB database.

    Args:
        config: Loaded pipeline configuration.

    Returns:
        The names of the analytic views created.
    """
    config.paths.processed_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(config.analytics.duckdb_path))
    try:
        views = build_views(con, config)
    finally:
        con.close()
    log.info("Built %d analytics views in %s", len(views), config.analytics.duckdb_path)
    return views
