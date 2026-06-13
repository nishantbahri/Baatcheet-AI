"""Command-line entry point for the WRIP pipeline.

Exposes each pipeline stage plus orchestration commands. Invoked via the
``wrip`` console script defined in ``pyproject.toml``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import Config, load_config
from src.exceptions import WRIPError
from src.logger import get_logger

log = get_logger("wrip")


def _cmd_parse(config: Config) -> None:
    from src.parser import parse

    parse.run(config)


def _cmd_chunk(config: Config) -> None:
    from src.chunking import chunk

    chunk.run(config)


def _cmd_embed(config: Config, reset: bool = False) -> None:
    from src.embeddings import embed

    embed.run(config, reset=reset)


def _cmd_analyze(config: Config) -> None:
    from src.emotions import analyze

    analyze.run(config)


def _cmd_analytics(config: Config) -> None:
    from src.analytics import analytics

    analytics.run(config)


def _cmd_pipeline(config: Config, reset: bool = False) -> None:
    """Run the full pipeline end-to-end, skipping checkpointed work."""
    log.info("Running full pipeline (reset=%s)", reset)
    _cmd_parse(config)
    _cmd_chunk(config)
    _cmd_embed(config, reset=reset)
    _cmd_analyze(config)
    _cmd_analytics(config)
    log.info("Pipeline complete.")


def _cmd_chat(config: Config, query: str) -> None:
    """Run a single RAG query from the CLI and stream the answer to stdout."""
    from src.rag.chain import RagEngine

    engine = RagEngine(config)
    sources, stream = engine.stream_answer(query)
    log.info("Retrieved %d source conversations", len(sources))
    for token in stream:
        sys.stdout.write(token)
        sys.stdout.flush()
    sys.stdout.write("\n")


def _cmd_dashboard(config: Config) -> None:
    """Launch the Streamlit dashboard."""
    import subprocess

    app = config.project_root / "src" / "dashboard" / "app.py"
    subprocess.run(["streamlit", "run", str(app)], check=False)


def _cmd_eval(config: Config) -> None:
    """Run the emotion-label quality eval against the fixture set."""
    from src.eval import run_eval

    run_eval(config)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="wrip", description="WhatsApp Relationship Intelligence")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("parse", help="Parse the raw export into messages.parquet")
    sub.add_parser("chunk", help="Chunk messages into conversations.parquet")

    embed_p = sub.add_parser("embed", help="Embed conversations into Qdrant")
    embed_p.add_argument("--reset", action="store_true", help="Drop and recreate the collection")

    sub.add_parser("analyze", help="Run emotion analysis into emotions.parquet")
    sub.add_parser("analytics", help="Build DuckDB analytics views")

    pipe_p = sub.add_parser("pipeline", help="Run the full pipeline")
    pipe_p.add_argument(
        "--reset", action="store_true", help="Clear checkpoints + Qdrant collection"
    )

    sub.add_parser("dashboard", help="Launch the Streamlit dashboard")

    chat_p = sub.add_parser("chat", help="Ask a single RAG question from the CLI")
    chat_p.add_argument("--query", required=True, help="The question to ask")

    sub.add_parser("eval", help="Run the emotion-label quality eval")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional argument vector (defaults to ``sys.argv``).

    Returns:
        Process exit code (0 on success, 1 on a handled WRIP error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "parse":
            _cmd_parse(config)
        elif args.command == "chunk":
            _cmd_chunk(config)
        elif args.command == "embed":
            _cmd_embed(config, reset=args.reset)
        elif args.command == "analyze":
            _cmd_analyze(config)
        elif args.command == "analytics":
            _cmd_analytics(config)
        elif args.command == "pipeline":
            _cmd_pipeline(config, reset=args.reset)
        elif args.command == "dashboard":
            _cmd_dashboard(config)
        elif args.command == "chat":
            _cmd_chat(config, args.query)
        elif args.command == "eval":
            _cmd_eval(config)
    except WRIPError as exc:
        log.error("%s", exc)
        return 1
    except FileNotFoundError as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
