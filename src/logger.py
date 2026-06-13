"""Centralised logging setup for WRIP."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with a stderr StreamHandler.

    Args:
        name: Logger name, conventionally ``__name__`` of the calling module.

    Returns:
        A configured :class:`logging.Logger` that writes to stderr. Repeated
        calls with the same name return the same logger without adding
        duplicate handlers.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
