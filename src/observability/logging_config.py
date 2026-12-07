from __future__ import annotations

import logging
import sys

_PACKAGE_LOGGER_NAME = "src"


def configure_logging(level: str = "INFO") -> None:
    """Configure structured console logging for the `src` package idempotently."""
    resolved_level = getattr(logging, level.strip().upper(), logging.INFO)
    package_logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    package_logger.setLevel(resolved_level)

    if not any(getattr(handler, "_tcg_agent_handler", False) for handler in package_logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        setattr(handler, "_tcg_agent_handler", True)
        package_logger.addHandler(handler)
    else:
        for handler in package_logger.handlers:
            handler.setLevel(resolved_level)

    package_logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a module logger scoped under the configured package hierarchy."""
    return logging.getLogger(name)
