"""Logging configuration using Rich for readable structured output."""

import logging

from rich.logging import RichHandler


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once with consistent formatting."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(message)s",
        datefmt="[%Y-%m-%d %H:%M:%S]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
        force=True,
    )
