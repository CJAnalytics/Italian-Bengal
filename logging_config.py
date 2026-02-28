"""
Structured logging for PrudenceAI. Use get_logger(__name__) in modules.
"""
import logging
import os
import sys

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
LOG_FORMAT = os.environ.get("LOG_FORMAT", "json")  # "json" or "text"


def get_logger(name: str) -> logging.Logger:
    """Return a logger for the given module name."""
    return logging.getLogger(name)


def configure_logging():
    """Configure root logger and format. Call once at app startup."""
    level = getattr(logging, LOG_LEVEL, logging.INFO)
    logging.basicConfig(
        level=level,
        stream=sys.stdout,
        format=(
            '{"time":"%(asctime)s","level":"%(levelname)s","name":"%(name)s","msg":%(message)s}'
            if LOG_FORMAT == "json"
            else "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ),
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    # Reduce noise from third-party libs
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
