"""Logging Utility for Kidney Disease Multi-Model Classification.

Provides standardized, thread-safe logging to both console and log files.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional
from src.utils.paths import get_logs_dir


_LOGGERS = {}


def get_logger(
    name: str = "kidney_classification",
    log_file: Optional[str] = "app.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """Get or configure a standardized logger instance.

    Args:
        name: Name of the logger (typically __name__ of the module).
        log_file: Optional name of the log file inside the logs directory.
                  If set to None, only console logging is enabled.
        level: Logging severity level (e.g., logging.INFO, logging.DEBUG).

    Returns:
        logging.Logger: Configured logger.
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Avoid double logging to root handlers

    # Formatter
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console Handler (stdout)
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File Handler
    if log_file:
        try:
            logs_dir = get_logs_dir()
            file_path = logs_dir / log_file
            file_handler = logging.FileHandler(file_path, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception:
            # Fall back to console only if file handler cannot be created
            pass

    _LOGGERS[name] = logger
    return logger

