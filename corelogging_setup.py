"""
core/logging_setup.py
=====================
Configures the application-wide logging system.

Features:
- Rotating file handler (size-based, configurable)
- Coloured console output (via colorlog)
- Separate ERROR/CRITICAL log file
- Structured format with timestamp, level, module, line number
- One-call setup: call configure_logging() at application entry point
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from config.settings import get_settings

# ── Log format ────────────────────────────────────────────────────────────────
_FILE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)-35s | %(lineno)-4d | %(message)s"
)
_CONSOLE_FORMAT = (
    "%(log_color)s%(asctime)s | %(levelname)-8s%(reset)s | "
    "%(cyan)s%(name)-30s%(reset)s | %(message)s"
)
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging() -> None:
    """
    Configure application-wide logging.

    Sets up:
    - Root logger at configured level
    - Rotating file handler → logs/trading.log
    - Separate error log    → logs/errors.log
    - Coloured console handler (stdout)

    Should be called once at application startup before any other imports
    that trigger logging.
    """
    settings = get_settings()
    log_dir: Path = settings.log_dir_path

    # ── Root logger ───────────────────────────────────────────────────────────
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Handlers apply their own filters

    numeric_level = getattr(logging, settings.log_level.value, logging.INFO)

    # Clear any existing handlers (avoid double-logging on reload)
    root_logger.handlers.clear()

    # ── Main rotating file handler ────────────────────────────────────────────
    main_handler = logging.handlers.RotatingFileHandler(
        filename=log_dir / "trading.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    main_handler.setLevel(numeric_level)
    main_handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(main_handler)

    # ── Error-only log file ───────────────────────────────────────────────────
    error_handler = logging.handlers.RotatingFileHandler(
        filename=log_dir / "errors.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(error_handler)

    # ── MT5 activity log ──────────────────────────────────────────────────────
    mt5_handler = logging.handlers.RotatingFileHandler(
        filename=log_dir / "mt5.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    mt5_handler.setLevel(logging.DEBUG)
    mt5_handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT))
    mt5_logger = logging.getLogger("broker.mt5_broker")
    mt5_logger.addHandler(mt5_handler)

    # ── Console handler ───────────────────────────────────────────────────────
    try:
        import colorlog
        console_handler = colorlog.StreamHandler(sys.stdout)
        console_handler.setFormatter(
            colorlog.ColoredFormatter(
                _CONSOLE_FORMAT,
                datefmt=_DATE_FORMAT,
                log_colors={
                    "DEBUG":    "white",
                    "INFO":     "green",
                    "WARNING":  "yellow",
                    "ERROR":    "red",
                    "CRITICAL": "bold_red",
                },
            )
        )
    except ImportError:
        # Fallback to plain console handler if colorlog not installed
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(
            logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT)
        )

    console_handler.setLevel(numeric_level)
    root_logger.addHandler(console_handler)

    # ── Silence noisy third-party loggers ─────────────────────────────────────
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("apscheduler").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

    logging.getLogger(__name__).info(
        "Logging configured | level=%s | log_dir=%s",
        settings.log_level.value,
        log_dir,
    )