"""
config/settings.py
==================
Central configuration management using pydantic-settings.
Loads from environment variables and .env file.
All settings are validated and typed.
"""

from __future__ import annotations

import os
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TimeframeMode(str, Enum):
    """Trading timeframe mode."""
    SINGLE = "SINGLE"
    MULTI = "MULTI"


class Timeframe(str, Enum):
    """Supported trading timeframes."""
    D1 = "D1"
    H4 = "H4"
    H1 = "H1"


class LogLevel(str, Enum):
    """Log level options."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / .env file.

    All values can be overridden via environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── MT5 Broker ──────────────────────────────────────────────────────────
    mt5_login: int = Field(..., description="MT5 account login number")
    mt5_password: str = Field(..., description="MT5 account password")
    mt5_server: str = Field(..., description="MT5 broker server name")
    mt5_path: Optional[str] = Field(
        default=None,
        description="Optional path to MT5 terminal executable"
    )
    mt5_timeout: int = Field(default=60000, description="MT5 connection timeout ms")
    mt5_retry_attempts: int = Field(default=3, description="MT5 retry count on failure")
    mt5_retry_delay: float = Field(default=2.0, description="Seconds between retries")

    # ── Webhook Security ─────────────────────────────────────────────────────
    webhook_secret_key: str = Field(
        ...,
        min_length=32,
        description="Secret key for webhook authentication"
    )
    webhook_host: str = Field(default="0.0.0.0")
    webhook_port: int = Field(default=8000, ge=1024, le=65535)
    webhook_max_age_seconds: int = Field(
        default=30,
        description="Max allowed age of incoming webhook timestamp"
    )

    # ── Trading ──────────────────────────────────────────────────────────────
    symbol: str = Field(default="XAUUSD")
    risk_percent: float = Field(default=5.0, ge=0.1, le=100.0)
    max_daily_loss_percent: float = Field(default=10.0, ge=0.1, le=100.0)
    max_active_trades: int = Field(default=1, ge=1, le=10)
    slippage_points: int = Field(default=10, description="Allowed slippage in points")
    magic_number: int = Field(default=202401, description="MT5 magic number for orders")

    # ── EMA Parameters ───────────────────────────────────────────────────────
    ema_fast_period: int = Field(default=50, ge=5, le=500)
    ema_slow_period: int = Field(default=200, ge=10, le=1000)

    # ── Timeframe ────────────────────────────────────────────────────────────
    timeframe_mode: TimeframeMode = Field(default=TimeframeMode.SINGLE)
    primary_timeframe: Timeframe = Field(default=Timeframe.H4)
    confirmation_timeframes: list[Timeframe] = Field(
        default=[Timeframe.D1],
        description="Higher timeframes required to confirm signal in MULTI mode"
    )

    # ── Database ─────────────────────────────────────────────────────────────
    database_url: str = Field(default="sqlite:///./data/trading.db")

    # ── Logging ──────────────────────────────────────────────────────────────
    log_level: LogLevel = Field(default=LogLevel.INFO)
    log_dir: str = Field(default="./logs")
    log_max_bytes: int = Field(default=10_485_760)  # 10 MB
    log_backup_count: int = Field(default=5)

    # ── Backtesting ──────────────────────────────────────────────────────────
    backtest_data_dir: str = Field(default="./data/historical")
    backtest_report_dir: str = Field(default="./reports")
    backtest_commission_per_lot: float = Field(
        default=7.0,
        description="Round-trip commission per lot in account currency"
    )
    backtest_spread_points: int = Field(
        default=20,
        description="Spread in points to simulate in backtest"
    )

    @field_validator("ema_slow_period")
    @classmethod
    def slow_must_be_greater_than_fast(cls, v: int, info) -> int:
        """Ensure slow EMA period is larger than fast."""
        fast = info.data.get("ema_fast_period", 50)
        if v <= fast:
            raise ValueError(
                f"ema_slow_period ({v}) must be greater than ema_fast_period ({fast})"
            )
        return v

    @model_validator(mode="after")
    def validate_timeframes(self) -> "Settings":
        """Ensure confirmation timeframes make sense."""
        if self.timeframe_mode == TimeframeMode.MULTI:
            if not self.confirmation_timeframes:
                raise ValueError(
                    "confirmation_timeframes must not be empty in MULTI mode"
                )
        return self

    @property
    def log_dir_path(self) -> Path:
        """Return log directory as Path object, creating if needed."""
        p = Path(self.log_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_dir_path(self) -> Path:
        """Return data directory as Path object, creating if needed."""
        p = Path("./data")
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached Settings instance.

    Uses lru_cache so the .env file is only parsed once per process.
    Call get_settings.cache_clear() in tests to reset.
    """
    return Settings()  # type: ignore[call-arg]