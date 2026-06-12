"""
webhook/schemas.py
==================
Pydantic models for webhook request validation and API responses.

TradingView Alert JSON formats supported:

    BUY signal:
    {
        "symbol": "XAUUSD",
        "action": "BUY",
        "price": "{{close}}",
        "time": "{{timenow}}",
        "timeframe": "H4",
        "secret": "your_secret_key"
    }

    SELL signal:
    {
        "symbol": "XAUUSD",
        "action": "SELL",
        "price": "{{close}}",
        "time": "{{timenow}}",
        "timeframe": "H4",
        "secret": "your_secret_key"
    }

    CLOSE/FLAT signal:
    {
        "symbol": "XAUUSD",
        "action": "CLOSE",
        "price": "{{close}}",
        "time": "{{timenow}}",
        "secret": "your_secret_key"
    }
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class WebhookAction(str, Enum):
    """Supported action strings from TradingView alerts."""
    BUY = "BUY"
    SELL = "SELL"
    CLOSE = "CLOSE"
    FLAT = "FLAT"


class AlertPayload(BaseModel):
    """
    Validated incoming TradingView webhook alert.

    TradingView sends price and time as template strings which resolve
    to numbers/ISO strings at runtime. We accept both str and float
    for price to handle both raw and template-filled values.
    """

    symbol: str = Field(..., min_length=3, max_length=20, description="Trading symbol")
    action: WebhookAction = Field(..., description="Signal direction: BUY | SELL | CLOSE")
    price: float = Field(..., gt=0, description="Bar close price at signal time")
    time: str = Field(..., description="Signal timestamp (ISO 8601 or Unix ms string)")
    timeframe: str = Field(default="H4", description="Chart timeframe that fired the alert")
    secret: str = Field(..., min_length=8, description="Shared secret for request authentication")
    comment: Optional[str] = Field(default=None, description="Optional label or comment")

    @field_validator("price", mode="before")
    @classmethod
    def coerce_price(cls, v) -> float:
        """Accept price as str or float (TradingView sends it as string)."""
        try:
            return float(v)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"price must be numeric, got: {v!r}") from exc

    @field_validator("symbol")
    @classmethod
    def normalise_symbol(cls, v: str) -> str:
        """Uppercase and strip whitespace from symbol."""
        return v.strip().upper()

    @field_validator("timeframe")
    @classmethod
    def normalise_timeframe(cls, v: str) -> str:
        """Uppercase timeframe string."""
        return v.strip().upper()

    @property
    def parsed_time(self) -> datetime:
        """
        Parse the time field into a datetime object.

        Handles:
        - Unix milliseconds (13-digit int string): "1700000000000"
        - Unix seconds (10-digit int string): "1700000000"
        - ISO 8601: "2024-01-15T12:00:00Z"
        """
        t = self.time.strip()

        # Try numeric (Unix timestamp)
        if t.isdigit():
            ts = int(t)
            if ts > 10_000_000_000:  # milliseconds
                return datetime.utcfromtimestamp(ts / 1000)
            return datetime.utcfromtimestamp(ts)

        # Try ISO formats
        for fmt in (
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%fZ",
        ):
            try:
                return datetime.strptime(t, fmt)
            except ValueError:
                continue

        raise ValueError(f"Cannot parse time string: {t!r}")

    model_config = {"str_strip_whitespace": True}


class WebhookResponse(BaseModel):
    """Standard response returned by the webhook endpoint."""
    status: str           # "accepted" | "rejected" | "duplicate" | "error"
    message: str
    signal_id: Optional[int] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthResponse(BaseModel):
    """Response for the /health endpoint."""
    status: str = "ok"
    version: str = "1.0.0"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    broker_connected: bool = False
    db_ok: bool = False