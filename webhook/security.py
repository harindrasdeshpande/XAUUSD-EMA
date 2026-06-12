"""
webhook/security.py
===================
Security middleware for the webhook server.

Provides:
- HMAC-based secret key verification
- Timestamp freshness validation (anti-replay)
- Duplicate request prevention via request ID cache
- Structured security logging
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from collections import OrderedDict
from datetime import datetime, timedelta
from threading import Lock
from typing import Optional

from config.settings import get_settings

logger = logging.getLogger(__name__)

# Maximum number of request IDs to cache for duplicate detection
_MAX_CACHE_SIZE = 10_000


class SecurityManager:
    """
    Handles all webhook request security checks.

    Thread-safe: the seen-requests cache uses a Lock.

    Security layers:
    1. Secret key verification (constant-time comparison)
    2. Timestamp freshness (prevent replayed old requests)
    3. Duplicate request ID rejection (prevent double-execution)
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        # LRU-style seen-request cache (OrderedDict for eviction)
        self._seen_requests: OrderedDict[str, float] = OrderedDict()
        self._lock = Lock()
        logger.info("SecurityManager initialized | max_age=%ds", self._settings.webhook_max_age_seconds)

    # ── Public API ────────────────────────────────────────────────────────────

    def verify_secret(self, provided_secret: str) -> bool:
        """
        Verify the provided secret against the configured secret key.

        Uses hmac.compare_digest for constant-time comparison to prevent
        timing attacks.

        Args:
            provided_secret: Secret from the incoming request payload.

        Returns:
            True if secrets match.
        """
        expected = self._settings.webhook_secret_key
        match = hmac.compare_digest(
            provided_secret.encode("utf-8"),
            expected.encode("utf-8"),
        )
        if not match:
            logger.warning("Secret key mismatch — request rejected")
        return match

    def verify_timestamp(self, timestamp_str: str) -> bool:
        """
        Verify that a request timestamp is within the allowed freshness window.

        Prevents replay attacks by rejecting requests older than
        webhook_max_age_seconds from settings.

        Args:
            timestamp_str: ISO or Unix timestamp string from request.

        Returns:
            True if timestamp is fresh enough.
        """
        try:
            request_time = self._parse_timestamp(timestamp_str)
        except Exception as exc:
            logger.warning("Cannot parse timestamp %r: %s", timestamp_str, exc)
            return False

        age = abs((datetime.utcnow() - request_time).total_seconds())
        max_age = self._settings.webhook_max_age_seconds

        if age > max_age:
            logger.warning(
                "Stale timestamp rejected | age=%.1fs | max=%ds | ts=%s",
                age, max_age, timestamp_str,
            )
            return False

        return True

    def is_duplicate(self, request_id: str) -> bool:
        """
        Check if this request ID has been seen recently.

        Request IDs are cached with eviction when the cache grows beyond
        _MAX_CACHE_SIZE entries.

        Args:
            request_id: Unique identifier for this request (e.g. hash of payload).

        Returns:
            True if this is a duplicate (already seen).
        """
        with self._lock:
            if request_id in self._seen_requests:
                logger.warning("Duplicate request rejected | id=%s", request_id[:16])
                return True

            # Add to cache
            self._seen_requests[request_id] = time.monotonic()
            self._seen_requests.move_to_end(request_id)

            # Evict oldest entries
            while len(self._seen_requests) > _MAX_CACHE_SIZE:
                self._seen_requests.popitem(last=False)

            return False

    def build_request_id(self, symbol: str, action: str, timestamp: str) -> str:
        """
        Build a deterministic request ID from key alert fields.

        Used to detect duplicate webhook deliveries (TradingView may
        retry on network failure).

        Args:
            symbol:    Alert symbol.
            action:    Alert action (BUY/SELL/CLOSE).
            timestamp: Alert timestamp string.

        Returns:
            SHA-256 hex digest.
        """
        key = f"{symbol}:{action}:{timestamp}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    # ── Private Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _parse_timestamp(ts: str) -> datetime:
        """
        Parse a timestamp string into UTC datetime.

        Args:
            ts: ISO 8601 string or Unix timestamp (seconds or milliseconds).

        Returns:
            datetime in UTC.

        Raises:
            ValueError: If string cannot be parsed.
        """
        ts = ts.strip()

        if ts.isdigit():
            numeric = int(ts)
            if numeric > 10_000_000_000:
                return datetime.utcfromtimestamp(numeric / 1000)
            return datetime.utcfromtimestamp(numeric)

        for fmt in (
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%d %H:%M:%S",
        ):
            try:
                return datetime.strptime(ts, fmt)
            except ValueError:
                continue

        raise ValueError(f"Unparseable timestamp: {ts!r}")