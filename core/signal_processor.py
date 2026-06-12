"""
core/signal_processor.py
========================
Validates incoming trading signals, deduplicates them, and applies
multi-timeframe confirmation logic before forwarding to the trade manager.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from datetime import datetime, timedelta
from typing import Deque, Dict, Optional, Set

from config.settings import TimeframeMode, get_settings
from core.models import CrossoverType, Signal, SignalType

logger = logging.getLogger(__name__)


class SignalProcessor:
    """
    Validates, deduplicates, and filters trading signals.

    Responsibilities:
    - Validate signal payload structure
    - Prevent duplicate signals (same bar + same direction)
    - Apply multi-timeframe confirmation if configured
    - Cache recent signals for replay-attack prevention
    - Expose signal history for debugging
    """

    def __init__(self, max_history: int = 100) -> None:
        """
        Initialize the signal processor.

        Args:
            max_history: Maximum number of processed signal hashes to cache.
        """
        self._settings = get_settings()
        self._processed_hashes: Set[str] = set()
        self._signal_history: Deque[Signal] = deque(maxlen=max_history)
        # MTF state: timeframe -> latest signal type
        self._mtf_state: Dict[str, SignalType] = {}
        logger.info(
            "SignalProcessor initialized | mode=%s | primary=%s",
            self._settings.timeframe_mode,
            self._settings.primary_timeframe,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, signal: Signal) -> Optional[Signal]:
        """
        Process a raw signal through all validation/filtering layers.

        Returns the (possibly annotated) signal if it should be acted upon,
        or None if it should be discarded.

        Args:
            signal: Raw Signal object from strategy or webhook.

        Returns:
            Validated Signal or None.
        """
        logger.debug("Processing signal: %s @ %s", signal.signal_type, signal.price)

        # 1. Basic structural validation
        if not self._validate_signal(signal):
            return None

        # 2. Duplicate check
        sig_hash = self._compute_hash(signal)
        if sig_hash in self._processed_hashes:
            logger.warning(
                "Duplicate signal rejected | symbol=%s | type=%s | bar=%s",
                signal.symbol,
                signal.signal_type,
                signal.bar_time,
            )
            return None

        # 3. Record the signal in MTF state
        self._mtf_state[signal.timeframe] = signal.signal_type

        # 4. MTF confirmation (only for actionable signals, not FLAT)
        if signal.signal_type != SignalType.FLAT:
            if not self._check_mtf_confirmation(signal):
                logger.info(
                    "Signal filtered by MTF confirmation | type=%s | tf=%s",
                    signal.signal_type,
                    signal.timeframe,
                )
                return None
            signal.confirmed = True

        # 5. Mark as processed
        self._processed_hashes.add(sig_hash)
        # Keep the set from growing unbounded
        if len(self._processed_hashes) > 10_000:
            self._processed_hashes.clear()
            logger.debug("Cleared signal hash cache (size limit reached)")

        self._signal_history.appendleft(signal)

        logger.info(
            "Signal accepted | symbol=%s | type=%s | price=%.5f | bar=%s | tf=%s",
            signal.symbol,
            signal.signal_type,
            signal.price,
            signal.bar_time,
            signal.timeframe,
        )
        return signal

    def get_recent_signals(self, limit: int = 10) -> list[Signal]:
        """Return the most recent processed signals."""
        return list(self._signal_history)[:limit]

    def reset_mtf_state(self) -> None:
        """Clear multi-timeframe signal state. Useful for testing."""
        self._mtf_state.clear()

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _validate_signal(self, signal: Signal) -> bool:
        """
        Validate signal has required fields and sensible values.

        Args:
            signal: Signal to validate.

        Returns:
            True if valid.
        """
        if not signal.symbol:
            logger.error("Signal rejected: empty symbol")
            return False

        if signal.price <= 0:
            logger.error("Signal rejected: non-positive price %.5f", signal.price)
            return False

        if signal.signal_type not in (SignalType.LONG, SignalType.SHORT, SignalType.FLAT):
            logger.error("Signal rejected: unknown type %s", signal.signal_type)
            return False

        # Staleness check — reject signals older than max_age
        age = (datetime.utcnow() - signal.created_at).total_seconds()
        max_age = self._settings.webhook_max_age_seconds
        if age > max_age:
            logger.warning(
                "Signal rejected: too old | age=%.1fs | max=%ds",
                age,
                max_age,
            )
            return False

        return True

    def _compute_hash(self, signal: Signal) -> str:
        """
        Compute a deterministic hash for a signal to detect duplicates.

        Hash is based on: symbol + type + bar_time.
        This correctly handles the case where the same bar close
        fires the signal twice (e.g., webhook retry).

        Args:
            signal: Signal to hash.

        Returns:
            Hex digest string.
        """
        key = f"{signal.symbol}:{signal.signal_type}:{signal.bar_time.isoformat()}"
        return hashlib.sha256(key.encode()).hexdigest()

    def _check_mtf_confirmation(self, signal: Signal) -> bool:
        """
        Check whether higher-timeframe signals confirm the primary signal.

        In SINGLE mode: always confirmed.
        In MULTI mode: all confirmation timeframes must show the same direction.

        Args:
            signal: The signal from the primary timeframe.

        Returns:
            True if confirmed.
        """
        if self._settings.timeframe_mode == TimeframeMode.SINGLE:
            return True

        # Only the primary timeframe signal needs confirmation from higher TFs
        if signal.timeframe != self._settings.primary_timeframe.value:
            # This is a higher TF signal — just record state
            return True

        confirmation_tfs = [
            tf.value for tf in self._settings.confirmation_timeframes
        ]

        for tf in confirmation_tfs:
            tf_state = self._mtf_state.get(tf)
            if tf_state is None:
                logger.warning(
                    "MTF confirmation: no state for TF=%s, rejecting signal", tf
                )
                return False
            if tf_state != signal.signal_type:
                logger.info(
                    "MTF confirmation failed | primary=%s | %s=%s",
                    signal.signal_type,
                    tf,
                    tf_state,
                )
                return False

        logger.debug("MTF confirmation passed for %s", signal.signal_type)
        return True