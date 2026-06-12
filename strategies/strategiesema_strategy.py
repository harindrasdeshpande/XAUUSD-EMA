"""
strategies/ema_strategy.py
==========================
EMA 50/200 crossover strategy for XAUUSD.

Design principles (non-repainting guarantee):
- Crossover is detected by comparing EMA values on BAR[-2] vs BAR[-1]
  (the two most recent CLOSED bars). The current live bar is never used.
- Strategy receives only completed OHLCV bars from the broker (the
  MT5Broker.get_bars() call strips the live bar before returning).
- EMA calculation uses pandas ewm() which is forward-looking-free when
  applied to a closed bar series in ascending time order.

Signal logic:
    LONG:  ema_fast[-2] <= ema_slow[-2]  AND  ema_fast[-1] > ema_slow[-1]
    SHORT: ema_fast[-2] >= ema_slow[-2]  AND  ema_fast[-1] < ema_slow[-1]
    FLAT:  No crossover detected

ATR is also computed for use by RiskManager in stop-loss calculation.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import get_settings
from core.models import CrossoverType, Signal, SignalType

logger = logging.getLogger(__name__)


class EMAStrategy:
    """
    EMA 50 / EMA 200 crossover strategy.

    Evaluates a closed OHLCV DataFrame and returns a Signal if a crossover
    is detected on the most recent confirmed bar.

    Attributes:
        fast_period: Fast EMA period (default 50)
        slow_period: Slow EMA period (default 200)
        atr_period:  ATR period for stop-loss sizing (default 14)
    """

    def __init__(
        self,
        symbol: str = "XAUUSD",
        timeframe: str = "H4",
        fast_period: Optional[int] = None,
        slow_period: Optional[int] = None,
        atr_period: int = 14,
    ) -> None:
        """
        Initialize EMA strategy.

        Args:
            symbol:      Trading instrument.
            timeframe:   Timeframe string ('D1', 'H4', 'H1').
            fast_period: EMA fast period. Defaults to settings.ema_fast_period.
            slow_period: EMA slow period. Defaults to settings.ema_slow_period.
            atr_period:  ATR period for volatility measurement.
        """
        settings = get_settings()
        self._symbol = symbol
        self._timeframe = timeframe
        self._fast = fast_period or settings.ema_fast_period
        self._slow = slow_period or settings.ema_slow_period
        self._atr_period = atr_period
        self._last_signal_type: Optional[SignalType] = None

        logger.info(
            "EMAStrategy initialized | symbol=%s | tf=%s | fast=%d | slow=%d",
            symbol, timeframe, self._fast, self._slow,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(self, bars: pd.DataFrame) -> Optional[Signal]:
        """
        Evaluate the latest closed bars for an EMA crossover signal.

        Args:
            bars: DataFrame with columns [time, open, high, low, close, volume],
                  sorted oldest-first. Must contain at least slow_period + 2 rows.
                  ALL rows must be confirmed closed bars (no live bar).

        Returns:
            Signal if a crossover was detected on the last closed bar, else None.

        Raises:
            ValueError: If bars DataFrame is missing required columns.
        """
        required_cols = {"time", "open", "high", "low", "close"}
        missing = required_cols - set(bars.columns)
        if missing:
            raise ValueError(f"bars DataFrame missing columns: {missing}")

        min_rows = self._slow + 2
        if len(bars) < min_rows:
            logger.warning(
                "Insufficient bars for EMA calculation | got=%d | need=%d",
                len(bars), min_rows,
            )
            return None

        # ── Compute indicators ────────────────────────────────────────────────
        df = bars.copy()
        df = self._compute_indicators(df)

        # ── Detect crossover on last closed bar ───────────────────────────────
        crossover = self._detect_crossover(df)

        if crossover == CrossoverType.NONE:
            logger.debug("No crossover on %s %s", self._symbol, self._timeframe)
            return None

        # ── Build Signal ──────────────────────────────────────────────────────
        last_bar = df.iloc[-1]
        signal_type = (
            SignalType.LONG if crossover == CrossoverType.BULLISH else SignalType.SHORT
        )

        # Get ATR for risk manager
        atr_value = float(last_bar.get("atr", 0.0)) if "atr" in df.columns else None

        bar_time = (
            last_bar["time"].to_pydatetime()
            if hasattr(last_bar["time"], "to_pydatetime")
            else datetime.utcnow()
        )

        signal = Signal(
            signal_type=signal_type,
            symbol=self._symbol,
            timeframe=self._timeframe,
            bar_time=bar_time,
            price=float(last_bar["close"]),
            crossover=crossover,
            confirmed=False,  # Confirmed downstream by SignalProcessor
            source="PYTHON_ENGINE",
            raw_payload={
                "ema_fast": float(last_bar["ema_fast"]),
                "ema_slow": float(last_bar["ema_slow"]),
                "atr": atr_value,
            },
        )

        logger.info(
            "Crossover detected | %s | type=%s | bar=%s | close=%.5f | "
            "ema_fast=%.5f | ema_slow=%.5f",
            self._symbol,
            signal_type,
            bar_time,
            float(last_bar["close"]),
            float(last_bar["ema_fast"]),
            float(last_bar["ema_slow"]),
        )

        self._last_signal_type = signal_type
        return signal

    def get_indicators(self, bars: pd.DataFrame) -> pd.DataFrame:
        """
        Compute and attach all indicators to the bar DataFrame.

        Useful for backtesting and debugging.

        Args:
            bars: OHLCV DataFrame (oldest-first).

        Returns:
            DataFrame with added columns: ema_fast, ema_slow, atr, crossover.
        """
        df = bars.copy()
        df = self._compute_indicators(df)
        df["crossover_label"] = df.apply(self._label_crossover_row, axis=1)
        return df

    @property
    def last_signal_type(self) -> Optional[SignalType]:
        """Return the most recently generated signal type."""
        return self._last_signal_type

    # ── Private Methods ───────────────────────────────────────────────────────

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute EMA fast, EMA slow, and ATR on the closed-bar series.

        EMA uses pandas ewm() with adjust=False, which is equivalent to
        the standard recursive EMA formula:
            EMA(t) = alpha * price(t) + (1 - alpha) * EMA(t-1)
            where alpha = 2 / (period + 1)

        ATR formula:
            TR(t)  = max(high-low, |high-close_prev|, |low-close_prev|)
            ATR(t) = EMA of TR over atr_period bars

        Args:
            df: OHLCV DataFrame.

        Returns:
            DataFrame with ema_fast, ema_slow, atr columns added.
        """
        close = df["close"].astype(float)

        # EMA calculation (adjust=False = recursive/standard formula)
        df["ema_fast"] = close.ewm(
            span=self._fast, adjust=False, min_periods=self._fast
        ).mean()
        df["ema_slow"] = close.ewm(
            span=self._slow, adjust=False, min_periods=self._slow
        ).mean()

        # ATR calculation
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = close.shift(1)

        tr = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        df["atr"] = tr.ewm(
            span=self._atr_period, adjust=False, min_periods=self._atr_period
        ).mean()

        return df

    def _detect_crossover(self, df: pd.DataFrame) -> CrossoverType:
        """
        Detect EMA crossover on the two most recent completed bars.

        Uses iloc[-2] and iloc[-1] (not the live bar, which is not in df).

        Crossover detection (bar-close confirmed, non-repainting):
            BULLISH: prev_fast <= prev_slow  AND  curr_fast >  curr_slow
            BEARISH: prev_fast >= prev_slow  AND  curr_fast <  curr_slow

        Args:
            df: DataFrame with ema_fast and ema_slow columns.

        Returns:
            CrossoverType enum value.
        """
        prev = df.iloc[-2]
        curr = df.iloc[-1]

        prev_fast = prev["ema_fast"]
        prev_slow = prev["ema_slow"]
        curr_fast = curr["ema_fast"]
        curr_slow = curr["ema_slow"]

        # NaN guard — both bars must have valid EMA values
        if any(pd.isna(v) for v in [prev_fast, prev_slow, curr_fast, curr_slow]):
            logger.debug("NaN in EMA values — insufficient history for crossover detection")
            return CrossoverType.NONE

        if prev_fast <= prev_slow and curr_fast > curr_slow:
            return CrossoverType.BULLISH

        if prev_fast >= prev_slow and curr_fast < curr_slow:
            return CrossoverType.BEARISH

        return CrossoverType.NONE

    @staticmethod
    def _label_crossover_row(row) -> str:
        """
        Label each bar with its crossover state.

        Used only for indicator output / backtesting visualisation.

        Args:
            row: DataFrame row with ema_fast and ema_slow.

        Returns:
            'ABOVE', 'BELOW', or 'UNKNOWN'.
        """
        if pd.isna(row.get("ema_fast")) or pd.isna(row.get("ema_slow")):
            return "UNKNOWN"
        if row["ema_fast"] > row["ema_slow"]:
            return "ABOVE"
        return "BELOW"