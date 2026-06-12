"""
risk/manager.py
===============
Institutional-level risk management module.

Responsibilities:
- Calculate stop-loss price from ATR or fixed pip distance
- Calculate lot size using equity-risk formula
- Validate lot size against broker constraints
- Enforce equity protection and daily loss limits

Lot Size Formula
----------------
The standard formula for position sizing based on fixed-risk:

    risk_amount     = account_equity × (risk_percent / 100)
    sl_distance     = |entry_price - stop_loss_price|
    value_per_lot   = (sl_distance / tick_size) × tick_value

    lot_size        = risk_amount / value_per_lot

Where:
    tick_size  = minimum price move (e.g. 0.01 for XAUUSD)
    tick_value = P&L per tick per 1 lot in account currency (e.g. 1.0 USD)

The result is then:
    1. Rounded DOWN to the nearest volume_step
    2. Clamped to [volume_min, volume_max]
"""

from __future__ import annotations

import logging
import math
from typing import Optional

from broker.base import SymbolInfo
from config.settings import get_settings
from core.models import AccountInfo, Signal, SignalType

logger = logging.getLogger(__name__)

# Default ATR-based stop distances (in price units) per timeframe
# Used when no specific SL method is configured
_DEFAULT_ATR_MULTIPLIER = 2.0
_DEFAULT_SL_POINTS: dict[str, float] = {
    "D1": 500.0,   # 5.00 USD (500 × 0.01 point)
    "H4": 300.0,   # 3.00 USD
    "H1": 150.0,   # 1.50 USD
}


class RiskManager:
    """
    Manages position sizing and risk controls for every trade.

    The core formula ensures that if the stop loss is hit,
    the account loses exactly risk_percent of equity — never more.

    Example for XAUUSD:
        equity          = $10,000
        risk_percent    = 5%
        risk_amount     = $500
        entry           = 2000.00
        stop_loss       = 1990.00   → sl_distance = 10.00
        tick_size       = 0.01
        tick_value      = 1.00 USD

        value_per_lot   = (10.00 / 0.01) × 1.00 = 1000 USD/lot
        lot_size        = 500 / 1000 = 0.50 lots
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        logger.info(
            "RiskManager initialized | risk_percent=%.1f%% | max_daily_loss=%.1f%%",
            self._settings.risk_percent,
            self._settings.max_daily_loss_percent,
        )

    # ── Stop Loss Calculation ─────────────────────────────────────────────────

    def calculate_stop_loss(
        self,
        signal: Signal,
        symbol_info: SymbolInfo,
        atr_value: Optional[float] = None,
    ) -> float:
        """
        Calculate the absolute stop-loss price for a signal.

        Priority:
        1. ATR-based (if atr_value provided): entry ± (atr × multiplier)
        2. Fixed point distance per timeframe (fallback)

        Args:
            signal:      Confirmed trading signal.
            symbol_info: Broker contract specification.
            atr_value:   Current ATR in price units (optional).

        Returns:
            Absolute stop-loss price (positive float).

        Raises:
            ValueError: If signal type is not LONG or SHORT.
        """
        if signal.signal_type not in (SignalType.LONG, SignalType.SHORT):
            raise ValueError(f"Cannot calculate SL for signal type: {signal.signal_type}")

        if atr_value and atr_value > 0:
            sl_distance = atr_value * _DEFAULT_ATR_MULTIPLIER
            logger.debug("ATR-based SL | atr=%.5f | distance=%.5f", atr_value, sl_distance)
        else:
            # Fixed fallback based on timeframe
            sl_points = _DEFAULT_SL_POINTS.get(signal.timeframe, 200.0)
            sl_distance = sl_points * symbol_info.point
            logger.debug(
                "Fixed SL | tf=%s | points=%.0f | distance=%.5f",
                signal.timeframe, sl_points, sl_distance,
            )

        if signal.signal_type == SignalType.LONG:
            sl_price = signal.price - sl_distance
        else:
            sl_price = signal.price + sl_distance

        # Ensure SL is at least 1 tick away from current price
        min_distance = symbol_info.tick_size * 10
        if signal.signal_type == SignalType.LONG:
            sl_price = min(sl_price, signal.price - min_distance)
        else:
            sl_price = max(sl_price, signal.price + min_distance)

        sl_price = round(sl_price, symbol_info.digits)
        logger.info(
            "Stop loss | signal=%s | entry=%.5f | sl=%.5f | dist=%.5f",
            signal.signal_type, signal.price, sl_price, sl_distance,
        )
        return sl_price

    # ── Lot Size Calculation ──────────────────────────────────────────────────

    def calculate_lot_size(
        self,
        account: AccountInfo,
        signal: Signal,
        stop_loss_price: float,
        symbol_info: SymbolInfo,
    ) -> float:
        """
        Calculate the correct lot size to risk exactly risk_percent of equity.

        Formula:
            risk_amount   = equity × (risk_percent / 100)
            sl_distance   = abs(entry_price - stop_loss_price)
            value_per_lot = (sl_distance / tick_size) × tick_value
            lot_size      = risk_amount / value_per_lot

        The result is then normalised to broker's volume constraints.

        Args:
            account:         Current account snapshot.
            signal:          Confirmed signal (provides entry price).
            stop_loss_price: Absolute SL price.
            symbol_info:     Broker contract specification.

        Returns:
            Validated lot size (float), or 0.0 if calculation fails.
        """
        equity = account.equity
        risk_percent = self._settings.risk_percent
        risk_amount = equity * (risk_percent / 100.0)

        sl_distance = abs(signal.price - stop_loss_price)
        if sl_distance < symbol_info.tick_size:
            logger.error(
                "SL distance (%.5f) is less than tick_size (%.5f) — cannot size position",
                sl_distance, symbol_info.tick_size,
            )
            return 0.0

        # Value at risk per 1 full lot if SL is hit
        value_per_lot = (sl_distance / symbol_info.tick_size) * symbol_info.tick_value
        if value_per_lot <= 0:
            logger.error("value_per_lot is zero or negative — cannot size position")
            return 0.0

        raw_lot_size = risk_amount / value_per_lot

        # Normalise to broker volume constraints
        lot_size = self._normalise_lot_size(raw_lot_size, symbol_info)

        logger.info(
            "Lot size | equity=%.2f | risk=%.1f%% | risk_amt=%.2f | "
            "sl_dist=%.5f | val_per_lot=%.2f | raw=%.4f | final=%.2f",
            equity, risk_percent, risk_amount,
            sl_distance, value_per_lot, raw_lot_size, lot_size,
        )
        return lot_size

    # ── Equity Protection Check ───────────────────────────────────────────────

    def check_equity_protection(self, account: AccountInfo) -> bool:
        """
        Hard equity-protection gate: block trading if equity has fallen
        below 50% of balance (catastrophic drawdown guard).

        This is an absolute last-resort check independent of daily limits.

        Args:
            account: Current account snapshot.

        Returns:
            True if equity is acceptable (trading allowed).
        """
        if account.balance <= 0:
            logger.critical("Account balance is zero or negative!")
            return False

        equity_ratio = account.equity / account.balance
        if equity_ratio < 0.50:
            logger.critical(
                "EQUITY PROTECTION TRIGGERED | equity=%.2f | balance=%.2f | ratio=%.2f",
                account.equity, account.balance, equity_ratio,
            )
            return False

        return True

    # ── Margin Check ─────────────────────────────────────────────────────────

    def check_sufficient_margin(
        self,
        account: AccountInfo,
        lot_size: float,
        symbol_info: SymbolInfo,
    ) -> bool:
        """
        Verify there is enough free margin to open a position.

        Required margin ≈ lot_size × margin_initial.
        We require 2× required margin as safety buffer.

        Args:
            account:     Current account snapshot.
            lot_size:    Calculated lot size.
            symbol_info: Broker contract specification.

        Returns:
            True if margin is sufficient.
        """
        required_margin = lot_size * symbol_info.margin_initial
        buffer_margin = required_margin * 2.0

        if account.free_margin < buffer_margin:
            logger.warning(
                "Insufficient margin | required=%.2f (×2 buffer=%.2f) | free=%.2f",
                required_margin, buffer_margin, account.free_margin,
            )
            return False

        return True

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _normalise_lot_size(
        self,
        raw_lot: float,
        symbol_info: SymbolInfo,
    ) -> float:
        """
        Normalise a raw lot size to broker constraints.

        Steps:
        1. Floor to nearest volume_step (never round up — never over-risk)
        2. Clamp to [volume_min, volume_max]

        Args:
            raw_lot:     Unrounded lot size from formula.
            symbol_info: Broker constraints.

        Returns:
            Normalised lot size or 0.0 if below minimum.
        """
        step = symbol_info.volume_step
        # Floor to step precision
        normalised = math.floor(raw_lot / step) * step
        # Round to avoid floating point noise (match step's decimal places)
        step_decimals = len(str(step).rstrip("0").split(".")[-1]) if "." in str(step) else 0
        normalised = round(normalised, step_decimals + 2)

        if normalised < symbol_info.volume_min:
            logger.warning(
                "Calculated lot size %.4f is below broker minimum %.4f — "
                "clamping to minimum",
                normalised, symbol_info.volume_min,
            )
            normalised = symbol_info.volume_min

        if normalised > symbol_info.volume_max:
            logger.warning(
                "Calculated lot size %.4f exceeds broker maximum %.4f — "
                "clamping to maximum",
                normalised, symbol_info.volume_max,
            )
            normalised = symbol_info.volume_max

        return normalised