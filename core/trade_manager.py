"""
core/trade_manager.py
=====================
Orchestrates trade lifecycle: receives confirmed signals, checks existing
positions, calculates risk, calls broker, and persists results.
"""

from __future__ import annotations

import logging
from datetime import datetime, date
from typing import Optional

from config.settings import get_settings
from core.models import (
    AccountInfo,
    OrderRequest,
    OrderResult,
    OrderType,
    Position,
    Signal,
    SignalType,
    TradeDirection,
)

logger = logging.getLogger(__name__)


class TradeManager:
    """
    Manages the full trade lifecycle for the EMA strategy.

    Responsibilities:
    - Receive confirmed signals from SignalProcessor
    - Enforce maximum active trade limits
    - Enforce daily loss limits
    - Delegate order execution to broker
    - Coordinate risk module for lot sizing
    - Maintain session-level trade state
    """

    def __init__(self, broker, risk_manager, db_manager) -> None:
        """
        Initialize TradeManager.

        Args:
            broker: IBroker implementation (MT5Broker or MockBroker)
            risk_manager: RiskManager instance
            db_manager: DatabaseManager instance
        """
        self._broker = broker
        self._risk = risk_manager
        self._db = db_manager
        self._settings = get_settings()
        self._session_start_equity: Optional[float] = None
        self._daily_loss_triggered: bool = False
        self._daily_reset_date: Optional[date] = None
        logger.info("TradeManager initialized")

    # ── Public API ────────────────────────────────────────────────────────────

    def on_signal(self, signal: Signal) -> Optional[OrderResult]:
        """
        React to a confirmed trading signal.

        Flow:
        1. Refresh account info
        2. Check daily loss limit
        3. Determine action: open / close / reverse / skip
        4. Execute via broker
        5. Persist to DB

        Args:
            signal: Confirmed Signal from SignalProcessor.

        Returns:
            OrderResult if an order was placed, else None.
        """
        logger.info(
            "TradeManager.on_signal | type=%s | price=%.5f",
            signal.signal_type,
            signal.price,
        )

        # ── Reset daily state if new day ──────────────────────────────────────
        self._check_daily_reset()

        # ── Fetch account state ───────────────────────────────────────────────
        account: AccountInfo = self._broker.get_account_info()
        if account is None:
            logger.error("Cannot get account info — skipping signal")
            return None

        # Capture session start equity on first signal of the day
        if self._session_start_equity is None:
            self._session_start_equity = account.equity
            logger.info("Session start equity: %.2f %s", account.equity, account.currency)

        # ── Daily loss limit check ────────────────────────────────────────────
        if self._is_daily_loss_limit_breached(account):
            logger.warning(
                "Daily loss limit breached — no new trades today | equity=%.2f",
                account.equity,
            )
            return None

        # ── Get current positions ─────────────────────────────────────────────
        positions = self._broker.get_open_positions(self._settings.symbol)
        my_positions = [
            p for p in positions if p.magic == self._settings.magic_number
        ]

        # ── FLAT signal: close all positions ─────────────────────────────────
        if signal.signal_type == SignalType.FLAT:
            return self._handle_flat(my_positions)

        # ── LONG / SHORT signal ───────────────────────────────────────────────
        return self._handle_directional(signal, account, my_positions)

    # ── Handlers ─────────────────────────────────────────────────────────────

    def _handle_flat(
        self, positions: list[Position]
    ) -> Optional[OrderResult]:
        """Close all managed positions without opening a new trade."""
        if not positions:
            logger.debug("FLAT signal but no positions to close")
            return None

        for pos in positions:
            logger.info("Closing position on FLAT signal | ticket=%d", pos.ticket)
            result = self._broker.close_position(pos.ticket)
            if result.success:
                self._db.record_close(pos, result)
                logger.info("Position closed | ticket=%d", pos.ticket)
            else:
                logger.error(
                    "Failed to close position | ticket=%d | error=%s",
                    pos.ticket,
                    result.error_message,
                )
        return None  # No new order placed

    def _handle_directional(
        self,
        signal: Signal,
        account: AccountInfo,
        positions: list[Position],
    ) -> Optional[OrderResult]:
        """
        Handle a LONG or SHORT signal.

        Strategy:
        - If a position in the same direction exists → skip
        - If an opposite position exists → close it, then remain flat
          (new entry only on next distinct signal)
        - If flat → open new position

        Args:
            signal: Confirmed directional signal
            account: Current account snapshot
            positions: Our open positions

        Returns:
            OrderResult or None
        """
        desired_direction = (
            TradeDirection.LONG if signal.signal_type == SignalType.LONG
            else TradeDirection.SHORT
        )

        # Check for existing positions
        same_dir = [p for p in positions if p.direction == desired_direction]
        opposite_dir = [
            p for p in positions if p.direction != desired_direction
        ]

        # Already in the desired direction → skip
        if same_dir:
            logger.info(
                "Already in %s — skipping duplicate signal", desired_direction
            )
            return None

        # Opposite position open → close it, stay flat (no immediate reversal)
        if opposite_dir:
            logger.info(
                "Opposite position detected — closing before new entry | tickets=%s",
                [p.ticket for p in opposite_dir],
            )
            for pos in opposite_dir:
                result = self._broker.close_position(pos.ticket)
                if result.success:
                    self._db.record_close(pos, result)
                    logger.info("Closed opposite position | ticket=%d", pos.ticket)
                else:
                    logger.error(
                        "Failed to close opposite | ticket=%d | %s",
                        pos.ticket,
                        result.error_message,
                    )
            # Per strategy spec: close and remain flat. Enter on NEXT signal.
            logger.info(
                "Closed opposite positions. Remaining flat. Next valid signal will enter."
            )
            return None

        # Max active trade check
        if len(positions) >= self._settings.max_active_trades:
            logger.warning(
                "Max active trades reached (%d) — skipping",
                self._settings.max_active_trades,
            )
            return None

        # ── Calculate lot size ────────────────────────────────────────────────
        symbol_info = self._broker.get_symbol_info(self._settings.symbol)
        if symbol_info is None:
            logger.error("Cannot get symbol info — skipping")
            return None

        stop_loss_price = self._risk.calculate_stop_loss(
            signal=signal,
            symbol_info=symbol_info,
        )

        lot_size = self._risk.calculate_lot_size(
            account=account,
            signal=signal,
            stop_loss_price=stop_loss_price,
            symbol_info=symbol_info,
        )

        if lot_size <= 0:
            logger.error("Lot size calculation returned zero — skipping trade")
            return None

        # ── Build order request ───────────────────────────────────────────────
        order_type = (
            OrderType.MARKET_BUY
            if signal.signal_type == SignalType.LONG
            else OrderType.MARKET_SELL
        )

        request = OrderRequest(
            symbol=self._settings.symbol,
            order_type=order_type,
            lot_size=lot_size,
            entry_price=signal.price,
            stop_loss=stop_loss_price,
            take_profit=0.0,  # Strategy uses signal-based exit, not fixed TP
            comment=f"EMA_{signal.timeframe}",
            magic=self._settings.magic_number,
            slippage=self._settings.slippage_points,
            signal_id=None,
        )

        # ── Persist signal to DB first, get ID ────────────────────────────────
        signal_id = self._db.save_signal(signal)
        request.signal_id = signal_id

        # ── Execute order ─────────────────────────────────────────────────────
        logger.info(
            "Placing %s order | lots=%.2f | sl=%.5f",
            order_type,
            lot_size,
            stop_loss_price,
        )
        result = self._broker.place_order(request)

        # ── Persist result ────────────────────────────────────────────────────
        self._db.save_order_result(result, signal_id=signal_id)

        if result.success:
            logger.info(
                "Order filled | ticket=%d | fill_price=%.5f | lots=%.2f",
                result.ticket,
                result.fill_price,
                lot_size,
            )
        else:
            logger.error(
                "Order failed | code=%d | msg=%s",
                result.error_code,
                result.error_message,
            )

        return result

    # ── Daily Loss Management ─────────────────────────────────────────────────

    def _check_daily_reset(self) -> None:
        """Reset daily tracking state at the start of a new trading day."""
        today = date.today()
        if self._daily_reset_date != today:
            self._daily_reset_date = today
            self._session_start_equity = None
            self._daily_loss_triggered = False
            logger.info("Daily state reset for %s", today)

    def _is_daily_loss_limit_breached(self, account: AccountInfo) -> bool:
        """
        Check whether today's drawdown has exceeded the configured limit.

        Args:
            account: Current account snapshot.

        Returns:
            True if daily loss limit breached.
        """
        if self._session_start_equity is None:
            return False

        daily_loss_pct = (
            (self._session_start_equity - account.equity)
            / self._session_start_equity
            * 100.0
        )

        if daily_loss_pct >= self._settings.max_daily_loss_percent:
            self._daily_loss_triggered = True
            logger.critical(
                "DAILY LOSS LIMIT BREACHED | loss=%.2f%% | limit=%.2f%%",
                daily_loss_pct,
                self._settings.max_daily_loss_percent,
            )
            return True

        return False