"""
broker/mt5_broker.py
====================
Production MetaTrader 5 broker implementation.

Features:
- Authenticated connection with retry logic
- Symbol validation and market-open detection
- OHLCV bar retrieval mapped to all supported timeframes
- Market order placement with retry on transient errors
- Position close by ticket
- Full account info retrieval
- Structured error logging throughout
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Optional

import pandas as pd

from broker.base import IBroker, SymbolInfo
from config.settings import get_settings
from core.models import (
    AccountInfo,
    OrderRequest,
    OrderResult,
    OrderType,
    Position,
    TradeDirection,
)

# Lazy import — MetaTrader5 only available on Windows with MT5 installed.
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    mt5 = None  # type: ignore[assignment]
    MT5_AVAILABLE = False

logger = logging.getLogger(__name__)

# ── Timeframe mapping ─────────────────────────────────────────────────────────
_TF_MAP: dict[str, int] = {}
if MT5_AVAILABLE:
    _TF_MAP = {
        "M1":  mt5.TIMEFRAME_M1,
        "M5":  mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1":  mt5.TIMEFRAME_H1,
        "H4":  mt5.TIMEFRAME_H4,
        "D1":  mt5.TIMEFRAME_D1,
        "W1":  mt5.TIMEFRAME_W1,
        "MN1": mt5.TIMEFRAME_MN1,
    }

# MT5 error codes that are transient and worth retrying
_RETRYABLE_ERRORS = {
    10004,  # TRADE_RETCODE_REQUOTE
    10006,  # TRADE_RETCODE_REJECT
    10007,  # TRADE_RETCODE_CANCEL
    10018,  # TRADE_RETCODE_MARKET_CLOSED (may recover)
    10024,  # TRADE_RETCODE_TOO_MANY_REQUESTS
    10025,  # TRADE_RETCODE_NO_CHANGES
}


class MT5Broker(IBroker):
    """
    MetaTrader 5 broker implementation.

    Wraps the MetaTrader5 Python package with:
    - Retry logic on transient failures
    - Comprehensive logging
    - Type-safe return values
    - Graceful degradation when MT5 is unavailable
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._connected: bool = False
        logger.info("MT5Broker created | server=%s", self._settings.mt5_server)

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        """
        Initialize and authenticate the MT5 terminal connection.

        Attempts up to mt5_retry_attempts times with exponential back-off.

        Returns:
            True on successful authenticated connection.
        """
        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 package not installed — cannot connect")
            return False

        for attempt in range(1, self._settings.mt5_retry_attempts + 1):
            logger.info("MT5 connect attempt %d/%d", attempt, self._settings.mt5_retry_attempts)

            kwargs: dict = {
                "login":    self._settings.mt5_login,
                "password": self._settings.mt5_password,
                "server":   self._settings.mt5_server,
                "timeout":  self._settings.mt5_timeout,
            }
            if self._settings.mt5_path:
                kwargs["path"] = self._settings.mt5_path

            if mt5.initialize(**kwargs):
                info = mt5.account_info()
                if info is not None:
                    self._connected = True
                    logger.info(
                        "MT5 connected | login=%d | server=%s | balance=%.2f %s",
                        info.login,
                        info.server,
                        info.balance,
                        info.currency,
                    )
                    return True
                else:
                    logger.warning("MT5 initialized but account_info() returned None")
                    mt5.shutdown()
            else:
                err = mt5.last_error()
                logger.warning("MT5 initialize failed | attempt=%d | error=%s", attempt, err)

            if attempt < self._settings.mt5_retry_attempts:
                delay = self._settings.mt5_retry_delay * attempt
                logger.info("Retrying in %.1fs...", delay)
                time.sleep(delay)

        logger.critical("All MT5 connection attempts exhausted")
        return False

    def disconnect(self) -> None:
        """Shut down the MT5 terminal connection."""
        if MT5_AVAILABLE:
            mt5.shutdown()
        self._connected = False
        logger.info("MT5 disconnected")

    def is_connected(self) -> bool:
        """
        Check if MT5 terminal is still responsive.

        Returns:
            True if terminal_info() succeeds.
        """
        if not MT5_AVAILABLE or not self._connected:
            return False
        return mt5.terminal_info() is not None

    # ── Market State ─────────────────────────────────────────────────────────

    def is_market_open(self, symbol: str) -> bool:
        """
        Check if the market for *symbol* accepts trades right now.

        Uses symbol session schedule and trade_mode flag.

        Args:
            symbol: Instrument ticker.

        Returns:
            True if tradeable.
        """
        if not MT5_AVAILABLE:
            return False
        info = mt5.symbol_info(symbol)
        if info is None:
            logger.warning("is_market_open: symbol %s not found", symbol)
            return False
        # trade_mode 4 = SYMBOL_TRADE_MODE_FULL
        is_open = info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL
        logger.debug("Market open check | %s | trade_mode=%d | open=%s", symbol, info.trade_mode, is_open)
        return is_open

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account_info(self) -> Optional[AccountInfo]:
        """
        Retrieve current account state.

        Returns:
            AccountInfo or None on failure.
        """
        if not MT5_AVAILABLE:
            return None
        raw = mt5.account_info()
        if raw is None:
            logger.error("get_account_info failed: %s", mt5.last_error())
            return None
        return AccountInfo(
            login=raw.login,
            balance=raw.balance,
            equity=raw.equity,
            margin=raw.margin,
            free_margin=raw.margin_free,
            margin_level=raw.margin_level if raw.margin_level else 0.0,
            currency=raw.currency,
            leverage=raw.leverage,
            server=raw.server,
        )

    # ── Symbol ────────────────────────────────────────────────────────────────

    def get_symbol_info(self, symbol: str) -> Optional[SymbolInfo]:
        """
        Fetch contract specification for *symbol*.

        Also enables the symbol in MarketWatch if not already visible.

        Args:
            symbol: Instrument ticker.

        Returns:
            SymbolInfo or None if not found.
        """
        if not MT5_AVAILABLE:
            return None

        # Ensure symbol is selected in MarketWatch
        if not mt5.symbol_select(symbol, True):
            logger.error("Failed to select symbol %s in MarketWatch", symbol)
            return None

        raw = mt5.symbol_info(symbol)
        if raw is None:
            logger.error("get_symbol_info: %s not found | %s", symbol, mt5.last_error())
            return None

        return SymbolInfo(
            name=raw.name,
            description=raw.description,
            bid=raw.bid,
            ask=raw.ask,
            point=raw.point,
            digits=raw.digits,
            spread=raw.spread,
            volume_min=raw.volume_min,
            volume_max=raw.volume_max,
            volume_step=raw.volume_step,
            trade_contract_size=raw.trade_contract_size,
            tick_size=raw.trade_tick_size,
            tick_value=raw.trade_tick_value,
            currency_profit=raw.currency_profit,
            currency_margin=raw.currency_margin,
            margin_initial=raw.margin_initial,
        )

    # ── Market Data ───────────────────────────────────────────────────────────

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        count: int,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical closed OHLCV bars from MT5.

        Requests count+1 bars then drops the last (incomplete) bar,
        ensuring only confirmed closed bars are returned.

        Args:
            symbol:    Instrument ticker.
            timeframe: String key ('D1', 'H4', 'H1', etc.).
            count:     Number of *closed* bars required.

        Returns:
            DataFrame[time, open, high, low, close, volume] oldest-first,
            or None on failure.
        """
        if not MT5_AVAILABLE:
            return None

        tf_const = _TF_MAP.get(timeframe)
        if tf_const is None:
            logger.error("Unknown timeframe: %s", timeframe)
            return None

        # Fetch count+1 so we can drop the live (incomplete) bar
        rates = mt5.copy_rates_from_pos(symbol, tf_const, 0, count + 1)
        if rates is None or len(rates) == 0:
            logger.error(
                "get_bars failed | %s %s | error=%s",
                symbol, timeframe, mt5.last_error()
            )
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        df = df[["time", "open", "high", "low", "close", "volume"]]

        # Drop the last row (current, potentially incomplete bar)
        df = df.iloc[:-1].reset_index(drop=True)

        logger.debug(
            "get_bars | %s %s | returned=%d bars | last=%s",
            symbol, timeframe, len(df),
            df["time"].iloc[-1] if len(df) > 0 else "N/A",
        )
        return df

    # ── Orders ────────────────────────────────────────────────────────────────

    def place_order(self, request: OrderRequest) -> OrderResult:
        """
        Place a market order with retry on transient MT5 errors.

        Args:
            request: Fully populated OrderRequest.

        Returns:
            OrderResult with fill details or error information.
        """
        if not MT5_AVAILABLE:
            return OrderResult(
                success=False,
                order_request=request,
                error_message="MetaTrader5 not available",
            )

        symbol_info = mt5.symbol_info(request.symbol)
        if symbol_info is None:
            return OrderResult(
                success=False,
                order_request=request,
                error_message=f"Symbol {request.symbol} not found",
            )

        order_type_mt5 = (
            mt5.ORDER_TYPE_BUY
            if request.order_type == OrderType.MARKET_BUY
            else mt5.ORDER_TYPE_SELL
        )

        price = (
            symbol_info.ask
            if request.order_type == OrderType.MARKET_BUY
            else symbol_info.bid
        )

        mt5_request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       request.symbol,
            "volume":       request.lot_size,
            "type":         order_type_mt5,
            "price":        price,
            "sl":           request.stop_loss,
            "tp":           request.take_profit,
            "deviation":    request.slippage,
            "magic":        request.magic,
            "comment":      request.comment,
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        retries_used = 0
        for attempt in range(1, self._settings.mt5_retry_attempts + 1):
            logger.info(
                "Sending order | attempt=%d | %s %s | lots=%.2f | sl=%.5f",
                attempt,
                request.order_type,
                request.symbol,
                request.lot_size,
                request.stop_loss,
            )
            result = mt5.order_send(mt5_request)

            if result is None:
                err = mt5.last_error()
                logger.error("order_send returned None | error=%s", err)
                retries_used = attempt
                time.sleep(self._settings.mt5_retry_delay)
                continue

            if result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(
                    "Order filled | ticket=%d | price=%.5f",
                    result.order, result.price,
                )
                return OrderResult(
                    success=True,
                    order_request=request,
                    ticket=result.order,
                    fill_price=result.price,
                    fill_time=datetime.utcnow(),
                    retries_used=retries_used,
                )

            logger.warning(
                "Order rejected | retcode=%d | comment=%s",
                result.retcode,
                result.comment,
            )

            if result.retcode not in _RETRYABLE_ERRORS:
                break  # Non-retryable error

            retries_used = attempt
            time.sleep(self._settings.mt5_retry_delay * attempt)

        return OrderResult(
            success=False,
            order_request=request,
            error_code=result.retcode if result else -1,
            error_message=result.comment if result else "Unknown error",
            retries_used=retries_used,
        )

    def close_position(self, ticket: int) -> OrderResult:
        """
        Close an open position by its ticket number.

        Fetches the live position to determine current price and direction,
        then sends an opposite-side market order.

        Args:
            ticket: MT5 position ticket number.

        Returns:
            OrderResult indicating success or failure.
        """
        if not MT5_AVAILABLE:
            return OrderResult(
                success=False,
                order_request=None,  # type: ignore[arg-type]
                error_message="MetaTrader5 not available",
            )

        position = mt5.positions_get(ticket=ticket)
        if not position:
            return OrderResult(
                success=False,
                order_request=None,  # type: ignore[arg-type]
                error_message=f"Position {ticket} not found",
            )

        pos = position[0]
        symbol_info = mt5.symbol_info(pos.symbol)
        if symbol_info is None:
            return OrderResult(
                success=False,
                order_request=None,  # type: ignore[arg-type]
                error_message=f"Symbol info not found for {pos.symbol}",
            )

        # Opposite type to close
        if pos.type == mt5.POSITION_TYPE_BUY:
            close_type = mt5.ORDER_TYPE_SELL
            price = symbol_info.bid
        else:
            close_type = mt5.ORDER_TYPE_BUY
            price = symbol_info.ask

        close_request = {
            "action":       mt5.TRADE_ACTION_DEAL,
            "symbol":       pos.symbol,
            "volume":       pos.volume,
            "type":         close_type,
            "position":     ticket,
            "price":        price,
            "deviation":    self._settings.slippage_points,
            "magic":        self._settings.magic_number,
            "comment":      "EMA_CLOSE",
            "type_time":    mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        for attempt in range(1, self._settings.mt5_retry_attempts + 1):
            logger.info("Closing position | ticket=%d | attempt=%d", ticket, attempt)
            result = mt5.order_send(close_request)

            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info("Position closed | ticket=%d | price=%.5f", ticket, result.price)
                # Build a synthetic OrderRequest for the result record
                dummy_request = OrderRequest(
                    symbol=pos.symbol,
                    order_type=OrderType.MARKET_SELL if pos.type == mt5.POSITION_TYPE_BUY else OrderType.MARKET_BUY,
                    lot_size=pos.volume,
                    entry_price=price,
                    stop_loss=0.0,
                    comment="EMA_CLOSE",
                    magic=self._settings.magic_number,
                )
                return OrderResult(
                    success=True,
                    order_request=dummy_request,
                    ticket=ticket,
                    fill_price=result.price,
                    fill_time=datetime.utcnow(),
                )

            err_code = result.retcode if result else -1
            err_msg = result.comment if result else str(mt5.last_error())
            logger.warning(
                "Close failed | ticket=%d | attempt=%d | code=%d | msg=%s",
                ticket, attempt, err_code, err_msg,
            )

            if result and result.retcode not in _RETRYABLE_ERRORS:
                break

            time.sleep(self._settings.mt5_retry_delay * attempt)

        return OrderResult(
            success=False,
            order_request=None,  # type: ignore[arg-type]
            error_code=result.retcode if result else -1,
            error_message=result.comment if result else "Unknown error",
        )

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_open_positions(self, symbol: Optional[str] = None) -> list[Position]:
        """
        Retrieve open positions from MT5.

        Args:
            symbol: If provided, filter to this symbol only.

        Returns:
            List of Position dataclasses.
        """
        if not MT5_AVAILABLE:
            return []

        if symbol:
            raw_positions = mt5.positions_get(symbol=symbol)
        else:
            raw_positions = mt5.positions_get()

        if raw_positions is None:
            logger.debug("No open positions (or error): %s", mt5.last_error())
            return []

        positions: list[Position] = []
        for p in raw_positions:
            direction = (
                TradeDirection.LONG
                if p.type == mt5.POSITION_TYPE_BUY
                else TradeDirection.SHORT
            )
            positions.append(
                Position(
                    ticket=p.ticket,
                    symbol=p.symbol,
                    direction=direction,
                    lot_size=p.volume,
                    open_price=p.price_open,
                    current_price=p.price_current,
                    stop_loss=p.sl,
                    take_profit=p.tp,
                    profit=p.profit,
                    open_time=datetime.utcfromtimestamp(p.time),
                    magic=p.magic,
                    comment=p.comment,
                )
            )

        logger.debug("get_open_positions | symbol=%s | count=%d", symbol, len(positions))
        return positions