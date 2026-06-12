"""
broker/mock_broker.py
=====================
Deterministic in-memory broker stub for unit testing and dry-run mode.

Simulates:
- Account balance / equity updates on fills and closes
- Position tracking with floating P&L
- Order fill at ask/bid with configurable slippage
- Configurable failure injection for resilience testing
- Complete history of all actions for assertion
"""

from __future__ import annotations

import logging
import random
from datetime import datetime
from typing import Callable, Optional

import pandas as pd

from broker.base import IBroker, SymbolInfo
from core.models import (
    AccountInfo,
    OrderRequest,
    OrderResult,
    OrderType,
    Position,
    TradeDirection,
)

logger = logging.getLogger(__name__)

# Default XAUUSD contract spec (values approximate real-world broker)
_DEFAULT_SYMBOL_INFO = SymbolInfo(
    name="XAUUSD",
    description="Gold vs US Dollar",
    bid=2000.0,
    ask=2000.20,
    point=0.01,
    digits=2,
    spread=20,
    volume_min=0.01,
    volume_max=100.0,
    volume_step=0.01,
    trade_contract_size=100.0,
    tick_size=0.01,
    tick_value=1.0,
    currency_profit="USD",
    currency_margin="USD",
    margin_initial=1000.0,
)


class MockBroker(IBroker):
    """
    In-memory mock broker for testing and backtesting.

    Configuration:
        initial_balance:  Starting account balance.
        spread_points:    Simulated spread (added to ask, subtracted from bid).
        fail_on_order:    If True, all place_order calls fail (failure injection).
        price_feed:       Optional callable returning current (bid, ask) tuple.
        magic_number:     EA magic number to stamp on positions.
    """

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        spread_points: int = 20,
        fail_on_order: bool = False,
        price_feed: Optional[Callable[[], tuple[float, float]]] = None,
        magic_number: int = 202401,
        symbol: str = "XAUUSD",
    ) -> None:
        self._balance: float = initial_balance
        self._spread_points: int = spread_points
        self._fail_on_order: bool = fail_on_order
        self._price_feed = price_feed
        self._magic: int = magic_number
        self._symbol: str = symbol
        self._connected: bool = False
        self._positions: dict[int, Position] = {}
        self._next_ticket: int = 1000
        self._order_history: list[OrderResult] = []
        self._bars_data: Optional[pd.DataFrame] = None  # Injected by backtesting
        self._current_price: float = 2000.0

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        self._connected = True
        logger.debug("MockBroker connected")
        return True

    def disconnect(self) -> None:
        self._connected = False
        logger.debug("MockBroker disconnected")

    def is_connected(self) -> bool:
        return self._connected

    # ── Market State ─────────────────────────────────────────────────────────

    def is_market_open(self, symbol: str) -> bool:
        return True  # Always open in mock

    # ── Account ───────────────────────────────────────────────────────────────

    def get_account_info(self) -> AccountInfo:
        floating = sum(p.profit for p in self._positions.values())
        equity = self._balance + floating
        return AccountInfo(
            login=99999,
            balance=self._balance,
            equity=equity,
            margin=0.0,
            free_margin=equity,
            margin_level=0.0,
            currency="USD",
            leverage=100,
            server="MockServer",
        )

    # ── Symbol ────────────────────────────────────────────────────────────────

    def get_symbol_info(self, symbol: str) -> SymbolInfo:
        bid, ask = self._get_bid_ask()
        info = SymbolInfo(
            name=symbol,
            description=_DEFAULT_SYMBOL_INFO.description,
            bid=bid,
            ask=ask,
            point=_DEFAULT_SYMBOL_INFO.point,
            digits=_DEFAULT_SYMBOL_INFO.digits,
            spread=self._spread_points,
            volume_min=_DEFAULT_SYMBOL_INFO.volume_min,
            volume_max=_DEFAULT_SYMBOL_INFO.volume_max,
            volume_step=_DEFAULT_SYMBOL_INFO.volume_step,
            trade_contract_size=_DEFAULT_SYMBOL_INFO.trade_contract_size,
            tick_size=_DEFAULT_SYMBOL_INFO.tick_size,
            tick_value=_DEFAULT_SYMBOL_INFO.tick_value,
            currency_profit=_DEFAULT_SYMBOL_INFO.currency_profit,
            currency_margin=_DEFAULT_SYMBOL_INFO.currency_margin,
            margin_initial=_DEFAULT_SYMBOL_INFO.margin_initial,
        )
        return info

    # ── Market Data ───────────────────────────────────────────────────────────

    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        count: int,
    ) -> Optional[pd.DataFrame]:
        """
        Return injected bars data or a synthetic OHLCV DataFrame.

        For backtesting: inject via set_bars_data().
        For unit tests: returns synthetic random-walk data.
        """
        if self._bars_data is not None:
            return self._bars_data.tail(count).copy().reset_index(drop=True)

        # Synthetic random-walk data for unit tests
        logger.debug("MockBroker generating synthetic bars | count=%d", count)
        dates = pd.date_range(end=datetime.utcnow(), periods=count, freq="h")
        close = 2000.0
        rows = []
        for dt in dates:
            change = random.uniform(-5.0, 5.0)
            close = max(1800.0, close + change)
            rows.append({
                "time": dt,
                "open": close - random.uniform(0, 2),
                "high": close + random.uniform(0, 3),
                "low": close - random.uniform(0, 3),
                "close": close,
                "volume": random.randint(100, 1000),
            })
        return pd.DataFrame(rows)

    def set_bars_data(self, df: pd.DataFrame) -> None:
        """Inject historical OHLCV data (used by backtesting engine)."""
        self._bars_data = df.copy()

    # ── Orders ────────────────────────────────────────────────────────────────

    def place_order(self, request: OrderRequest) -> OrderResult:
        """
        Simulate a market order fill.

        Uses current bid/ask + spread as fill price.
        Failure can be injected via self._fail_on_order = True.
        """
        if self._fail_on_order:
            result = OrderResult(
                success=False,
                order_request=request,
                error_code=10006,
                error_message="Injected failure",
            )
            self._order_history.append(result)
            return result

        bid, ask = self._get_bid_ask()
        fill_price = ask if request.order_type == OrderType.MARKET_BUY else bid
        ticket = self._next_ticket
        self._next_ticket += 1

        direction = (
            TradeDirection.LONG
            if request.order_type == OrderType.MARKET_BUY
            else TradeDirection.SHORT
        )

        position = Position(
            ticket=ticket,
            symbol=request.symbol,
            direction=direction,
            lot_size=request.lot_size,
            open_price=fill_price,
            current_price=fill_price,
            stop_loss=request.stop_loss,
            take_profit=request.take_profit,
            profit=0.0,
            open_time=datetime.utcnow(),
            magic=request.magic,
            comment=request.comment,
        )
        self._positions[ticket] = position
        self._current_price = fill_price

        result = OrderResult(
            success=True,
            order_request=request,
            ticket=ticket,
            fill_price=fill_price,
            fill_time=datetime.utcnow(),
        )
        self._order_history.append(result)
        logger.debug(
            "MockBroker filled | %s | ticket=%d | price=%.5f | lots=%.2f",
            request.order_type, ticket, fill_price, request.lot_size,
        )
        return result

    def close_position(self, ticket: int) -> OrderResult:
        """
        Simulate closing a position.

        Updates balance with realized P&L.
        """
        pos = self._positions.get(ticket)
        if pos is None:
            result = OrderResult(
                success=False,
                order_request=None,  # type: ignore[arg-type]
                error_code=-1,
                error_message=f"Position {ticket} not found in MockBroker",
            )
            return result

        bid, ask = self._get_bid_ask()
        close_price = bid if pos.direction == TradeDirection.LONG else ask

        # P&L calculation
        contract_size = _DEFAULT_SYMBOL_INFO.trade_contract_size
        tick_value = _DEFAULT_SYMBOL_INFO.tick_value
        tick_size = _DEFAULT_SYMBOL_INFO.tick_size

        if pos.direction == TradeDirection.LONG:
            pnl = ((close_price - pos.open_price) / tick_size) * tick_value * pos.lot_size
        else:
            pnl = ((pos.open_price - close_price) / tick_size) * tick_value * pos.lot_size

        self._balance += pnl
        del self._positions[ticket]

        dummy_request = OrderRequest(
            symbol=pos.symbol,
            order_type=OrderType.MARKET_SELL if pos.direction == TradeDirection.LONG else OrderType.MARKET_BUY,
            lot_size=pos.lot_size,
            entry_price=close_price,
            stop_loss=0.0,
        )

        result = OrderResult(
            success=True,
            order_request=dummy_request,
            ticket=ticket,
            fill_price=close_price,
            fill_time=datetime.utcnow(),
        )
        self._order_history.append(result)
        logger.debug(
            "MockBroker closed | ticket=%d | pnl=%.2f | new_balance=%.2f",
            ticket, pnl, self._balance,
        )
        return result

    # ── Positions ─────────────────────────────────────────────────────────────

    def get_open_positions(self, symbol: Optional[str] = None) -> list[Position]:
        """Return currently open mock positions, optionally filtered by symbol."""
        positions = list(self._positions.values())
        if symbol:
            positions = [p for p in positions if p.symbol == symbol]
        return positions

    # ── Test Helpers ─────────────────────────────────────────────────────────

    def update_price(self, price: float) -> None:
        """
        Update the simulated market price and recalculate floating P&L.

        Args:
            price: New mid price.
        """
        self._current_price = price
        tick_value = _DEFAULT_SYMBOL_INFO.tick_value
        tick_size = _DEFAULT_SYMBOL_INFO.tick_size

        for ticket, pos in self._positions.items():
            if pos.direction == TradeDirection.LONG:
                pnl = ((price - pos.open_price) / tick_size) * tick_value * pos.lot_size
            else:
                pnl = ((pos.open_price - price) / tick_size) * tick_value * pos.lot_size
            self._positions[ticket].profit = pnl
            self._positions[ticket].current_price = price

    @property
    def order_history(self) -> list[OrderResult]:
        """Return all orders placed (filled and failed)."""
        return list(self._order_history)

    def reset(self, initial_balance: Optional[float] = None) -> None:
        """Reset all state. Useful between test cases."""
        if initial_balance is not None:
            self._balance = initial_balance
        self._positions.clear()
        self._order_history.clear()
        self._next_ticket = 1000
        logger.debug("MockBroker reset")

    # ── Private ───────────────────────────────────────────────────────────────

    def _get_bid_ask(self) -> tuple[float, float]:
        """Return current (bid, ask) respecting price_feed or internal price."""
        if self._price_feed is not None:
            return self._price_feed()
        half_spread = (self._spread_points * _DEFAULT_SYMBOL_INFO.point) / 2.0
        bid = self._current_price - half_spread
        ask = self._current_price + half_spread
        return bid, ask