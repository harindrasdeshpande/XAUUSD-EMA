"""
broker/base.py
==============
Abstract base class defining the broker interface contract.
All concrete broker implementations (MT5, Mock) must satisfy this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from core.models import AccountInfo, OrderRequest, OrderResult, Position


@dataclass
class SymbolInfo:
    """
    Broker-reported contract specification for a trading instrument.

    Attributes:
        name:            Instrument ticker (e.g. XAUUSD)
        description:     Long name
        bid:             Current bid price
        ask:             Current ask price
        point:           Smallest price increment (e.g. 0.01 for XAUUSD)
        digits:          Decimal places in price
        spread:          Current spread in points
        volume_min:      Minimum lot size
        volume_max:      Maximum lot size
        volume_step:     Lot size granularity
        trade_contract_size: Units per lot (e.g. 100 oz for XAUUSD)
        tick_size:       Minimum price movement
        tick_value:      P&L per tick per lot in account currency
        currency_profit: P&L currency
        currency_margin: Margin currency
        margin_initial:  Margin required per lot
    """
    name: str
    description: str
    bid: float
    ask: float
    point: float
    digits: int
    spread: int
    volume_min: float
    volume_max: float
    volume_step: float
    trade_contract_size: float
    tick_size: float
    tick_value: float
    currency_profit: str
    currency_margin: str
    margin_initial: float

    @property
    def mid_price(self) -> float:
        """Mid-market price."""
        return (self.bid + self.ask) / 2.0


class IBroker(ABC):
    """
    Abstract broker interface.

    Concrete implementations:
    - MT5Broker  — real MetaTrader 5 terminal
    - MockBroker — deterministic in-memory stub for testing
    """

    # ── Connection ────────────────────────────────────────────────────────────

    @abstractmethod
    def connect(self) -> bool:
        """
        Establish connection to the broker terminal.

        Returns:
            True if connection succeeded.
        """
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Close the broker connection."""
        ...

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True if the broker connection is currently active."""
        ...

    # ── Market State ─────────────────────────────────────────────────────────

    @abstractmethod
    def is_market_open(self, symbol: str) -> bool:
        """
        Return True if the market for *symbol* is currently tradeable.

        Args:
            symbol: Instrument ticker.
        """
        ...

    # ── Account ───────────────────────────────────────────────────────────────

    @abstractmethod
    def get_account_info(self) -> Optional[AccountInfo]:
        """
        Fetch current account snapshot from broker.

        Returns:
            AccountInfo dataclass, or None on failure.
        """
        ...

    # ── Symbol ────────────────────────────────────────────────────────────────

    @abstractmethod
    def get_symbol_info(self, symbol: str) -> Optional[SymbolInfo]:
        """
        Fetch contract specification for *symbol*.

        Args:
            symbol: Instrument ticker.

        Returns:
            SymbolInfo dataclass, or None if symbol not found.
        """
        ...

    # ── Market Data ───────────────────────────────────────────────────────────

    @abstractmethod
    def get_bars(
        self,
        symbol: str,
        timeframe: str,
        count: int,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical OHLCV bars.

        Args:
            symbol:    Instrument ticker.
            timeframe: Timeframe string ('D1', 'H4', 'H1').
            count:     Number of completed bars to return (excluding current).

        Returns:
            DataFrame with columns: [time, open, high, low, close, volume]
            Rows sorted oldest-first, or None on failure.
        """
        ...

    # ── Orders ────────────────────────────────────────────────────────────────

    @abstractmethod
    def place_order(self, request: OrderRequest) -> OrderResult:
        """
        Submit a market order to the broker.

        Args:
            request: OrderRequest dataclass.

        Returns:
            OrderResult with success flag and fill details.
        """
        ...

    @abstractmethod
    def close_position(self, ticket: int) -> OrderResult:
        """
        Close an open position by ticket number.

        Args:
            ticket: MT5 position ticket.

        Returns:
            OrderResult with success flag.
        """
        ...

    # ── Positions ─────────────────────────────────────────────────────────────

    @abstractmethod
    def get_open_positions(self, symbol: Optional[str] = None) -> list[Position]:
        """
        Retrieve all open positions, optionally filtered by symbol.

        Args:
            symbol: If provided, return only positions for this instrument.

        Returns:
            List of Position dataclasses.
        """
        ...