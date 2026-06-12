"""
database/models.py
==================
SQLAlchemy ORM table definitions for the trading system.

Tables:
    signals         — Every signal received (from strategy or webhook)
    orders          — Every order attempted (success or failure)
    trades          — Closed trade records with P&L
    errors          — Application error log
    performance     — Daily/cumulative performance snapshots
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Shared declarative base for all ORM models."""
    pass


class SignalRecord(Base):
    """
    Persisted representation of a trading signal.

    Tracks every signal that passed validation, regardless of
    whether an order was placed.
    """
    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    symbol = Column(String(20), nullable=False)
    signal_type = Column(String(10), nullable=False)   # LONG | SHORT | FLAT
    timeframe = Column(String(5), nullable=False)
    bar_time = Column(DateTime, nullable=False)
    price = Column(Float, nullable=False)
    crossover = Column(String(10), nullable=True)       # BULLISH | BEARISH | NONE
    confirmed = Column(Boolean, nullable=False, default=True)
    source = Column(String(30), nullable=False, default="PYTHON_ENGINE")
    raw_payload = Column(Text, nullable=True)           # JSON string if from webhook

    orders = relationship("OrderRecord", back_populates="signal", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_signals_symbol_bar_time", "symbol", "bar_time"),
        Index("ix_signals_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<Signal id={self.id} type={self.signal_type} "
            f"symbol={self.symbol} tf={self.timeframe} bar={self.bar_time}>"
        )


class OrderRecord(Base):
    """
    Persisted record of an order submission attempt.

    Links to the signal that triggered it and optionally to a
    resulting closed-trade record.
    """
    __tablename__ = "orders"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    signal_id = Column(Integer, ForeignKey("signals.id"), nullable=True)
    symbol = Column(String(20), nullable=False)
    order_type = Column(String(20), nullable=False)      # MARKET_BUY | MARKET_SELL
    lot_size = Column(Float, nullable=False)
    entry_price = Column(Float, nullable=False)
    stop_loss = Column(Float, nullable=False)
    take_profit = Column(Float, nullable=True, default=0.0)
    fill_price = Column(Float, nullable=True)
    fill_time = Column(DateTime, nullable=True)
    ticket = Column(Integer, nullable=True)              # MT5 ticket
    success = Column(Boolean, nullable=False, default=False)
    error_code = Column(Integer, nullable=True)
    error_message = Column(String(255), nullable=True)
    retries_used = Column(Integer, nullable=False, default=0)
    comment = Column(String(100), nullable=True)
    magic = Column(Integer, nullable=True)

    signal = relationship("SignalRecord", back_populates="orders")
    trade = relationship("TradeRecord", back_populates="open_order", uselist=False)

    __table_args__ = (
        Index("ix_orders_ticket", "ticket"),
        Index("ix_orders_symbol", "symbol"),
        Index("ix_orders_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<Order id={self.id} type={self.order_type} ticket={self.ticket} "
            f"success={self.success}>"
        )


class TradeRecord(Base):
    """
    Closed trade record with full P&L accounting.

    Created when a position is closed, linking open and close details.
    """
    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    open_order_id = Column(Integer, ForeignKey("orders.id"), nullable=True)
    symbol = Column(String(20), nullable=False)
    direction = Column(String(10), nullable=False)       # LONG | SHORT
    lot_size = Column(Float, nullable=False)
    open_price = Column(Float, nullable=False)
    close_price = Column(Float, nullable=False)
    open_time = Column(DateTime, nullable=False)
    close_time = Column(DateTime, nullable=False)
    stop_loss = Column(Float, nullable=True)
    gross_pnl = Column(Float, nullable=False)            # Before commission
    commission = Column(Float, nullable=False, default=0.0)
    net_pnl = Column(Float, nullable=False)              # After commission
    duration_seconds = Column(Integer, nullable=True)
    exit_reason = Column(String(50), nullable=True)      # SIGNAL | SL | TP | MANUAL
    ticket = Column(Integer, nullable=True)

    open_order = relationship("OrderRecord", back_populates="trade")

    __table_args__ = (
        Index("ix_trades_symbol", "symbol"),
        Index("ix_trades_open_time", "open_time"),
        Index("ix_trades_close_time", "close_time"),
    )

    def __repr__(self) -> str:
        return (
            f"<Trade id={self.id} dir={self.direction} pnl={self.net_pnl:.2f} "
            f"open={self.open_time} close={self.close_time}>"
        )


class ErrorRecord(Base):
    """
    Structured application error log.

    Persists all caught exceptions with context for post-incident review.
    """
    __tablename__ = "errors"

    id = Column(Integer, primary_key=True, autoincrement=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    context = Column(String(100), nullable=True)         # e.g. 'bar_close', 'webhook'
    message = Column(Text, nullable=False)
    severity = Column(String(10), nullable=False, default="ERROR")
    resolved = Column(Boolean, nullable=False, default=False)

    __table_args__ = (
        Index("ix_errors_created_at", "created_at"),
        Index("ix_errors_severity", "severity"),
    )

    def __repr__(self) -> str:
        return f"<Error id={self.id} context={self.context} severity={self.severity}>"


class PerformanceSnapshot(Base):
    """
    Daily performance snapshot for equity curve tracking.

    Written once per trading day at market close.
    """
    __tablename__ = "performance_snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    snapshot_date = Column(DateTime, nullable=False, unique=True)
    balance = Column(Float, nullable=False)
    equity = Column(Float, nullable=False)
    daily_pnl = Column(Float, nullable=False, default=0.0)
    cumulative_pnl = Column(Float, nullable=False, default=0.0)
    open_trades = Column(Integer, nullable=False, default=0)
    total_trades_to_date = Column(Integer, nullable=False, default=0)
    win_rate = Column(Float, nullable=True)
    profit_factor = Column(Float, nullable=True)
    max_drawdown = Column(Float, nullable=True)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    __table_args__ = (
        Index("ix_performance_date", "snapshot_date"),
    )

    def __repr__(self) -> str:
        return (
            f"<Snapshot date={self.snapshot_date} equity={self.equity:.2f} "
            f"daily_pnl={self.daily_pnl:.2f}>"
        )