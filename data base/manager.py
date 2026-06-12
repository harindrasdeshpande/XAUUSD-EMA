"""
database/manager.py
===================
DatabaseManager: high-level CRUD interface for the trading system.

All DB operations go through this class — no raw SQL in business logic.
Uses SQLAlchemy ORM with thread-safe session management.

Provides:
    initialize()         — Create tables, run migrations
    save_signal()        — Persist a Signal domain object
    save_order_result()  — Persist an OrderResult
    record_close()       — Persist a closed-trade record
    save_error()         — Persist an exception
    get_trade_stats()    — Aggregate performance metrics
    get_recent_trades()  — Paginated trade history
    save_snapshot()      — Persist daily equity snapshot
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime
from typing import Generator, Optional

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from config.settings import get_settings
from core.models import (
    OrderResult,
    PerformanceMetrics,
    Position,
    Signal,
)
from database.models import (
    Base,
    ErrorRecord,
    OrderRecord,
    PerformanceSnapshot,
    SignalRecord,
    TradeRecord,
)

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Thread-safe database access layer.

    Uses a single SQLAlchemy engine with scoped sessions.
    All public methods create and close their own session via context manager.
    """

    def __init__(self, database_url: Optional[str] = None) -> None:
        """
        Initialize database manager.

        Args:
            database_url: SQLAlchemy connection string.
                          Defaults to settings.database_url.
        """
        settings = get_settings()
        url = database_url or settings.database_url
        # Ensure parent directory exists for SQLite
        if url.startswith("sqlite:///"):
            import os
            db_path = url.replace("sqlite:///", "")
            os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)

        self._engine = create_engine(
            url,
            connect_args={"check_same_thread": False} if "sqlite" in url else {},
            echo=False,
        )
        self._SessionLocal = sessionmaker(
            bind=self._engine,
            autocommit=False,
            autoflush=False,
        )
        logger.info("DatabaseManager created | url=%s", url)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """
        Create all tables if they do not exist.

        Safe to call multiple times (idempotent).
        """
        Base.metadata.create_all(bind=self._engine)
        logger.info("Database initialized — all tables created/verified")

    # ── Session Context Manager ───────────────────────────────────────────────

    @contextmanager
    def _session(self) -> Generator[Session, None, None]:
        """
        Provide a transactional scope around a series of operations.

        Automatically commits on success, rolls back on exception.
        """
        session: Session = self._SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # ── Signal CRUD ───────────────────────────────────────────────────────────

    def save_signal(self, signal: Signal) -> int:
        """
        Persist a domain Signal object to the database.

        Args:
            signal: Validated Signal from SignalProcessor.

        Returns:
            Database primary key of the inserted record.
        """
        raw_payload_str: Optional[str] = None
        if signal.raw_payload:
            try:
                raw_payload_str = json.dumps(signal.raw_payload)
            except (TypeError, ValueError):
                raw_payload_str = str(signal.raw_payload)

        record = SignalRecord(
            created_at=signal.created_at,
            symbol=signal.symbol,
            signal_type=signal.signal_type.value,
            timeframe=signal.timeframe,
            bar_time=signal.bar_time,
            price=signal.price,
            crossover=signal.crossover.value if signal.crossover else None,
            confirmed=signal.confirmed,
            source=signal.source,
            raw_payload=raw_payload_str,
        )
        with self._session() as session:
            session.add(record)
            session.flush()
            signal_id = record.id

        logger.debug("Saved signal | id=%d | type=%s", signal_id, signal.signal_type)
        return signal_id

    # ── Order CRUD ────────────────────────────────────────────────────────────

    def save_order_result(
        self,
        result: OrderResult,
        signal_id: Optional[int] = None,
    ) -> int:
        """
        Persist an OrderResult to the database.

        Args:
            result:    OrderResult from broker.
            signal_id: FK to the triggering signal (optional).

        Returns:
            Database primary key.
        """
        req = result.order_request
        record = OrderRecord(
            created_at=datetime.utcnow(),
            signal_id=signal_id,
            symbol=req.symbol if req else "UNKNOWN",
            order_type=req.order_type.value if req else "UNKNOWN",
            lot_size=req.lot_size if req else 0.0,
            entry_price=req.entry_price if req else 0.0,
            stop_loss=req.stop_loss if req else 0.0,
            take_profit=req.take_profit if req else 0.0,
            fill_price=result.fill_price,
            fill_time=result.fill_time,
            ticket=result.ticket if result.ticket else None,
            success=result.success,
            error_code=result.error_code if not result.success else None,
            error_message=result.error_message if not result.success else None,
            retries_used=result.retries_used,
            comment=req.comment if req else None,
            magic=req.magic if req else None,
        )
        with self._session() as session:
            session.add(record)
            session.flush()
            order_id = record.id

        logger.debug(
            "Saved order | id=%d | ticket=%s | success=%s",
            order_id, result.ticket, result.success,
        )
        return order_id

    # ── Trade CRUD ────────────────────────────────────────────────────────────

    def record_close(
        self,
        position: Position,
        close_result: OrderResult,
        open_order_id: Optional[int] = None,
        exit_reason: str = "SIGNAL",
        commission: float = 0.0,
    ) -> int:
        """
        Record a completed (closed) trade with P&L.

        Args:
            position:      The position that was closed.
            close_result:  OrderResult from the close operation.
            open_order_id: FK to the opening order record.
            exit_reason:   Why the trade was exited.
            commission:    Round-trip commission in account currency.

        Returns:
            Database primary key of the trade record.
        """
        close_price = close_result.fill_price or position.current_price
        close_time = close_result.fill_time or datetime.utcnow()
        duration = int((close_time - position.open_time).total_seconds())

        gross_pnl = position.profit
        net_pnl = gross_pnl - commission

        record = TradeRecord(
            created_at=datetime.utcnow(),
            open_order_id=open_order_id,
            symbol=position.symbol,
            direction=position.direction.value,
            lot_size=position.lot_size,
            open_price=position.open_price,
            close_price=close_price,
            open_time=position.open_time,
            close_time=close_time,
            stop_loss=position.stop_loss,
            gross_pnl=gross_pnl,
            commission=commission,
            net_pnl=net_pnl,
            duration_seconds=duration,
            exit_reason=exit_reason,
            ticket=position.ticket,
        )
        with self._session() as session:
            session.add(record)
            session.flush()
            trade_id = record.id

        logger.info(
            "Trade closed | id=%d | dir=%s | pnl=%.2f | duration=%ds",
            trade_id, position.direction, net_pnl, duration,
        )
        return trade_id

    # ── Error CRUD ────────────────────────────────────────────────────────────

    def save_error(
        self,
        message: str,
        context: str = "",
        severity: str = "ERROR",
    ) -> int:
        """
        Persist an error/exception to the database.

        Args:
            message:  Exception message or description.
            context:  Code area where error occurred (e.g. 'bar_close').
            severity: 'ERROR', 'WARNING', 'CRITICAL'.

        Returns:
            Database primary key.
        """
        record = ErrorRecord(
            created_at=datetime.utcnow(),
            context=context,
            message=message,
            severity=severity,
        )
        with self._session() as session:
            session.add(record)
            session.flush()
            error_id = record.id

        logger.debug("Error saved | id=%d | ctx=%s", error_id, context)
        return error_id

    # ── Performance Snapshot ─────────────────────────────────────────────────

    def save_snapshot(
        self,
        date: datetime,
        balance: float,
        equity: float,
        daily_pnl: float = 0.0,
        cumulative_pnl: float = 0.0,
        open_trades: int = 0,
    ) -> None:
        """
        Persist a daily performance snapshot.

        Args:
            date:           Snapshot date (midnight UTC).
            balance:        Account balance.
            equity:         Account equity.
            daily_pnl:      Day's realized P&L.
            cumulative_pnl: Total cumulative P&L.
            open_trades:    Number of open positions.
        """
        stats = self._get_aggregate_stats()
        record = PerformanceSnapshot(
            snapshot_date=date,
            balance=balance,
            equity=equity,
            daily_pnl=daily_pnl,
            cumulative_pnl=cumulative_pnl,
            open_trades=open_trades,
            total_trades_to_date=stats.get("total_trades", 0),
            win_rate=stats.get("win_rate"),
            profit_factor=stats.get("profit_factor"),
            max_drawdown=stats.get("max_drawdown"),
        )
        with self._session() as session:
            session.merge(record)  # Upsert by unique snapshot_date

        logger.info(
            "Performance snapshot saved | date=%s | equity=%.2f",
            date.date(), equity,
        )

    # ── Query Methods ─────────────────────────────────────────────────────────

    def get_recent_trades(self, limit: int = 50) -> list[TradeRecord]:
        """
        Return the most recent closed trades.

        Args:
            limit: Maximum number of records to return.

        Returns:
            List of TradeRecord ORM objects.
        """
        with self._session() as session:
            stmt = (
                select(TradeRecord)
                .order_by(TradeRecord.close_time.desc())
                .limit(limit)
            )
            return list(session.execute(stmt).scalars().all())

    def get_trade_stats(self) -> PerformanceMetrics:
        """
        Compute aggregate performance metrics from all closed trades.

        Returns:
            PerformanceMetrics dataclass populated from trade history.
        """
        raw = self._get_aggregate_stats()
        metrics = PerformanceMetrics(
            total_trades=raw.get("total_trades", 0),
            winning_trades=raw.get("winning_trades", 0),
            losing_trades=raw.get("losing_trades", 0),
            gross_profit=raw.get("gross_profit", 0.0),
            gross_loss=raw.get("gross_loss", 0.0),
            largest_win=raw.get("largest_win", 0.0),
            largest_loss=raw.get("largest_loss", 0.0),
        )
        metrics.calculate_derived()
        return metrics

    def get_daily_snapshots(self, limit: int = 365) -> list[PerformanceSnapshot]:
        """Return recent daily performance snapshots for equity curve."""
        with self._session() as session:
            stmt = (
                select(PerformanceSnapshot)
                .order_by(PerformanceSnapshot.snapshot_date.desc())
                .limit(limit)
            )
            return list(session.execute(stmt).scalars().all())

    def get_unresolved_errors(self, limit: int = 100) -> list[ErrorRecord]:
        """Return unresolved error records."""
        with self._session() as session:
            stmt = (
                select(ErrorRecord)
                .where(ErrorRecord.resolved == False)  # noqa: E712
                .order_by(ErrorRecord.created_at.desc())
                .limit(limit)
            )
            return list(session.execute(stmt).scalars().all())

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _get_aggregate_stats(self) -> dict:
        """Run aggregate SQL queries against the trades table."""
        with self._session() as session:
            total = session.execute(
                select(func.count(TradeRecord.id))
            ).scalar() or 0

            wins = session.execute(
                select(func.count(TradeRecord.id)).where(TradeRecord.net_pnl > 0)
            ).scalar() or 0

            losses = session.execute(
                select(func.count(TradeRecord.id)).where(TradeRecord.net_pnl <= 0)
            ).scalar() or 0

            gross_profit = session.execute(
                select(func.sum(TradeRecord.net_pnl)).where(TradeRecord.net_pnl > 0)
            ).scalar() or 0.0

            gross_loss = session.execute(
                select(func.sum(TradeRecord.net_pnl)).where(TradeRecord.net_pnl <= 0)
            ).scalar() or 0.0

            largest_win = session.execute(
                select(func.max(TradeRecord.net_pnl))
            ).scalar() or 0.0

            largest_loss = session.execute(
                select(func.min(TradeRecord.net_pnl))
            ).scalar() or 0.0

            win_rate = (wins / total * 100.0) if total > 0 else 0.0
            profit_factor = (
                abs(gross_profit / gross_loss) if gross_loss != 0 else 0.0
            )

        return {
            "total_trades": total,
            "winning_trades": wins,
            "losing_trades": losses,
            "gross_profit": float(gross_profit),
            "gross_loss": float(gross_loss),
            "largest_win": float(largest_win),
            "largest_loss": float(largest_loss),
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown": 0.0,  # Computed separately from equity curve
        }