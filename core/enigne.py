"""
core/engine.py
==============
Main trading engine. Orchestrates all components: broker, strategy,
signal processor, trade manager, and database. Runs the main loop.
"""

from __future__ import annotations

import logging
import signal as sys_signal
import time
from datetime import datetime
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler

from config.settings import get_settings
from core.signal_processor import SignalProcessor
from core.trade_manager import TradeManager

logger = logging.getLogger(__name__)


class TradingEngine:
    """
    Top-level trading engine that wires all components together
    and drives the main execution loop.

    Lifecycle:
    1. Initialize all subsystems
    2. Connect to broker
    3. Start scheduler (tick every bar close)
    4. Process signals from strategy or webhook queue
    5. Gracefully shutdown on SIGTERM/SIGINT
    """

    def __init__(
        self,
        broker,
        strategy,
        risk_manager,
        db_manager,
        signal_processor: Optional[SignalProcessor] = None,
        trade_manager: Optional[TradeManager] = None,
    ) -> None:
        """
        Initialize the trading engine.

        Args:
            broker: IBroker implementation
            strategy: IStrategy implementation
            risk_manager: RiskManager instance
            db_manager: DatabaseManager instance
            signal_processor: Optional pre-built SignalProcessor
            trade_manager: Optional pre-built TradeManager
        """
        self._broker = broker
        self._strategy = strategy
        self._risk = risk_manager
        self._db = db_manager
        self._settings = get_settings()

        self._signal_processor = signal_processor or SignalProcessor()
        self._trade_manager = trade_manager or TradeManager(
            broker=broker,
            risk_manager=risk_manager,
            db_manager=db_manager,
        )

        self._scheduler = BackgroundScheduler(daemon=True)
        self._running: bool = False
        self._signal_queue: list = []

        # Register OS signal handlers for graceful shutdown
        sys_signal.signal(sys_signal.SIGTERM, self._shutdown_handler)
        sys_signal.signal(sys_signal.SIGINT, self._shutdown_handler)

        logger.info(
            "TradingEngine initialized | symbol=%s | timeframe=%s",
            self._settings.symbol,
            self._settings.primary_timeframe,
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """
        Start the trading engine.

        1. Verify broker connection
        2. Initialize DB schema
        3. Start scheduler
        4. Enter main loop
        """
        logger.info("=" * 60)
        logger.info("XAUUSD Trading Engine starting...")
        logger.info("=" * 60)

        # Broker connection
        if not self._broker.connect():
            logger.critical("Failed to connect to broker — aborting startup")
            return

        account = self._broker.get_account_info()
        if account:
            logger.info(
                "Connected | Account=%d | Balance=%.2f %s | Equity=%.2f",
                account.login,
                account.balance,
                account.currency,
                account.equity,
            )

        # Database
        self._db.initialize()

        # Scheduler: tick aligned to bar close
        self._schedule_ticks()
        self._scheduler.start()
        self._running = True

        logger.info("Engine running. Press Ctrl+C to stop.")

        # Main loop — spin until stopped
        try:
            while self._running:
                self._process_signal_queue()
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Gracefully stop the engine."""
        logger.info("Stopping trading engine...")
        self._running = False
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
        if self._broker.is_connected():
            self._broker.disconnect()
        logger.info("Engine stopped.")

    def submit_signal_from_webhook(self, signal) -> None:
        """
        Thread-safe method to enqueue a signal from the webhook server.

        Args:
            signal: Signal object received from TradingView alert.
        """
        self._signal_queue.append(signal)
        logger.debug("Signal enqueued from webhook: %s", signal.signal_type)

    # ── Scheduler ─────────────────────────────────────────────────────────────

    def _schedule_ticks(self) -> None:
        """Configure APScheduler jobs based on timeframe."""
        tf = self._settings.primary_timeframe.value

        schedule_map = {
            "H1": {"trigger": "cron", "minute": "0"},
            "H4": {"trigger": "cron", "hour": "*/4", "minute": "1"},
            "D1": {"trigger": "cron", "hour": "0", "minute": "1"},
        }

        job_kwargs = schedule_map.get(tf, {"trigger": "interval", "minutes": 60})
        self._scheduler.add_job(
            self._on_bar_close,
            id="bar_close_tick",
            misfire_grace_time=60,
            **job_kwargs,
        )
        logger.info("Scheduler configured for timeframe=%s | %s", tf, job_kwargs)

    # ── Bar Close Handler ─────────────────────────────────────────────────────

    def _on_bar_close(self) -> None:
        """
        Called by scheduler at each bar close.

        1. Check broker connection
        2. Verify market is open
        3. Pull latest bars from broker
        4. Run strategy to detect crossover
        5. Process resulting signal
        """
        logger.debug("Bar close tick at %s", datetime.utcnow())

        # Re-connect if needed
        if not self._broker.is_connected():
            logger.warning("Broker disconnected — attempting reconnect")
            if not self._broker.connect():
                logger.error("Reconnect failed — skipping tick")
                return

        # Market open check
        if not self._broker.is_market_open(self._settings.symbol):
            logger.debug("Market closed — skipping tick")
            return

        try:
            # Fetch enough bars for EMA 200 + buffer
            bars_needed = self._settings.ema_slow_period + 50
            bars = self._broker.get_bars(
                symbol=self._settings.symbol,
                timeframe=self._settings.primary_timeframe.value,
                count=bars_needed,
            )

            if bars is None or len(bars) < self._settings.ema_slow_period + 2:
                logger.warning("Insufficient bars returned (%s) — skipping", len(bars) if bars else 0)
                return

            # Run strategy
            raw_signal = self._strategy.evaluate(bars)

            if raw_signal is None:
                logger.debug("Strategy returned no signal")
                return

            # Process signal (validation + MTF filter)
            confirmed = self._signal_processor.process(raw_signal)
            if confirmed is None:
                return

            # Act on signal
            self._trade_manager.on_signal(confirmed)

        except Exception as exc:
            logger.exception("Unhandled error in bar close handler: %s", exc)
            self._db.save_error(str(exc), context="bar_close")

    # ── Signal Queue (from webhook) ───────────────────────────────────────────

    def _process_signal_queue(self) -> None:
        """Drain and process signals queued by the webhook server."""
        while self._signal_queue:
            raw_signal = self._signal_queue.pop(0)
            try:
                confirmed = self._signal_processor.process(raw_signal)
                if confirmed:
                    self._trade_manager.on_signal(confirmed)
            except Exception as exc:
                logger.exception("Error processing queued signal: %s", exc)
                self._db.save_error(str(exc), context="webhook_queue")

    # ── OS Signal Handler ─────────────────────────────────────────────────────

    def _shutdown_handler(self, signum, frame) -> None:
        """Handle SIGTERM / SIGINT for graceful shutdown."""
        logger.info("Received shutdown signal %d", signum)
        self._running = False