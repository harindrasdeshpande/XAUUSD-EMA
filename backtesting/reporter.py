"""
backtesting/engine.py
=====================
Event-driven backtesting engine for the EMA 50/200 strategy.

Architecture:
- Iterates over historical OHLCV bars in chronological order
- At each bar, only data UP TO that bar is visible to the strategy
  (look-ahead prevention)
- Simulates realistic fill: spread + commission + slippage
- Tracks equity curve bar-by-bar
- Computes all performance metrics post-run

Metrics computed:
    Net profit / loss       Win rate            Profit factor
    Sharpe ratio            Sortino ratio       Max drawdown (%)
    CAGR                    Avg win / Avg loss  Total trades
    Largest win / loss      Avg hold duration
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from core.models import (
    CrossoverType,
    PerformanceMetrics,
    SignalType,
    TradeDirection,
)
from strategies.ema_strategy import EMAStrategy

logger = logging.getLogger(__name__)


@dataclass
class BacktestTrade:
    """Single closed trade record in the backtest."""
    direction: TradeDirection
    open_bar_idx: int
    open_time: datetime
    open_price: float
    close_bar_idx: int
    close_time: datetime
    close_price: float
    lot_size: float
    stop_loss: float
    gross_pnl: float
    commission: float
    net_pnl: float
    exit_reason: str = "SIGNAL"

    @property
    def duration_bars(self) -> int:
        return self.close_bar_idx - self.open_bar_idx


@dataclass
class BacktestConfig:
    """
    Configuration for a single backtest run.

    Attributes:
        symbol:           Instrument ticker
        timeframe:        Timeframe string
        initial_balance:  Starting account balance
        risk_percent:     Risk per trade as % of equity
        commission_per_lot: Round-trip commission per standard lot
        spread_points:    Simulated spread in points (0.01 per point for XAUUSD)
        slippage_points:  Simulated slippage on fills
        tick_size:        Minimum price increment
        tick_value:       P&L per tick per lot (USD)
        contract_size:    Units per lot
        fast_period:      EMA fast period
        slow_period:      EMA slow period
        atr_period:       ATR period for stop-loss
        volume_min:       Minimum lot size
        volume_max:       Maximum lot size
        volume_step:      Lot size increment
    """
    symbol: str = "XAUUSD"
    timeframe: str = "H4"
    initial_balance: float = 10_000.0
    risk_percent: float = 5.0
    commission_per_lot: float = 7.0
    spread_points: int = 20
    slippage_points: int = 5
    tick_size: float = 0.01
    tick_value: float = 1.0
    contract_size: float = 100.0
    fast_period: int = 50
    slow_period: int = 200
    atr_period: int = 14
    volume_min: float = 0.01
    volume_max: float = 100.0
    volume_step: float = 0.01


class BacktestEngine:
    """
    Bar-by-bar event-driven backtesting engine.

    Usage:
        engine = BacktestEngine(config)
        results = engine.run(historical_df)
        metrics = results.metrics
        equity_curve = results.equity_curve
    """

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self._cfg = config or BacktestConfig()
        logger.info(
            "BacktestEngine initialized | %s %s | balance=%.2f | risk=%.1f%%",
            self._cfg.symbol, self._cfg.timeframe,
            self._cfg.initial_balance, self._cfg.risk_percent,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, bars: pd.DataFrame) -> "BacktestResult":
        """
        Run the backtest over the provided historical bars.

        Args:
            bars: DataFrame with [time, open, high, low, close, volume],
                  oldest-first, ALL rows are closed bars.

        Returns:
            BacktestResult with trades, equity curve, and metrics.
        """
        logger.info(
            "Backtest starting | bars=%d | from=%s | to=%s",
            len(bars),
            bars["time"].iloc[0] if len(bars) > 0 else "N/A",
            bars["time"].iloc[-1] if len(bars) > 0 else "N/A",
        )

        # Pre-compute indicators on full dataset
        strategy = EMAStrategy(
            symbol=self._cfg.symbol,
            timeframe=self._cfg.timeframe,
            fast_period=self._cfg.fast_period,
            slow_period=self._cfg.slow_period,
            atr_period=self._cfg.atr_period,
        )
        full_df = strategy.get_indicators(bars)

        balance = self._cfg.initial_balance
        equity = balance
        equity_curve: list[dict] = []
        trades: list[BacktestTrade] = []
        open_trade: Optional[BacktestTrade] = None
        last_signal: Optional[SignalType] = None

        min_bars = self._cfg.slow_period + 2

        # ── Bar-by-bar loop ───────────────────────────────────────────────────
        for i in range(min_bars, len(full_df)):
            bar = full_df.iloc[i]
            prev_bar = full_df.iloc[i - 1]

            bar_time = bar["time"]
            close = float(bar["close"])
            high = float(bar["high"])
            low = float(bar["low"])

            # ── Check stop-loss hit on OPEN of this bar ───────────────────────
            if open_trade is not None:
                sl_hit = False
                if open_trade.direction == TradeDirection.LONG:
                    if low <= open_trade.stop_loss:
                        # SL fill at SL price (worst case: gap through)
                        sl_price = min(open_trade.stop_loss, float(bar["open"]))
                        open_trade = self._close_trade(
                            open_trade, i, bar_time, sl_price, "SL"
                        )
                        trades.append(open_trade)
                        balance += open_trade.net_pnl
                        open_trade = None
                        sl_hit = True
                elif open_trade.direction == TradeDirection.SHORT:
                    if high >= open_trade.stop_loss:
                        sl_price = max(open_trade.stop_loss, float(bar["open"]))
                        open_trade = self._close_trade(
                            open_trade, i, bar_time, sl_price, "SL"
                        )
                        trades.append(open_trade)
                        balance += open_trade.net_pnl
                        open_trade = None
                        sl_hit = True

            # ── Detect crossover on CLOSE of this bar ─────────────────────────
            curr_fast = bar["ema_fast"]
            curr_slow = bar["ema_slow"]
            prev_fast = prev_bar["ema_fast"]
            prev_slow = prev_bar["ema_slow"]

            crossover = CrossoverType.NONE
            if not any(pd.isna(v) for v in [curr_fast, curr_slow, prev_fast, prev_slow]):
                if prev_fast <= prev_slow and curr_fast > curr_slow:
                    crossover = CrossoverType.BULLISH
                elif prev_fast >= prev_slow and curr_fast < curr_slow:
                    crossover = CrossoverType.BEARISH

            new_signal: Optional[SignalType] = None
            if crossover == CrossoverType.BULLISH:
                new_signal = SignalType.LONG
            elif crossover == CrossoverType.BEARISH:
                new_signal = SignalType.SHORT

            if new_signal is not None and new_signal != last_signal:
                # Close opposite position (without immediate reversal)
                if open_trade is not None:
                    open_trade = self._close_trade(
                        open_trade, i, bar_time, self._fill_price(close, open_trade.direction, closing=True), "SIGNAL"
                    )
                    trades.append(open_trade)
                    balance += open_trade.net_pnl
                    open_trade = None
                    # Per strategy spec: remain flat, enter on NEXT bar's signal
                    last_signal = new_signal
                else:
                    # No open position — open new trade on this signal
                    fill = self._entry_fill_price(close, new_signal)
                    atr = float(bar["atr"]) if not pd.isna(bar.get("atr", np.nan)) else 0.0
                    sl_price = self._compute_sl(fill, new_signal, atr)
                    lot_size = self._compute_lot_size(balance, fill, sl_price)

                    if lot_size >= self._cfg.volume_min:
                        direction = (
                            TradeDirection.LONG if new_signal == SignalType.LONG
                            else TradeDirection.SHORT
                        )
                        open_trade = BacktestTrade(
                            direction=direction,
                            open_bar_idx=i,
                            open_time=bar_time,
                            open_price=fill,
                            close_bar_idx=i,
                            close_time=bar_time,
                            close_price=fill,
                            lot_size=lot_size,
                            stop_loss=sl_price,
                            gross_pnl=0.0,
                            commission=lot_size * self._cfg.commission_per_lot,
                            net_pnl=0.0,
                        )
                    last_signal = new_signal

            # ── Update floating equity ────────────────────────────────────────
            if open_trade is not None:
                floating = self._compute_pnl(open_trade, close)
                equity = balance + floating
            else:
                equity = balance

            equity_curve.append({
                "time": bar_time,
                "balance": balance,
                "equity": equity,
                "open_trade": open_trade.direction.value if open_trade else None,
            })

        # ── Force-close any remaining open trade at final bar ─────────────────
        if open_trade is not None:
            last_bar = full_df.iloc[-1]
            close_price = self._fill_price(float(last_bar["close"]), open_trade.direction, closing=True)
            open_trade = self._close_trade(
                open_trade, len(full_df) - 1, last_bar["time"], close_price, "END"
            )
            trades.append(open_trade)
            balance += open_trade.net_pnl

        equity_df = pd.DataFrame(equity_curve)
        metrics = self._compute_metrics(trades, equity_df, self._cfg.initial_balance, balance)

        logger.info(
            "Backtest complete | trades=%d | net_pnl=%.2f | win_rate=%.1f%% | "
            "max_dd=%.2f%% | sharpe=%.2f",
            metrics.total_trades, metrics.net_profit,
            metrics.win_rate, metrics.max_drawdown_pct, metrics.sharpe_ratio,
        )

        return BacktestResult(
            config=self._cfg,
            trades=trades,
            equity_curve=equity_df,
            metrics=metrics,
            bars=full_df,
        )

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _entry_fill_price(self, close: float, signal: SignalType) -> float:
        """Simulate entry fill: ask for longs (close + half spread), bid for shorts."""
        half_spread = (self._cfg.spread_points * self._cfg.tick_size) / 2.0
        slippage = self._cfg.slippage_points * self._cfg.tick_size
        if signal == SignalType.LONG:
            return round(close + half_spread + slippage, 2)
        return round(close - half_spread - slippage, 2)

    def _fill_price(self, close: float, direction: TradeDirection, closing: bool) -> float:
        """Get fill price for closing a position."""
        half_spread = (self._cfg.spread_points * self._cfg.tick_size) / 2.0
        if direction == TradeDirection.LONG:
            return round(close - half_spread, 2)  # Close long at bid
        return round(close + half_spread, 2)       # Close short at ask

    def _compute_sl(self, entry: float, signal: SignalType, atr: float) -> float:
        """Compute ATR-based or fixed-distance stop loss."""
        if atr > 0:
            dist = atr * 2.0
        else:
            dist = 200.0 * self._cfg.tick_size
        if signal == SignalType.LONG:
            return round(entry - dist, 2)
        return round(entry + dist, 2)

    def _compute_lot_size(self, balance: float, entry: float, sl: float) -> float:
        """
        Position sizing: risk_percent of balance / (SL distance in P&L per lot).

        Formula:
            risk_amount   = balance × (risk_percent / 100)
            sl_distance   = |entry - sl|
            value_per_lot = (sl_distance / tick_size) × tick_value
            lot_size      = risk_amount / value_per_lot
        """
        risk_amount = balance * (self._cfg.risk_percent / 100.0)
        sl_dist = abs(entry - sl)
        if sl_dist < self._cfg.tick_size:
            return 0.0
        value_per_lot = (sl_dist / self._cfg.tick_size) * self._cfg.tick_value
        raw_lot = risk_amount / value_per_lot
        import math
        step = self._cfg.volume_step
        lot = math.floor(raw_lot / step) * step
        lot = max(self._cfg.volume_min, min(self._cfg.volume_max, lot))
        return round(lot, 2)

    def _compute_pnl(self, trade: BacktestTrade, current_price: float) -> float:
        """Compute floating P&L for an open trade."""
        if trade.direction == TradeDirection.LONG:
            return ((current_price - trade.open_price) / self._cfg.tick_size) * self._cfg.tick_value * trade.lot_size
        return ((trade.open_price - current_price) / self._cfg.tick_size) * self._cfg.tick_value * trade.lot_size

    def _close_trade(
        self,
        trade: BacktestTrade,
        bar_idx: int,
        bar_time,
        close_price: float,
        exit_reason: str,
    ) -> BacktestTrade:
        """Populate close fields of an open BacktestTrade."""
        gross_pnl = self._compute_pnl(trade, close_price)
        commission = trade.lot_size * self._cfg.commission_per_lot
        trade.close_bar_idx = bar_idx
        trade.close_time = bar_time
        trade.close_price = close_price
        trade.gross_pnl = gross_pnl
        trade.commission = commission
        trade.net_pnl = gross_pnl - commission
        trade.exit_reason = exit_reason
        return trade

    def _compute_metrics(
        self,
        trades: list[BacktestTrade],
        equity_df: pd.DataFrame,
        start_balance: float,
        end_balance: float,
    ) -> PerformanceMetrics:
        """Compute all performance metrics from the completed trade list."""
        metrics = PerformanceMetrics(
            start_balance=start_balance,
            end_balance=end_balance,
            total_trades=len(trades),
        )

        if not trades:
            return metrics

        pnls = [t.net_pnl for t in trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        metrics.winning_trades = len(wins)
        metrics.losing_trades = len(losses)
        metrics.gross_profit = sum(wins)
        metrics.gross_loss = sum(losses)
        metrics.largest_win = max(wins) if wins else 0.0
        metrics.largest_loss = min(losses) if losses else 0.0
        metrics.avg_hold_bars = float(np.mean([t.duration_bars for t in trades]))
        metrics.calculate_derived()

        # ── Equity curve metrics ──────────────────────────────────────────────
        if len(equity_df) > 1:
            equity_series = equity_df["equity"].astype(float)
            peak = equity_series.cummax()
            drawdown = (equity_series - peak) / peak * 100.0
            metrics.max_drawdown = float((equity_series - peak).min())
            metrics.max_drawdown_pct = float(drawdown.min())

            # Daily returns (approximate bar returns)
            returns = equity_series.pct_change().dropna()
            if len(returns) > 1 and returns.std() > 0:
                metrics.sharpe_ratio = float(
                    returns.mean() / returns.std() * np.sqrt(252)
                )
                downside = returns[returns < 0]
                if len(downside) > 0 and downside.std() > 0:
                    metrics.sortino_ratio = float(
                        returns.mean() / downside.std() * np.sqrt(252)
                    )

        # ── CAGR ─────────────────────────────────────────────────────────────
        if len(equity_df) > 1 and start_balance > 0:
            start_time = pd.to_datetime(equity_df["time"].iloc[0])
            end_time = pd.to_datetime(equity_df["time"].iloc[-1])
            years = (end_time - start_time).days / 365.25
            if years > 0 and end_balance > 0:
                metrics.cagr = float(
                    ((end_balance / start_balance) ** (1.0 / years) - 1.0) * 100.0
                )

        return metrics


@dataclass
class BacktestResult:
    """Container for all results from a completed backtest."""
    config: BacktestConfig
    trades: list[BacktestTrade]
    equity_curve: pd.DataFrame
    metrics: PerformanceMetrics
    bars: pd.DataFrame = field(repr=False)

    def summary(self) -> str:
        """Return a formatted text summary of backtest results."""
        m = self.metrics
        lines = [
            "=" * 60,
            f"  BACKTEST RESULTS — {self.config.symbol} {self.config.timeframe}",
            "=" * 60,
            f"  Start Balance   : ${m.start_balance:>12,.2f}",
            f"  End Balance     : ${m.end_balance:>12,.2f}",
            f"  Net Profit      : ${m.net_profit:>12,.2f}",
            f"  CAGR            : {m.cagr:>11.2f}%",
            f"  Max Drawdown    : {m.max_drawdown_pct:>11.2f}%",
            "-" * 60,
            f"  Total Trades    : {m.total_trades:>12d}",
            f"  Win Rate        : {m.win_rate:>11.2f}%",
            f"  Profit Factor   : {m.profit_factor:>11.2f}",
            f"  Avg Win         : ${m.avg_win:>12,.2f}",
            f"  Avg Loss        : ${m.avg_loss:>12,.2f}",
            f"  Largest Win     : ${m.largest_win:>12,.2f}",
            f"  Largest Loss    : ${m.largest_loss:>12,.2f}",
            f"  Avg Hold (bars) : {m.avg_hold_bars:>11.1f}",
            "-" * 60,
            f"  Sharpe Ratio    : {m.sharpe_ratio:>11.2f}",
            f"  Sortino Ratio   : {m.sortino_ratio:>11.2f}",
            "=" * 60,
        ]
        return "\n".join(lines)