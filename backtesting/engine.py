"""
backtesting/reporter.py
=======================
Generates professional backtest reports from BacktestResult objects.

Exports:
    - CSV  : trade list and equity curve
    - Excel: multi-tab workbook (summary, trades, equity curve)
    - JSON : machine-readable full results
    - PNG  : equity curve chart with drawdown panel
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from backtesting.engine import BacktestResult
from config.settings import get_settings

logger = logging.getLogger(__name__)


class BacktestReporter:
    """
    Generates reports from BacktestResult objects.

    Usage:
        reporter = BacktestReporter()
        reporter.export_all(result, run_id="20240115_H4")
    """

    def __init__(self, output_dir: Optional[str] = None) -> None:
        settings = get_settings()
        self._output_dir = Path(output_dir or settings.backtest_report_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("BacktestReporter initialized | output_dir=%s", self._output_dir)

    # ── Public API ────────────────────────────────────────────────────────────

    def export_all(
        self,
        result: BacktestResult,
        run_id: Optional[str] = None,
    ) -> dict[str, Path]:
        """
        Export all report formats from a backtest result.

        Args:
            result: Completed BacktestResult.
            run_id: Optional run identifier for filenames.
                    Defaults to timestamp.

        Returns:
            Dict mapping format name to output file path.
        """
        if run_id is None:
            run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        prefix = f"{result.config.symbol}_{result.config.timeframe}_{run_id}"
        paths: dict[str, Path] = {}

        paths["csv_trades"] = self.export_trades_csv(result, prefix)
        paths["csv_equity"] = self.export_equity_csv(result, prefix)
        paths["excel"]      = self.export_excel(result, prefix)
        paths["json"]       = self.export_json(result, prefix)
        paths["chart"]      = self.export_chart(result, prefix)

        logger.info("All reports exported for run_id=%s", run_id)
        print(result.summary())

        return paths

    def export_trades_csv(self, result: BacktestResult, prefix: str) -> Path:
        """Export trade list to CSV."""
        path = self._output_dir / f"{prefix}_trades.csv"
        rows = []
        for t in result.trades:
            rows.append({
                "direction":      t.direction.value,
                "open_time":      t.open_time,
                "open_price":     t.open_price,
                "close_time":     t.close_time,
                "close_price":    t.close_price,
                "lot_size":       t.lot_size,
                "stop_loss":      t.stop_loss,
                "gross_pnl":      round(t.gross_pnl, 2),
                "commission":     round(t.commission, 2),
                "net_pnl":        round(t.net_pnl, 2),
                "duration_bars":  t.duration_bars,
                "exit_reason":    t.exit_reason,
            })
        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        logger.info("Trades CSV exported: %s (%d rows)", path, len(rows))
        return path

    def export_equity_csv(self, result: BacktestResult, prefix: str) -> Path:
        """Export equity curve to CSV."""
        path = self._output_dir / f"{prefix}_equity.csv"
        result.equity_curve.to_csv(path, index=False)
        logger.info("Equity curve CSV exported: %s", path)
        return path

    def export_json(self, result: BacktestResult, prefix: str) -> Path:
        """Export complete results as structured JSON."""
        path = self._output_dir / f"{prefix}_results.json"
        metrics = result.metrics

        data = {
            "run_id": prefix,
            "generated_at": datetime.utcnow().isoformat(),
            "config": {
                "symbol":         result.config.symbol,
                "timeframe":      result.config.timeframe,
                "initial_balance": result.config.initial_balance,
                "risk_percent":   result.config.risk_percent,
                "fast_period":    result.config.fast_period,
                "slow_period":    result.config.slow_period,
                "commission":     result.config.commission_per_lot,
                "spread_points":  result.config.spread_points,
            },
            "metrics": {
                "start_balance":   metrics.start_balance,
                "end_balance":     round(metrics.end_balance, 2),
                "net_profit":      round(metrics.net_profit, 2),
                "total_trades":    metrics.total_trades,
                "winning_trades":  metrics.winning_trades,
                "losing_trades":   metrics.losing_trades,
                "win_rate":        round(metrics.win_rate, 2),
                "profit_factor":   round(metrics.profit_factor, 2),
                "max_drawdown":    round(metrics.max_drawdown, 2),
                "max_drawdown_pct": round(metrics.max_drawdown_pct, 2),
                "sharpe_ratio":    round(metrics.sharpe_ratio, 2),
                "sortino_ratio":   round(metrics.sortino_ratio, 2),
                "cagr":            round(metrics.cagr, 2),
                "avg_win":         round(metrics.avg_win, 2),
                "avg_loss":        round(metrics.avg_loss, 2),
                "largest_win":     round(metrics.largest_win, 2),
                "largest_loss":    round(metrics.largest_loss, 2),
                "avg_hold_bars":   round(metrics.avg_hold_bars, 1),
            },
            "trades": [
                {
                    "direction":    t.direction.value,
                    "open_time":    t.open_time.isoformat() if hasattr(t.open_time, "isoformat") else str(t.open_time),
                    "open_price":   t.open_price,
                    "close_time":   t.close_time.isoformat() if hasattr(t.close_time, "isoformat") else str(t.close_time),
                    "close_price":  t.close_price,
                    "lot_size":     t.lot_size,
                    "net_pnl":      round(t.net_pnl, 2),
                    "exit_reason":  t.exit_reason,
                }
                for t in result.trades
            ],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

        logger.info("JSON report exported: %s", path)
        return path

    def export_excel(self, result: BacktestResult, prefix: str) -> Path:
        """Export multi-tab Excel workbook with summary, trades, and equity."""
        path = self._output_dir / f"{prefix}_report.xlsx"
        metrics = result.metrics

        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            # ── Tab 1: Summary ────────────────────────────────────────────────
            summary_data = {
                "Metric": [
                    "Symbol", "Timeframe", "Initial Balance", "End Balance",
                    "Net Profit", "CAGR (%)", "Max Drawdown (%)",
                    "Total Trades", "Winning Trades", "Losing Trades",
                    "Win Rate (%)", "Profit Factor",
                    "Sharpe Ratio", "Sortino Ratio",
                    "Avg Win", "Avg Loss", "Largest Win", "Largest Loss",
                    "Avg Hold (bars)",
                ],
                "Value": [
                    result.config.symbol,
                    result.config.timeframe,
                    f"${metrics.start_balance:,.2f}",
                    f"${metrics.end_balance:,.2f}",
                    f"${metrics.net_profit:,.2f}",
                    f"{metrics.cagr:.2f}",
                    f"{metrics.max_drawdown_pct:.2f}",
                    metrics.total_trades,
                    metrics.winning_trades,
                    metrics.losing_trades,
                    f"{metrics.win_rate:.2f}",
                    f"{metrics.profit_factor:.2f}",
                    f"{metrics.sharpe_ratio:.2f}",
                    f"{metrics.sortino_ratio:.2f}",
                    f"${metrics.avg_win:,.2f}",
                    f"${metrics.avg_loss:,.2f}",
                    f"${metrics.largest_win:,.2f}",
                    f"${metrics.largest_loss:,.2f}",
                    f"{metrics.avg_hold_bars:.1f}",
                ],
            }
            pd.DataFrame(summary_data).to_excel(writer, sheet_name="Summary", index=False)

            # ── Tab 2: Trades ─────────────────────────────────────────────────
            rows = []
            for t in result.trades:
                rows.append({
                    "Direction":     t.direction.value,
                    "Open Time":     t.open_time,
                    "Open Price":    t.open_price,
                    "Close Time":    t.close_time,
                    "Close Price":   t.close_price,
                    "Lot Size":      t.lot_size,
                    "Stop Loss":     t.stop_loss,
                    "Gross PnL":     round(t.gross_pnl, 2),
                    "Commission":    round(t.commission, 2),
                    "Net PnL":       round(t.net_pnl, 2),
                    "Duration (bars)": t.duration_bars,
                    "Exit Reason":   t.exit_reason,
                })
            pd.DataFrame(rows).to_excel(writer, sheet_name="Trades", index=False)

            # ── Tab 3: Equity Curve ───────────────────────────────────────────
            result.equity_curve.to_excel(writer, sheet_name="Equity Curve", index=False)

        logger.info("Excel report exported: %s", path)
        return path

    def export_chart(self, result: BacktestResult, prefix: str) -> Path:
        """
        Export equity curve + drawdown chart as PNG.

        Returns path to chart file. If matplotlib is unavailable, returns
        a placeholder path and logs a warning.
        """
        path = self._output_dir / f"{prefix}_chart.png"
        try:
            import matplotlib
            matplotlib.use("Agg")  # Non-interactive backend
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec

            equity_df = result.equity_curve.copy()
            equity_df["time"] = pd.to_datetime(equity_df["time"])
            equity = equity_df["equity"].astype(float)
            peak = equity.cummax()
            drawdown = (equity - peak) / peak * 100.0

            fig = plt.figure(figsize=(14, 8))
            fig.suptitle(
                f"Backtest: {result.config.symbol} {result.config.timeframe} | "
                f"Net P&L: ${result.metrics.net_profit:,.2f} | "
                f"Win Rate: {result.metrics.win_rate:.1f}% | "
                f"Sharpe: {result.metrics.sharpe_ratio:.2f}",
                fontsize=12,
            )

            gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.05)

            # Equity curve
            ax1 = fig.add_subplot(gs[0])
            ax1.plot(equity_df["time"], equity, color="#2196F3", linewidth=1.5, label="Equity")
            ax1.fill_between(equity_df["time"], result.config.initial_balance, equity,
                             where=equity >= result.config.initial_balance,
                             alpha=0.2, color="green")
            ax1.fill_between(equity_df["time"], result.config.initial_balance, equity,
                             where=equity < result.config.initial_balance,
                             alpha=0.2, color="red")
            ax1.axhline(y=result.config.initial_balance, color="gray", linestyle="--", alpha=0.5)
            ax1.set_ylabel("Equity ($)")
            ax1.legend(loc="upper left")
            ax1.grid(True, alpha=0.3)
            ax1.set_xticklabels([])

            # Drawdown panel
            ax2 = fig.add_subplot(gs[1], sharex=ax1)
            ax2.fill_between(equity_df["time"], drawdown, 0, alpha=0.7, color="red")
            ax2.set_ylabel("Drawdown (%)")
            ax2.set_xlabel("Date")
            ax2.grid(True, alpha=0.3)

            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            logger.info("Chart exported: %s", path)

        except ImportError:
            logger.warning("matplotlib not available — chart skipped")

        return path