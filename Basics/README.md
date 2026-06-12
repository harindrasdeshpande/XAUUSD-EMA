# XAUUSD EMA Trend Following Trading System

A complete, production-ready algorithmic trading system for Gold (XAUUSD) using EMA 50/200 crossover strategy.

## Architecture Overview

```
xauusd_trading_system/
├── config/             # Configuration files and loaders
├── core/               # Core engine, signal processor, trade manager
├── broker/             # MT5 broker integration
├── risk/               # Risk management and position sizing
├── strategies/         # EMA strategy logic
├── database/           # SQLite models and CRUD
├── logs/               # Log files (auto-created)
├── webhook/            # FastAPI webhook server
├── backtesting/        # Python backtesting engine
├── tests/              # pytest unit + integration tests
├── reports/            # Exported backtest reports
└── scripts/            # Deployment and utility scripts
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your broker credentials and API keys
```

### 3. Initialize Database
```bash
python scripts/init_db.py
```

### 4. Start Webhook Server
```bash
python -m webhook.server
```

### 5. Run Trading Engine
```bash
python main.py
```

### 6. Run Backtests
```bash
python -m backtesting.runner --symbol XAUUSD --timeframe D1 --start 2020-01-01 --end 2024-12-31
```

## Strategy Logic

- **Entry Long**: EMA 50 crosses above EMA 200 (confirmed on bar close)
- **Entry Short**: EMA 50 crosses below EMA 200 (confirmed on bar close)
- **Exit**: Opposite crossover (close position, remain flat, re-enter on next signal)
- **Risk**: 5% of account equity per trade
- **Position Sizing**: Lot size calculated from equity, SL distance, tick value

## Timeframes Supported
- Daily (D1)
- 4-Hour (H4)
- 1-Hour (H1)

## Pine Script
See `pine_script/xauusd_ema_strategy.pine` for the complete TradingView strategy.

## Testing
```bash
pytest tests/ -v --tb=short
```

## Deployment
See `DEPLOYMENT.md` for full VPS deployment guide.