"""Core trading engine package."""
from core.engine import TradingEngine
from core.signal_processor import SignalProcessor
from core.trade_manager import TradeManager

__all__ = ["TradingEngine", "SignalProcessor", "TradeManager"]