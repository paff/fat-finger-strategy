"""
Paper Trading Framework
=======================
A multi-strategy paper trading engine that routes real-time FUTU K_1M bar
pushes to pluggable strategy adapters and manages virtual positions.

Adding a new strategy
---------------------
1. Create paper_trading/strategies/my_strategy.py
2. Subclass BaseStrategy and implement:
       name          (str property)
       k1m_codes     (List[str] property)
       on_bar()      (returns SignalEvent or None)
3. Register with the session:
       session.add(MyStrategy())

Quick start
-----------
  from paper_trading import PaperTradingSession
  from paper_trading.strategies.fat_finger import FatFingerStrategy

  session = PaperTradingSession()
  session.add(FatFingerStrategy())
  session.run()

Entry point:
  python -m paper_trading.run [--dry-run]
"""

from .base_strategy import BaseStrategy
from .engine import PaperTradingEngine
from .models import PaperPosition, PaperTrade, SessionStats, SignalEvent
from .session import PaperTradingSession

__all__ = [
    "BaseStrategy",
    "PaperTradingEngine",
    "PaperTradingSession",
    "SignalEvent",
    "PaperPosition",
    "PaperTrade",
    "SessionStats",
]
