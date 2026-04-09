"""
Unit tests for PaperTradingSession._reconcile_futu_capital()

Covers:
  - Matched FUTU positions (paper + FUTU both have position)
  - Orphaned FUTU positions (FUTU only) → reserved in capital manager
  - No positions → no-op
  - No trader / no capital manager → no-op
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch
import pytest

from paper_trading.capital_manager import CapitalManager
from paper_trading.session import PaperTradingSession


# ── Helpers ───────────────────────────────────────────────────────────────────

def _session() -> PaperTradingSession:
    return PaperTradingSession(round_trip_cost=0.0037, time_stop_bars=240)


def _cm(capital: float = 500_000) -> CapitalManager:
    return CapitalManager(
        initial_capital    = capital,
        max_positions      = 10,
        risk_per_trade_pct = 0.01,
        max_exposure_pct   = 1.0,
    )


def _futu_pos(code: str, qty: int, cost_price: float,
              market_val: float = 0.0, unrealized_pnl: float = 0.0) -> dict:
    return {"code": code, "qty": qty, "cost_price": cost_price,
            "market_val": market_val, "unrealized_pnl": unrealized_pnl}


def _paper_pos(strategy: str, code: str, entry_price: float, qty: int):
    pos = MagicMock()
    pos.stock_code  = code
    pos.strategy_name = strategy
    pos.entry_price = entry_price
    pos.metadata    = {"qty": qty}
    return pos


# ── No trader / no capital manager ────────────────────────────────────────────

class TestReconcileNoOp:

    def test_no_trader_no_error(self):
        s = _session()
        s._reconcile_futu_capital()   # must not raise

    def test_no_capital_manager_no_error(self):
        s = _session()
        s._trader = MagicMock()
        s._reconcile_futu_capital()   # must not raise

    def test_trader_without_get_positions_no_error(self):
        s = _session()
        s._trader = object()           # no get_positions attribute
        s._capital_mgr = _cm()
        s._reconcile_futu_capital()   # must not raise


# ── No open FUTU positions ─────────────────────────────────────────────────────

class TestReconcileEmpty:

    def test_empty_futu_positions_is_noop(self):
        s = _session()
        cm = _cm(capital=500_000)
        s._capital_mgr = cm
        trader = MagicMock()
        trader.get_positions.return_value = []
        s._trader = trader

        s._engine = MagicMock()
        s._engine.open_positions.return_value = []

        s._reconcile_futu_capital()
        assert cm.open_count == 0


# ── Orphaned FUTU positions (not in paper) ────────────────────────────────────

class TestReconcileOrphaned:

    def test_orphaned_futu_position_is_reserved(self):
        s = _session()
        cm = _cm(capital=996_902)
        s._capital_mgr = cm
        trader = MagicMock()
        trader.get_positions.return_value = [
            _futu_pos("HK.09638", qty=100, cost_price=36.05, market_val=3640.0),
        ]
        s._trader = trader
        s._engine = MagicMock()
        s._engine.open_positions.return_value = []   # no paper positions

        s._reconcile_futu_capital()

        assert ("_futu_residual", "HK.09638") in cm._reserved
        assert cm.open_count == 1
        assert cm.available_capital == pytest.approx(996_902 - 36.05 * 100)

    def test_multiple_orphaned_positions_all_reserved(self):
        s = _session()
        cm = _cm(capital=996_902)
        s._capital_mgr = cm
        trader = MagicMock()
        trader.get_positions.return_value = [
            _futu_pos("HK.09638", 100, 36.05),
            _futu_pos("HK.01888", 200, 19.00),
        ]
        s._trader = trader
        s._engine = MagicMock()
        s._engine.open_positions.return_value = []

        s._reconcile_futu_capital()

        assert cm.open_count == 2
        expected_reserved = 36.05 * 100 + 19.00 * 200
        assert cm.available_capital == pytest.approx(996_902 - expected_reserved)


# ── Matched positions (paper + FUTU) ─────────────────────────────────────────

class TestReconcileMatched:

    def test_matched_position_not_double_reserved(self):
        """Matched positions are already reserved by engine.setup(); no extra reserve."""
        s = _session()
        cm = _cm(capital=996_902)
        s._capital_mgr = cm

        # Simulate engine.setup() having reserved the paper position
        cm.reserve("fat_finger", "HK.09638", 36.07, 100)
        initial_count = cm.open_count

        trader = MagicMock()
        trader.get_positions.return_value = [
            _futu_pos("HK.09638", qty=100, cost_price=36.05),
        ]
        s._trader = trader
        s._engine = MagicMock()
        s._engine.open_positions.return_value = [
            _paper_pos("fat_finger", "HK.09638", entry_price=36.07, qty=100),
        ]

        s._reconcile_futu_capital()

        # Count must not increase — matched positions don't get re-reserved
        assert cm.open_count == initial_count

    def test_orphaned_position_registered_with_trader(self):
        """Orphaned positions must be registered with the trader for deal-based release."""
        s = _session()
        cm = _cm(capital=996_902)
        s._capital_mgr = cm
        trader = MagicMock()
        trader.get_positions.return_value = [
            _futu_pos("HK.09638", qty=100, cost_price=36.05),
        ]
        s._trader = trader
        s._engine = MagicMock()
        s._engine.open_positions.return_value = []

        s._reconcile_futu_capital()

        trader.register_orphan_position.assert_called_once_with("HK.09638", 36.05, 100)

    def test_matched_position_not_registered_as_orphan(self):
        """Matched positions must NOT be registered with the trader as orphans."""
        s = _session()
        cm = _cm(capital=996_902)
        s._capital_mgr = cm
        cm.reserve("fat_finger", "HK.09638", 36.07, 100)

        trader = MagicMock()
        trader.get_positions.return_value = [
            _futu_pos("HK.09638", qty=100, cost_price=36.05),
        ]
        s._trader = trader
        s._engine = MagicMock()
        s._engine.open_positions.return_value = [
            _paper_pos("fat_finger", "HK.09638", 36.07, 100),
        ]

        s._reconcile_futu_capital()

        trader.register_orphan_position.assert_not_called()

    def test_mixed_matched_and_orphaned(self):
        s = _session()
        cm = _cm(capital=996_902)
        s._capital_mgr = cm

        # Paper engine reserved the matched position
        cm.reserve("fat_finger", "HK.09638", 36.07, 100)

        trader = MagicMock()
        trader.get_positions.return_value = [
            _futu_pos("HK.09638", qty=100, cost_price=36.05),   # matched
            _futu_pos("HK.01888", qty=200, cost_price=19.00),   # orphaned
        ]
        s._trader = trader
        s._engine = MagicMock()
        s._engine.open_positions.return_value = [
            _paper_pos("fat_finger", "HK.09638", 36.07, 100),
        ]

        s._reconcile_futu_capital()

        # 1 paper reserved + 1 orphaned reserved
        assert cm.open_count == 2
        assert ("_futu_residual", "HK.01888") in cm._reserved
        assert ("fat_finger",     "HK.09638") in cm._reserved
