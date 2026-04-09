"""
Unit tests for data/connectors/futu_simulate_trader.py

All tests mock the FUTU SDK — no FUTU OpenD connection required.
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch, call
from typing import Optional

import pandas as pd
import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_trader(**kwargs):
    """Return a FutuSimulateTrader with FUTU mocked out."""
    from data.connectors.futu_simulate_trader import FutuSimulateTrader
    defaults = dict(host="127.0.0.1", port=12321, default_qty=100)
    defaults.update(kwargs)
    return FutuSimulateTrader(**defaults)


def _order_df(order_id: int, status: str, dealt_qty: int = 100) -> pd.DataFrame:
    return pd.DataFrame([{
        "order_id":     order_id,
        "order_status": status,
        "dealt_qty":    dealt_qty,
        "qty":          100,
    }])


def _deal_df(code: str = "HK.09638") -> pd.DataFrame:
    return pd.DataFrame([{
        "deal_id":    "D001",
        "order_id":   "O001",
        "code":        code,
        "trd_side":   "BUY",
        "qty":         100,
        "price":       36.07,
        "create_time": "2026-03-20 15:24:17",
        "commission":  10.0,
    }])


# ── connect() ─────────────────────────────────────────────────────────────────

class TestConnect:

    def test_connect_succeeds(self):
        trader = _make_trader()
        mock_ctx = MagicMock()
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=mock_ctx):
            result = trader.connect()

        assert result is True
        assert trader._connected is True

    def test_connect_passes_filter_trdmarket_not_trd_env(self):
        """Constructor must use filter_trdmarket; trd_env is a per-call arg, not a ctor arg."""
        trader = _make_trader()
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=MagicMock()) as mock_cls:
            trader.connect()

        _, kwargs = mock_cls.call_args
        assert "trd_env" not in kwargs, (
            "trd_env must not be passed to OpenSecTradeContext constructor — "
            "it caused 'unexpected keyword argument' at runtime."
        )
        assert "filter_trdmarket" in kwargs

    def test_connect_never_uses_real_env(self):
        """trd_env=REAL must never appear anywhere in the constructor call."""
        trader = _make_trader()
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=MagicMock()) as mock_cls:
            trader.connect()

        _, kwargs = mock_cls.call_args
        for v in kwargs.values():
            assert str(v).upper() != "REAL", f"Found REAL value in constructor kwargs: {kwargs}"

    def test_connect_calls_sysconfig_when_rsa_set(self):
        trader = _make_trader(rsa_file="/path/to/key.pem")
        mock_sys = MagicMock()
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=MagicMock()), \
             patch("data.connectors.futu_simulate_trader.SysConfig", mock_sys):
            trader.connect()

        mock_sys.enable_proto_encrypt.assert_called_once_with(True)
        mock_sys.set_init_rsa_file.assert_called_once_with("/path/to/key.pem")

    def test_connect_skips_sysconfig_when_no_rsa(self):
        trader = _make_trader(rsa_file="")
        mock_sys = MagicMock()
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=MagicMock()), \
             patch("data.connectors.futu_simulate_trader.SysConfig", mock_sys):
            trader.connect()

        mock_sys.enable_proto_encrypt.assert_not_called()


# ── on_open() ─────────────────────────────────────────────────────────────────

class TestOnOpen:

    def _connected_trader(self, place_order_return=(0, pd.DataFrame([{"order_id": 42}]))):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = place_order_return
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=mock_ctx):
            trader.connect()
        trader._ctx = mock_ctx
        return trader, mock_ctx

    def test_places_limit_buy(self):
        trader, mock_ctx = self._connected_trader()
        trader.on_open("fat_finger", "HK.09638",
                       entry_price=36.07, stop_price=35.89, tp_price=36.79)
        trader._executor.shutdown(wait=True)

        mock_ctx.place_order.assert_called_once()
        _, kwargs = mock_ctx.place_order.call_args
        assert str(kwargs["trd_side"]).upper() in ("BUY", "TrdSide.BUY")
        # 36.07 rounds to nearest 0.05 tick → 36.05
        assert kwargs["price"] == pytest.approx(36.05)
        assert kwargs["qty"] == 100
        assert kwargs["code"] == "HK.09638"

    def test_order_type_is_normal_limit(self):
        trader, mock_ctx = self._connected_trader()
        trader.on_open("fat_finger", "HK.09638", 36.07, 35.89, 36.79)
        trader._executor.shutdown(wait=True)

        _, kwargs = mock_ctx.place_order.call_args
        assert str(kwargs.get("order_type", "")).upper() in ("NORMAL", "ORDERTYPEENUM.NORMAL")

    def test_stores_order_id_in_pending(self):
        trader, _ = self._connected_trader()
        trader.on_open("fat_finger", "HK.09638", 36.07, 35.89, 36.79)
        trader._executor.shutdown(wait=True)

        assert ("fat_finger", "HK.09638") in trader._pending_orders
        order_id, _, entry_price = trader._pending_orders[("fat_finger", "HK.09638")]
        assert order_id == 42
        assert entry_price == pytest.approx(36.07)

    def test_respects_qty_override(self):
        trader, mock_ctx = self._connected_trader()
        trader.on_open("fat_finger", "HK.09638", 36.07, 35.89, 36.79, qty=200)
        trader._executor.shutdown(wait=True)

        _, kwargs = mock_ctx.place_order.call_args
        assert kwargs["qty"] == 200

    def test_place_order_failure_does_not_raise(self):
        trader, mock_ctx = self._connected_trader(place_order_return=(-1, None))
        # Should not raise even when place_order fails
        trader.on_open("fat_finger", "HK.09638", 36.07, 35.89, 36.79)
        trader._executor.shutdown(wait=True)  # no exception


# ── on_close() ────────────────────────────────────────────────────────────────

class TestOnClose:

    def _trader_with_pending(self, order_id: int, status: str, dealt_qty: int = 100):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": order_id}]))
        mock_ctx.order_list_query.return_value = (0, _order_df(order_id, status, dealt_qty))
        mock_ctx.modify_order.return_value = (0, MagicMock())
        with patch("data.connectors.futu_simulate_trader.FUTU_AVAILABLE", True), \
             patch("data.connectors.futu_simulate_trader.OpenSecTradeContext",
                   return_value=mock_ctx):
            trader.connect()
        trader._ctx = mock_ctx
        trader._pending_orders[("fat_finger", "HK.09638")] = (order_id, 0, 36.05)
        return trader, mock_ctx

    def test_filled_all_places_limit_sell(self):
        trader, mock_ctx = self._trader_with_pending(42, "FILLED_ALL")
        trader.on_close("fat_finger", "HK.09638", exit_price=36.79, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        assert mock_ctx.place_order.call_count == 1
        _, kwargs = mock_ctx.place_order.call_args
        assert str(kwargs["trd_side"]).upper() in ("SELL", "TrdSide.SELL")
        # 36.79 rounds to nearest 0.05 tick → 36.80
        assert kwargs["price"] == pytest.approx(36.80)

    def test_waiting_cancels_no_sell(self):
        trader, mock_ctx = self._trader_with_pending(42, "WAITING", 0)
        trader.on_close("fat_finger", "HK.09638", exit_price=36.79, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        # cancel via modify_order, no sell
        mock_ctx.modify_order.assert_called_once()
        mock_ctx.place_order.assert_not_called()

    def test_partial_fill_cancels_then_sells_filled_qty(self):
        trader, mock_ctx = self._trader_with_pending(42, "FILLED_PART", 50)
        trader.on_close("fat_finger", "HK.09638", exit_price=36.79, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        mock_ctx.modify_order.assert_called_once()   # cancel
        mock_ctx.place_order.assert_called_once()    # sell only 50
        _, kwargs = mock_ctx.place_order.call_args
        assert kwargs["qty"] == 50

    def test_close_clears_pending_order(self):
        trader, _ = self._trader_with_pending(42, "FILLED_ALL")
        trader.on_close("fat_finger", "HK.09638", exit_price=36.79, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        assert ("fat_finger", "HK.09638") not in trader._pending_orders

    def test_close_without_matching_open_is_noop(self):
        trader = _make_trader()
        trader._connected = True
        trader._ctx = MagicMock()
        # No pending order for this key
        trader.on_close("fat_finger", "HK.99999", 1.0, "tp")
        trader._executor.shutdown(wait=True)

        trader._ctx.place_order.assert_not_called()
        trader._ctx.modify_order.assert_not_called()

    def test_cancel_uses_modify_order_cancel_op(self):
        trader, mock_ctx = self._trader_with_pending(42, "WAITING", 0)
        trader.on_close("fat_finger", "HK.09638", exit_price=35.89, exit_reason="stop")
        trader._executor.shutdown(wait=True)

        _, kwargs = mock_ctx.modify_order.call_args
        assert str(kwargs.get("modify_order_op", "")).upper() in ("CANCEL",
                                                                    "MODIFYORDEROP.CANCEL")


# ── get_deals() ───────────────────────────────────────────────────────────────

class TestGetDeals:

    def _trader_with_deals(self, df: pd.DataFrame):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.history_deal_list_query.return_value = (0, df)
        trader._connected = True
        trader._ctx = mock_ctx
        return trader, mock_ctx

    def test_returns_normalised_list(self):
        trader, _ = _trader_with_deals(_deal_df())
        deals = trader.get_deals()
        assert isinstance(deals, list)
        assert len(deals) == 1
        assert set(deals[0].keys()) == {
            "deal_id", "order_id", "code", "trd_side",
            "qty", "price", "create_time", "commission",
        }

    def test_filters_by_code(self):
        df = pd.concat([_deal_df("HK.09638"), _deal_df("HK.01757")], ignore_index=True)
        trader, _ = _trader_with_deals(df)
        deals = trader.get_deals(code="HK.09638")
        assert all(d["code"] == "HK.09638" for d in deals)
        assert len(deals) == 1

    def test_uses_simulate_env(self):
        trader, mock_ctx = _trader_with_deals(_deal_df())
        trader.get_deals()
        _, kwargs = mock_ctx.history_deal_list_query.call_args
        assert str(kwargs.get("trd_env", "")).upper() in ("SIMULATE", "TRDENV.SIMULATE")

    def test_returns_empty_list_on_error(self):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.history_deal_list_query.return_value = (-1, None)
        trader._connected = True
        trader._ctx = mock_ctx
        assert trader.get_deals() == []

    def test_returns_empty_list_when_not_connected(self):
        trader = _make_trader()
        assert trader.get_deals() == []


# ── _round_to_tick() ──────────────────────────────────────────────────────────

class TestRoundToTick:

    def _r(self, price, market="HK"):
        from data.connectors.futu_simulate_trader import FutuSimulateTrader
        return FutuSimulateTrader._round_to_tick(price, market)

    @pytest.mark.parametrize("price,expected", [
        # HK tick boundaries
        (0.100,  0.100),   # tick 0.001
        (0.1234, 0.123),   # tick 0.001 — rounds to 3 dp
        (0.249,  0.249),   # tick 0.001
        (0.250,  0.250),   # tick 0.005 boundary
        (0.252,  0.250),   # tick 0.005
        (0.499,  0.500),   # tick 0.005 → rounds up
        (0.500,  0.500),   # tick 0.01 boundary
        (1.234,  1.230),   # tick 0.01
        (9.999,  10.000),  # tick 0.01 → rounds up
        (10.01,  10.000),  # tick 0.02 → rounds down
        (10.03,  10.020),  # tick 0.02 (10.03/0.02=501.4999… → floor)
        (19.99,  19.980),  # tick 0.02 (19.99/0.02=999.4999… → floor)
        (20.00,  20.000),  # tick 0.05 boundary
        (36.07,  36.050),  # tick 0.05 → rounds down (the original bug)
        (38.0137, 38.000), # tick 0.05 → rounds down (from the log)
        (36.79,  36.800),  # tick 0.05 → rounds up
        (99.97,  99.950),  # tick 0.05 (99.97/0.05=1999.3999… → floor)
        (100.0,  100.000), # tick 0.1 boundary
        (199.95, 199.900), # tick 0.1 (199.95/0.1=1999.4999… → floor)
        (200.0,  200.000), # tick 0.2 boundary
        (499.9,  499.800), # tick 0.2 → rounds down
        (500.0,  500.000), # tick 0.5 boundary
        (999.75, 1000.000),# tick 0.5 → rounds up
        (1000.0, 1000.000),# tick 1.0 boundary
        (2000.0, 2000.000),# tick 2.0 boundary
        (2001.5, 2002.000),# tick 2.0 → rounds up
    ])
    def test_hk_tick_rounding(self, price, expected):
        assert self._r(price, "HK") == pytest.approx(expected)

    @pytest.mark.parametrize("price,expected", [
        (1.234, 1.23),
        (9.999, 10.00),
        (100.005, 100.00),  # 100.005/0.01=10000.4999… → floor
    ])
    def test_us_tick_rounding(self, price, expected):
        assert self._r(price, "US") == pytest.approx(expected)

    def test_market_extracted_from_code_prefix(self):
        """price passed to place_order must be tick-rounded based on code prefix."""
        from data.connectors.futu_simulate_trader import FutuSimulateTrader
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 1}]))
        trader._connected = True
        trader._ctx = mock_ctx

        trader._place_limit_order("HK.09638", "BUY", 38.0137, 100)

        _, kwargs = mock_ctx.place_order.call_args
        # 38.0137 with tick 0.05 → 38.00
        assert kwargs["price"] == pytest.approx(38.00)


# ── set_pnl_callback / FUTU P&L reporting ─────────────────────────────────────
#
# When deal subscription is INACTIVE (_use_deal_subscription=False, which is the
# default when mock_ctx.set_handler returns a non-zero MagicMock) the pnl
# callback fires immediately from on_close() using the paper exit price —
# preserving the original polling-based behaviour in tests.
#
# When deal subscription is ACTIVE (_use_deal_subscription=True, set by making
# mock_ctx.set_handler return RET_OK=0) the callback fires from _on_deal() with
# the actual fill price.  See TestTradeOrderHandler for those tests.

class TestFutuPnlCallback:

    def _trader_with_pending(self, order_id: int, status: str, dealt_qty: int = 100,
                             entry_price: float = 36.05):
        """
        Trader with deal subscription INACTIVE (mock_ctx.set_handler returns
        MagicMock, not RET_OK=0) → pnl fires in on_close() as fallback.
        """
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": order_id}]))
        mock_ctx.order_list_query.return_value = (0, _order_df(order_id, status, dealt_qty))
        mock_ctx.modify_order.return_value = (0, MagicMock())
        trader._connected = True
        trader._ctx = mock_ctx
        # Pre-populate pending with entry_price stored
        trader._pending_orders[("fat_finger", "HK.09638")] = (order_id, 0, entry_price)
        return trader, mock_ctx

    def test_fallback_callback_fired_on_filled_all(self):
        """Deal sub inactive → pnl fires immediately in on_close() (fallback path)."""
        trader, _ = self._trader_with_pending(42, "FILLED_ALL", 100, entry_price=36.05)
        received = []
        trader.set_pnl_callback(received.append)

        trader.on_close("fat_finger", "HK.09638", exit_price=36.80, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        assert len(received) == 1
        assert received[0] == pytest.approx((36.80 - 36.05) * 100)

    def test_fallback_callback_fired_on_partial_fill(self):
        """Deal sub inactive → pnl fires immediately for partial fill."""
        trader, _ = self._trader_with_pending(42, "FILLED_PART", 50, entry_price=36.05)
        received = []
        trader.set_pnl_callback(received.append)

        trader.on_close("fat_finger", "HK.09638", exit_price=36.80, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        assert len(received) == 1
        assert received[0] == pytest.approx((36.80 - 36.05) * 50)

    def test_callback_not_fired_on_cancel(self):
        """No FUTU fill → no P&L to report regardless of subscription state."""
        trader, _ = self._trader_with_pending(42, "WAITING", 0)
        received = []
        trader.set_pnl_callback(received.append)

        trader.on_close("fat_finger", "HK.09638", exit_price=35.89, exit_reason="stop")
        trader._executor.shutdown(wait=True)

        assert received == []

    def test_no_callback_set_does_not_raise(self):
        """on_close must not raise when no pnl callback is registered."""
        trader, _ = self._trader_with_pending(42, "FILLED_ALL", 100)
        # No set_pnl_callback call
        trader.on_close("fat_finger", "HK.09638", exit_price=36.80, exit_reason="tp")
        trader._executor.shutdown(wait=True)   # no exception

    def test_on_open_stores_entry_price(self):
        """entry_price must be persisted so on_close can compute FUTU P&L."""
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 99}]))
        trader._connected = True
        trader._ctx = mock_ctx

        trader.on_open("fat_finger", "HK.09638",
                       entry_price=36.05, stop_price=35.89, tp_price=36.80, qty=100)
        trader._executor.shutdown(wait=True)

        _, _, stored_entry = trader._pending_orders[("fat_finger", "HK.09638")]
        assert stored_entry == pytest.approx(36.05)


# ── _on_deal() / deal subscription path ───────────────────────────────────────

class TestTradeOrderHandler:
    """
    Test the push-based P&L path (_on_deal) that fires when order subscription
    is active.  We call _on_deal() directly to avoid needing real protobuf push.

    Uses TradeOrderHandlerBase (order status push) instead of TradeDealHandlerBase
    because deal push is REAL-only; order status push works in SIMULATE too.
    """

    def _trader_deal_sub_active(self, sell_order_id: int = 55,
                                buy_entry_price: float = 36.05):
        """Trader with deal subscription ACTIVE and a pre-registered sell order."""
        trader = _make_trader()
        trader._connected = True
        trader._use_deal_subscription = True
        trader._ctx = MagicMock()
        trader._sell_order_entries[sell_order_id] = (
            "fat_finger", "HK.09638", buy_entry_price
        )
        return trader

    def test_sell_deal_fires_pnl_callback_with_actual_price(self):
        trader = self._trader_deal_sub_active(sell_order_id=55, buy_entry_price=36.05)
        received = []
        trader.set_pnl_callback(received.append)

        trader._on_deal("SELL", "HK.09638", 55, price=36.80, qty=100)

        assert len(received) == 1
        assert received[0] == pytest.approx((36.80 - 36.05) * 100)

    def test_sell_deal_uses_actual_fill_price_not_paper_exit(self):
        """Actual fill price may differ from the limit price placed by on_close."""
        trader = self._trader_deal_sub_active(sell_order_id=55, buy_entry_price=36.05)
        received = []
        trader.set_pnl_callback(received.append)

        # Filled at 36.85 instead of the 36.80 limit price
        trader._on_deal("SELL", "HK.09638", 55, price=36.85, qty=100)

        assert received[0] == pytest.approx((36.85 - 36.05) * 100)

    def test_buy_deal_does_not_fire_callback(self):
        trader = _make_trader()
        trader._use_deal_subscription = True
        received = []
        trader.set_pnl_callback(received.append)

        trader._on_deal("BUY", "HK.09638", 42, price=36.05, qty=100)

        assert received == []

    def test_sell_deal_clears_sell_order_entry(self):
        trader = self._trader_deal_sub_active(sell_order_id=55)
        trader._on_deal("SELL", "HK.09638", 55, price=36.80, qty=100)
        assert 55 not in trader._sell_order_entries

    def test_sell_deal_unknown_order_id_is_noop(self):
        trader = _make_trader()
        trader._use_deal_subscription = True
        received = []
        trader.set_pnl_callback(received.append)

        trader._on_deal("SELL", "HK.09638", order_id=9999, price=36.80, qty=100)

        assert received == []

    def test_deal_sub_active_on_close_does_not_fire_pnl_immediately(self):
        """
        When deal sub is active, on_close must NOT fire pnl immediately.
        P&L is deferred until the actual SELL deal push arrives.
        """
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 55}]))
        mock_ctx.order_list_query.return_value = (0, _order_df(55, "FILLED_ALL", 100))
        mock_ctx.modify_order.return_value = (0, MagicMock())
        trader._connected = True
        trader._ctx = mock_ctx
        trader._use_deal_subscription = True   # ← active
        trader._pending_orders[("fat_finger", "HK.09638")] = (42, 0, 36.05)

        received = []
        trader.set_pnl_callback(received.append)
        trader.on_close("fat_finger", "HK.09638", exit_price=36.80, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        # pnl must NOT fire yet — waiting for deal push
        assert received == []

    def test_deal_sub_active_sell_entry_registered_after_on_close(self):
        """on_close stores the sell order_id in _sell_order_entries when sub active."""
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 55}]))
        mock_ctx.order_list_query.return_value = (0, _order_df(42, "FILLED_ALL", 100))
        mock_ctx.modify_order.return_value = (0, MagicMock())
        trader._connected = True
        trader._ctx = mock_ctx
        trader._use_deal_subscription = True
        trader._pending_orders[("fat_finger", "HK.09638")] = (42, 0, 36.05)

        trader.on_close("fat_finger", "HK.09638", exit_price=36.80, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        assert 55 in trader._sell_order_entries
        _, code, entry = trader._sell_order_entries[55]
        assert code == "HK.09638"
        assert entry == pytest.approx(36.05)

    def test_partial_fill_deal_sub_active(self):
        """Partial fill: sell is placed for filled_qty only; pnl deferred to deal."""
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 55}]))
        mock_ctx.order_list_query.return_value = (0, _order_df(42, "FILLED_PART", 50))
        mock_ctx.modify_order.return_value = (0, MagicMock())
        trader._connected = True
        trader._ctx = mock_ctx
        trader._use_deal_subscription = True
        trader._pending_orders[("fat_finger", "HK.09638")] = (42, 0, 36.05)

        received = []
        trader.set_pnl_callback(received.append)
        trader.on_close("fat_finger", "HK.09638", exit_price=36.80, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        assert received == []                          # deferred
        assert 55 in trader._sell_order_entries        # registered for deal

        # When deal arrives for 50 shares
        trader._on_deal("SELL", "HK.09638", 55, price=36.80, qty=50)
        assert received[0] == pytest.approx((36.80 - 36.05) * 50)


# ── register_orphan_position / orphan deal release ────────────────────────────

class TestOrphanDealRelease:

    def test_register_orphan_stores_position(self):
        trader = _make_trader()
        trader.register_orphan_position("HK.09638", cost_price=36.05, qty=100)
        assert "HK.09638" in trader._orphan_positions
        assert trader._orphan_positions["HK.09638"] == (36.05, 100)

    def test_sell_deal_for_orphan_fires_orphan_close_callback(self):
        trader = _make_trader()
        trader._use_deal_subscription = True
        trader.register_orphan_position("HK.09638", cost_price=36.05, qty=100)

        calls = []
        trader.set_orphan_close_callback(lambda code, price: calls.append((code, price)))

        trader._on_deal("SELL", "HK.09638", order_id=-1, price=36.80, qty=100)

        assert len(calls) == 1
        assert calls[0] == ("HK.09638", 36.80)

    def test_sell_deal_for_orphan_clears_orphan_entry(self):
        trader = _make_trader()
        trader.register_orphan_position("HK.09638", 36.05, 100)

        trader._on_deal("SELL", "HK.09638", order_id=-1, price=36.80, qty=100)

        assert "HK.09638" not in trader._orphan_positions

    def test_orphan_callback_not_fired_for_buy_deal(self):
        trader = _make_trader()
        trader.register_orphan_position("HK.09638", 36.05, 100)
        calls = []
        trader.set_orphan_close_callback(lambda c, p: calls.append((c, p)))

        trader._on_deal("BUY", "HK.09638", order_id=-1, price=36.05, qty=100)

        assert calls == []
        assert "HK.09638" in trader._orphan_positions  # not cleared

    def test_orphan_close_does_not_fire_pnl_callback(self):
        """Orphan P&L goes through release_futu_residual_close, not record_futu_pnl."""
        trader = _make_trader()
        trader.register_orphan_position("HK.09638", 36.05, 100)
        pnl_received = []
        trader.set_pnl_callback(pnl_received.append)

        trader._on_deal("SELL", "HK.09638", order_id=-1, price=36.80, qty=100)

        assert pnl_received == []

    def test_no_orphan_callback_set_does_not_raise(self):
        trader = _make_trader()
        trader.register_orphan_position("HK.09638", 36.05, 100)
        # no set_orphan_close_callback call
        trader._on_deal("SELL", "HK.09638", order_id=-1, price=36.80, qty=100)
        # must not raise


# ── get_positions() ───────────────────────────────────────────────────────────

def _positions_df(*rows) -> pd.DataFrame:
    """Helper: build a positions DataFrame from (code, qty, cost_price, market_val, pl_val) tuples."""
    return pd.DataFrame([
        {"code": r[0], "qty": r[1], "cost_price": r[2], "market_val": r[3], "pl_val": r[4]}
        for r in rows
    ])


class TestGetPositions:

    def _trader_with_positions(self, ret: int, df):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.position_list_query.return_value = (ret, df)
        trader._connected = True
        trader._ctx = mock_ctx
        return trader, mock_ctx

    def test_returns_positions_on_success(self):
        df = _positions_df(("HK.09638", 100, 36.05, 3680.0, 75.0))
        trader, _ = self._trader_with_positions(0, df)
        positions = trader.get_positions()
        assert len(positions) == 1
        p = positions[0]
        assert p["code"] == "HK.09638"
        assert p["qty"] == 100
        assert p["cost_price"] == pytest.approx(36.05)
        assert p["market_val"] == pytest.approx(3680.0)
        assert p["unrealized_pnl"] == pytest.approx(75.0)

    def test_uses_simulate_env(self):
        trader, mock_ctx = self._trader_with_positions(0, _positions_df(("HK.09638", 100, 36.05, 3680.0, 75.0)))
        trader.get_positions()
        _, kwargs = mock_ctx.position_list_query.call_args
        assert str(kwargs.get("trd_env", "")).upper() in ("SIMULATE", "TRDENV.SIMULATE")

    def test_excludes_zero_qty_rows(self):
        df = _positions_df(("HK.09638", 0, 36.05, 0.0, 0.0),
                           ("HK.01888", 200, 19.0, 3800.0, 20.0))
        trader, _ = self._trader_with_positions(0, df)
        positions = trader.get_positions()
        assert len(positions) == 1
        assert positions[0]["code"] == "HK.01888"

    def test_returns_multiple_positions(self):
        df = _positions_df(
            ("HK.09638", 100, 36.05, 3680.0, 75.0),
            ("HK.01888", 200, 19.0,  3800.0, 20.0),
        )
        trader, _ = self._trader_with_positions(0, df)
        assert len(trader.get_positions()) == 2

    def test_returns_empty_on_error_ret(self):
        trader, _ = self._trader_with_positions(-1, None)
        assert trader.get_positions() == []

    def test_returns_empty_when_df_is_empty(self):
        trader, _ = self._trader_with_positions(0, pd.DataFrame())
        assert trader.get_positions() == []


# ── on_open / on_close race condition (HK.01519 incident) ────────────────────
#
# Root cause: max_workers=2 lets _do_close (Thread 2) run while _do_place
# (Thread 1) is still blocked on the FUTU API call.  _pending_orders.pop()
# returned None → close returned silently → BUY order stuck in FUTU SIM.
#
# Fix: on_open pre-inserts a _NO_ORDER sentinel synchronously before submitting
# to the executor.  If on_close pops the sentinel, _do_place self-cancels after
# it lands.

class TestOpenCloseRace:

    def _connected_trader_with_gate(self):
        """
        Trader whose place_order blocks until place_gate.set() is called,
        allowing the test to control when _do_place finishes.
        """
        trader = _make_trader()
        mock_ctx = MagicMock()
        place_gate = threading.Event()

        def gated_place_order(**kwargs):
            place_gate.wait()
            return (0, pd.DataFrame([{"order_id": 77}]))

        mock_ctx.place_order.side_effect = gated_place_order
        mock_ctx.modify_order.return_value = (0, MagicMock())
        mock_ctx.order_list_query.return_value = (0, _order_df(77, "WAITING", 0))
        trader._connected = True
        trader._ctx = mock_ctx
        return trader, mock_ctx, place_gate

    def test_sentinel_inserted_synchronously_before_executor(self):
        """
        _pending_orders[key] must contain the _NO_ORDER sentinel immediately
        after on_open returns — before the executor thread calls place_order.
        """
        from data.connectors.futu_simulate_trader import _NO_ORDER
        trader, _, place_gate = self._connected_trader_with_gate()

        trader.on_open("fat_finger", "HK.01519",
                       entry_price=9.9197, stop_price=9.8702, tp_price=10.1175)

        # Executor is still blocked — sentinel must already be visible
        with trader._lock:
            entry = trader._pending_orders.get(("fat_finger", "HK.01519"))

        assert entry is not None, "sentinel must be pre-inserted before executor completes"
        order_id, _, ep = entry
        assert order_id == _NO_ORDER
        assert ep == pytest.approx(9.9197)

        place_gate.set()
        trader._executor.shutdown(wait=True)

    def test_sentinel_replaced_by_real_order_id_after_place(self):
        """
        After _do_place completes normally, the sentinel must be replaced by the
        real order_id so on_close can find and cancel it.
        """
        from data.connectors.futu_simulate_trader import _NO_ORDER
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 42}]))
        trader._connected = True
        trader._ctx = mock_ctx

        trader.on_open("fat_finger", "HK.01519",
                       entry_price=9.9197, stop_price=9.8702, tp_price=10.1175)
        trader._executor.shutdown(wait=True)

        order_id, _, ep = trader._pending_orders[("fat_finger", "HK.01519")]
        assert order_id == 42, "real order_id must replace sentinel after _do_place"
        assert order_id != _NO_ORDER
        assert ep == pytest.approx(9.9197)

    def test_close_wins_race_do_place_self_cancels(self):
        """
        Reproduce the HK.01519 incident: on_close fires while _do_place is
        still blocked in the FUTU API call.

        _do_close pops the _NO_ORDER sentinel and returns early.
        _do_place, upon landing, finds the key gone and must self-cancel
        the newly placed order.
        """
        import time
        trader, mock_ctx, place_gate = self._connected_trader_with_gate()

        # 1. on_open: sentinel inserted, _do_place blocked at gate
        trader.on_open("fat_finger", "HK.01519",
                       entry_price=9.9197, stop_price=9.8702, tp_price=10.1175)

        # 2. on_close fires before place_order returns (close wins the race)
        trader.on_close("fat_finger", "HK.01519",
                        exit_price=10.1175, exit_reason="tp")

        # _do_close has no blocking I/O in the sentinel path — brief wait is enough
        time.sleep(0.05)

        # Key must be gone: _do_close popped the sentinel
        with trader._lock:
            assert ("fat_finger", "HK.01519") not in trader._pending_orders, \
                "_do_close must pop the sentinel even when order_id is not yet known"

        # 3. Release gate: _do_place lands, key is gone → self-cancel
        place_gate.set()
        trader._executor.shutdown(wait=True)

        # _do_place must have cancelled the order via modify_order
        mock_ctx.modify_order.assert_called_once()
        _, kwargs = mock_ctx.modify_order.call_args
        assert str(kwargs.get("modify_order_op", "")).upper() in (
            "CANCEL", "MODIFYORDEROP.CANCEL"
        )

    def test_close_wins_race_no_sell_placed(self):
        """
        When close wins the race (sentinel path), no SELL order must be placed —
        the BUY hadn't filled because it was cancelled immediately after landing.
        """
        import time
        trader, mock_ctx, place_gate = self._connected_trader_with_gate()

        trader.on_open("fat_finger", "HK.01519",
                       entry_price=9.9197, stop_price=9.8702, tp_price=10.1175)
        trader.on_close("fat_finger", "HK.01519",
                        exit_price=10.1175, exit_reason="tp")

        time.sleep(0.05)
        place_gate.set()
        trader._executor.shutdown(wait=True)

        # place_order was called once (the BUY); no second call for SELL
        assert mock_ctx.place_order.call_count == 1
        _, kwargs = mock_ctx.place_order.call_args
        assert str(kwargs["trd_side"]).upper() in ("BUY", "TrdSide.BUY")

    def test_open_wins_race_normal_cancel_unaffected(self):
        """
        When close arrives after _do_place has stored the real order_id (open
        wins the race), the normal WAITING→cancel flow must work exactly as
        before the fix.
        """
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.place_order.return_value = (0, pd.DataFrame([{"order_id": 88}]))
        mock_ctx.order_list_query.return_value = (0, _order_df(88, "WAITING", 0))
        mock_ctx.modify_order.return_value = (0, MagicMock())
        trader._connected = True
        trader._ctx = mock_ctx

        # Open then drain executor: guarantees real order_id is stored
        trader.on_open("fat_finger", "HK.01519",
                       entry_price=9.9197, stop_price=9.8702, tp_price=10.1175)
        trader._executor.shutdown(wait=True)

        # Re-create executor (simulates close arriving after open is done)
        from concurrent.futures import ThreadPoolExecutor
        trader._executor = ThreadPoolExecutor(max_workers=2,
                                              thread_name_prefix="sim_trader")

        trader.on_close("fat_finger", "HK.01519",
                        exit_price=10.1175, exit_reason="tp")
        trader._executor.shutdown(wait=True)

        # Normal cancel path: modify_order called once, no extra sell order
        mock_ctx.modify_order.assert_called_once()
        assert ("fat_finger", "HK.01519") not in trader._pending_orders

    def test_returns_empty_when_not_connected(self):
        trader = _make_trader()
        assert trader.get_positions() == []

    def test_returns_empty_on_exception(self):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.position_list_query.side_effect = RuntimeError("timeout")
        trader._connected = True
        trader._ctx = mock_ctx
        assert trader.get_positions() == []


# ── get_cash_balance() ────────────────────────────────────────────────────────

class TestGetCashBalance:

    def _trader_with_accinfo(self, ret: int, df):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.accinfo_query.return_value = (ret, df)
        trader._connected = True
        trader._ctx = mock_ctx
        return trader, mock_ctx

    def _accinfo_df(self, total_assets: float, cash: float = 0.0) -> pd.DataFrame:
        return pd.DataFrame([{"total_assets": total_assets, "cash": cash}])

    def test_returns_ok_on_success(self):
        """Returns a non-None float when FUTU responds with RET_OK."""
        trader, _ = self._trader_with_accinfo(0, self._accinfo_df(total_assets=996901.73, cash=274661.73))
        assert trader.get_cash_balance() is not None

    def test_uses_simulate_env(self):
        trader, mock_ctx = self._trader_with_accinfo(0, self._accinfo_df(500000.0))
        trader.get_cash_balance()
        _, kwargs = mock_ctx.accinfo_query.call_args
        assert str(kwargs.get("trd_env", "")).upper() in ("SIMULATE", "TRDENV.SIMULATE")

    def test_returns_none_when_not_connected(self):
        trader = _make_trader()
        trader._connected = False
        assert trader.get_cash_balance() is None

    def test_returns_none_when_ctx_is_none(self):
        trader = _make_trader()
        trader._connected = True
        trader._ctx = None
        assert trader.get_cash_balance() is None

    def test_returns_none_on_error_ret(self):
        trader, _ = self._trader_with_accinfo(-1, None)
        assert trader.get_cash_balance() is None

    def test_returns_none_when_df_is_none(self):
        trader, _ = self._trader_with_accinfo(0, None)
        assert trader.get_cash_balance() is None

    def test_returns_none_when_df_is_empty(self):
        trader, _ = self._trader_with_accinfo(0, pd.DataFrame())
        assert trader.get_cash_balance() is None

    def test_returns_none_when_total_assets_is_zero(self):
        trader, _ = self._trader_with_accinfo(0, self._accinfo_df(total_assets=0.0, cash=0.0))
        assert trader.get_cash_balance() is None

    def test_returns_none_on_exception(self):
        trader = _make_trader()
        mock_ctx = MagicMock()
        mock_ctx.accinfo_query.side_effect = RuntimeError("network error")
        trader._connected = True
        trader._ctx = mock_ctx
        assert trader.get_cash_balance() is None  # must not raise


# ── Policy: no TrdEnv.REAL / unlock_trade in this file ───────────────────────

class TestNoRealTradingSymbols:

    def test_simulator_file_never_uses_trd_env_real(self):
        import pathlib
        src = pathlib.Path(
            "data/connectors/futu_simulate_trader.py"
        ).read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), 1):
            if line.strip().startswith("#"):
                continue
            assert "TrdEnv.REAL" not in line, (
                f"TrdEnv.REAL found at line {lineno}: {line.strip()}"
            )

    def test_simulator_file_never_calls_unlock_trade(self):
        import pathlib
        src = pathlib.Path(
            "data/connectors/futu_simulate_trader.py"
        ).read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), 1):
            if line.strip().startswith("#"):
                continue
            assert "unlock_trade" not in line, (
                f"unlock_trade found at line {lineno}: {line.strip()}"
            )


# ── Thread safety ─────────────────────────────────────────────────────────────

class TestThreadSafety:

    def test_concurrent_on_open_calls_no_corruption(self):
        """10 threads calling on_open simultaneously must not corrupt _pending_orders."""
        trader = _make_trader()
        mock_ctx = MagicMock()

        call_count = [0]
        lock = threading.Lock()

        def _place(**kwargs):
            with lock:
                call_count[0] += 1
                oid = call_count[0]
            return (0, pd.DataFrame([{"order_id": oid}]))

        mock_ctx.place_order.side_effect = _place
        trader._connected = True
        trader._ctx = mock_ctx

        codes = [f"HK.{i:05d}" for i in range(10)]
        threads = [
            threading.Thread(
                target=trader.on_open,
                args=("strat", code, 1.0, 0.9, 1.1),
            )
            for code in codes
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        trader._executor.shutdown(wait=True)

        # All 10 pending orders must be present and distinct
        assert len(trader._pending_orders) == 10
        order_ids = [v[0] for v in trader._pending_orders.values()]
        assert len(set(order_ids)) == 10, "duplicate order_ids — race condition"


def _trader_with_deals(df):
    trader = _make_trader()
    mock_ctx = MagicMock()
    mock_ctx.history_deal_list_query.return_value = (0, df)
    trader._connected = True
    trader._ctx = mock_ctx
    return trader, mock_ctx
