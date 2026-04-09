"""
FUTU Simulate Trader
====================
Sends paper-engine signals as SIMULATE limit orders to FUTU OpenD so fills can
be verified in the FUTU app's deal history.

Lives in data/connectors/ (NOT paper_trading/) — this is the only place in the
codebase permitted to import OpenSecTradeContext, place_order, modify_order, etc.

Integration
-----------
The paper trading engine calls two plain callables (on_open, on_close) that are
registered via engine.set_trade_hooks().  No trade symbols are imported inside
paper_trading/ — the engine stores them as Callable and fires them blindly.

Usage
-----
    from data.connectors.futu_simulate_trader import FutuSimulateTrader

    trader = FutuSimulateTrader(host="127.0.0.1", port=12321, default_qty=100)
    trader.connect()

    session = PaperTradingSession(...)
    session.add(FatFingerStrategy())
    session.set_trader(trader)   # registers on_open / on_close hooks
    session.run()

    # After session:
    deals = trader.get_deals()   # compare vs paper_trading/logs/trades.csv

FUTU API notes
--------------
- cancel uses modify_order(ModifyOrderOp.CANCEL, ...)  — no cancel_order method.
- place_order default trd_env is 'REAL'; always pass trd_env=TrdEnv.SIMULATE.
- history_deal_list_query is limited to 90 days of history.
- lot size varies per HK stock; default_qty=100 works for most.  Override via
  signal metadata["qty"] if the strategy knows the correct board lot.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future
from datetime import datetime
from typing import Dict, List, Optional, Tuple

try:
    from futu import (  # type: ignore
        OpenSecTradeContext,
        TrdEnv, TrdMarket, TrdSide,
        OrderType, OrderStatus, ModifyOrderOp,
        TradeDealHandlerBase,
        TradeOrderHandlerBase,
        RET_OK, RET_ERROR,
        SysConfig,
    )
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

    class OpenSecTradeContext:  # type: ignore
        def __init__(self, *a, **kw): ...
        def close(self): ...
        def set_handler(self, *a, **kw): return RET_ERROR
        def place_order(self, *a, **kw): return (RET_ERROR, None)
        def modify_order(self, *a, **kw): return (RET_ERROR, None)
        def order_list_query(self, *a, **kw): return (RET_ERROR, None)
        def history_deal_list_query(self, *a, **kw): return (RET_ERROR, None)
        def history_order_list_query(self, *a, **kw): return (RET_ERROR, None)
        def get_acc_list(self): return (RET_ERROR, None)

    class TrdEnv:  # type: ignore
        SIMULATE = "SIMULATE"
        REAL = "REAL"

    class TrdMarket:  # type: ignore
        HK = "HK"
        US = "US"
        CN = "CN"

    class TrdSide:  # type: ignore
        BUY = "BUY"
        SELL = "SELL"

    class OrderType:  # type: ignore
        NORMAL = "NORMAL"
        MARKET = "MARKET"

    class OrderStatus:  # type: ignore
        FILLED_ALL = "FILLED_ALL"

    class ModifyOrderOp:  # type: ignore
        CANCEL = "CANCEL"

    class TradeDealHandlerBase:  # type: ignore
        def on_recv_rsp(self, rsp_pb): ...

    class TradeOrderHandlerBase:  # type: ignore
        def on_recv_rsp(self, rsp_pb): ...

    class SysConfig:  # type: ignore
        @staticmethod
        def enable_proto_encrypt(e: bool): ...
        @staticmethod
        def set_init_rsa_file(p: str): ...

    RET_OK = 0      # type: ignore
    RET_ERROR = -1  # type: ignore

logger = logging.getLogger("pt.sim_trader")

_NO_ORDER     = -1          # sentinel: order not placed / already cancelled
_STATUS_RETRY = 3           # retries when querying order status
_STATUS_SLEEP = 0.25        # seconds between retries

# (strategy_name, stock_code) → (order_id, filled_qty, entry_price)
_OrderKey   = Tuple[str, str]
_OrderValue = Tuple[int, int, float]

# sell_order_id → (strategy_name, stock_code, buy_entry_price)
_SellEntryValue = Tuple[str, str, float]


class _TradeDealHandler(TradeDealHandlerBase):
    """
    FUTU push handler for deal (fill) events — REAL trading only.

    FUTU only delivers deal push notifications for live (REAL) accounts.
    Registered alongside _TradeOrderHandler so that real-money fills update
    pnl_futu via actual deal prices rather than the order average price.
    """

    def __init__(self, trader: "FutuSimulateTrader") -> None:
        super().__init__()
        self._trader = trader

    def on_recv_rsp(self, rsp_pb) -> None:  # type: ignore[override]
        ret, data = super().on_recv_rsp(rsp_pb)
        if ret != RET_OK or data is None or data.empty:
            return
        row      = data.iloc[0]
        side     = str(row.get("trd_side",  ""))
        code     = str(row.get("code",      ""))
        order_id = int(row.get("order_id",  _NO_ORDER))
        price    = float(row.get("price",   0.0))
        qty      = int(row.get("qty",       0))
        self._trader._on_deal(side, code, order_id, price, qty)


class _TradeOrderHandler(TradeOrderHandlerBase):
    """
    FUTU push handler for order status change events — SIMULATE and REAL.

    Registered on OpenSecTradeContext in FutuSimulateTrader.connect().  Fires
    on every order status transition; when a SELL order reaches FILLED_ALL it
    calls trader._on_deal() so pnl_futu is driven by the actual average fill
    price (dealt_avg_price).

    Using TradeOrderHandlerBase instead of TradeDealHandlerBase because deal
    push (TradeDealHandlerBase) only fires for live (REAL) trading — it is not
    delivered in SIMULATE mode.  Order status push works for both environments.
    """

    def __init__(self, trader: "FutuSimulateTrader") -> None:
        super().__init__()
        self._trader = trader

    def on_recv_rsp(self, rsp_pb) -> None:  # type: ignore[override]
        ret, data = super().on_recv_rsp(rsp_pb)
        if ret != RET_OK or data is None or data.empty:
            return
        row = data.iloc[0]
        if str(row.get("order_status", "")) != "FILLED_ALL":
            return
        side     = str(row.get("trd_side",         ""))
        code     = str(row.get("code",             ""))
        order_id = int(row.get("order_id",         _NO_ORDER))
        price    = float(row.get("dealt_avg_price", 0.0))
        qty      = int(row.get("dealt_qty",         0))
        self._trader._on_deal(side, code, order_id, price, qty)


class FutuSimulateTrader:
    """
    Sends SIMULATE limit orders to FUTU when the paper engine fires signals.

    Thread safety
    -------------
    on_open / on_close are called from the FUTU SDK callback thread.
    All mutable state is protected by self._lock.
    Blocking FUTU SDK calls run in a ThreadPoolExecutor so the callback
    thread is never blocked waiting for a network round-trip.
    """

    def __init__(
        self,
        host:        str = "127.0.0.1",
        port:        int = 12321,
        rsa_file:    str = "",
        default_qty: int = 100,
        trd_market:  str = "HK",    # "HK" | "US" | "CN"
        acc_id:      int = 0,        # 0 = first simulate account
    ) -> None:
        self._host        = host
        self._port        = port
        self._rsa_file    = rsa_file
        self._default_qty = default_qty
        self._trd_market  = getattr(TrdMarket, trd_market, TrdMarket.HK)
        self._acc_id      = acc_id

        self._ctx:                    Optional[OpenSecTradeContext]           = None
        self._executor:               ThreadPoolExecutor                      = ThreadPoolExecutor(
                                          max_workers=2, thread_name_prefix="sim_trader")
        self._lock:                   threading.Lock                          = threading.Lock()
        self._pending_orders:         Dict[_OrderKey, _OrderValue]            = {}
        # sell_order_id → (strategy, code, buy_entry_price) — populated in on_close()
        # when deal subscription is active; cleared when deal fires.
        self._sell_order_entries:     Dict[int, _SellEntryValue]              = {}
        # code → (cost_price, qty) for FUTU positions not tracked by paper engine
        self._orphan_positions:       Dict[str, Tuple[float, int]]            = {}
        self._session_date:           str                                      = datetime.now().strftime("%Y-%m-%d")
        self._connected:              bool                                     = False
        self._use_deal_subscription:  bool                                     = False
        self._on_futu_pnl:            Optional[Callable[[float], None]]       = None
        # Called with (code, sell_price) when a SELL deal fires for an orphaned position.
        self._on_orphan_close:        Optional[Callable[[str, float], None]]  = None

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        """
        Open OpenSecTradeContext(trd_env=TrdEnv.SIMULATE).
        Must be called before the paper trading session starts.
        Returns True on success.
        """
        if not FUTU_AVAILABLE:
            logger.warning("futu package not installed — FutuSimulateTrader in mock mode.")
            self._connected = True   # allow dry-run usage
            return True

        if self._rsa_file:
            SysConfig.enable_proto_encrypt(True)
            SysConfig.set_init_rsa_file(self._rsa_file)
            logger.info("Simulate trader: RSA encryption enabled (%s)", self._rsa_file)

        try:
            self._ctx = OpenSecTradeContext(
                host=self._host,
                port=self._port,
                filter_trdmarket=self._trd_market,
            )
            # Register both push handlers so pnl_futu is driven by actual fills
            # in both SIMULATE and REAL environments:
            #   _TradeOrderHandler  — order status push (SIMULATE + REAL)
            #   _TradeDealHandler   — deal push (REAL only; no-op in SIMULATE)
            # FUTU SDK accepts one handler per base type, so both can coexist.
            ret_order = self._ctx.set_handler(_TradeOrderHandler(self))
            ret_deal  = self._ctx.set_handler(_TradeDealHandler(self))
            if ret_order == RET_OK or ret_deal == RET_OK:
                self._use_deal_subscription = True
                logger.info(
                    "Trade push handlers registered — "
                    "TradeOrderHandler=%s  TradeDealHandler=%s  "
                    "pnl_futu driven by fill push.",
                    "OK" if ret_order == RET_OK else "FAIL",
                    "OK" if ret_deal  == RET_OK else "FAIL",
                )
            else:
                logger.warning(
                    "Both push handler registrations failed "
                    "(order=%s deal=%s) — falling back to polling-based pnl_futu.",
                    ret_order, ret_deal,
                )
            self._connected = True
            logger.info(
                "FutuSimulateTrader connected (SIMULATE) at %s:%s  acc_id=%s",
                self._host, self._port, self._acc_id or "auto",
            )
            return True
        except Exception as exc:
            logger.error("FutuSimulateTrader failed to connect: %s", exc)
            return False

    def close(self) -> None:
        """Close the trade context and thread pool. Call after session teardown."""
        self._executor.shutdown(wait=False)
        if self._ctx:
            try:
                self._ctx.close()
            except Exception:
                pass
            self._ctx = None
        self._connected = False
        logger.info("FutuSimulateTrader closed.")

    def set_pnl_callback(self, cb: Callable[[float], None]) -> None:
        """
        Register a callback that receives the FUTU-confirmed P&L for each
        completed round-trip (BUY filled + SELL deal push received).

        Signature: cb(pnl: float)

        When deal subscription is active (FUTU connected) the callback fires
        from _on_deal() with the actual fill price.  When deal subscription is
        inactive (no FUTU / mock mode) it fires immediately in on_close() using
        the paper exit price as a fallback estimate.

        Intended use: wire to CapitalManager.record_futu_pnl so the capital
        manager tracks both paper P&L and FUTU-confirmed P&L separately.
        """
        self._on_futu_pnl = cb

    def set_orphan_close_callback(self, cb: Callable[[str, float], None]) -> None:
        """
        Register a callback invoked when a SELL deal fires for a position that
        was registered as orphaned (via register_orphan_position).

        Signature: cb(code: str, sell_price: float)

        Intended use: wire to CapitalManager.release_futu_residual_close so
        orphaned capital is released and pnl_futu updated automatically when
        the corresponding FUTU sell deal is confirmed.
        """
        self._on_orphan_close = cb

    def register_orphan_position(
        self, code: str, cost_price: float, qty: int
    ) -> None:
        """
        Register a FUTU position as orphaned so the deal handler can release
        its reserved capital automatically when a matching SELL deal arrives.

        Called from PaperTradingSession._reconcile_futu_capital() for each
        position that exists in FUTU but has no matching paper position.
        """
        with self._lock:
            self._orphan_positions[code] = (cost_price, qty)
        logger.debug(
            "Orphan registered: %s  cost=%.4f  qty=%d", code, cost_price, qty
        )

    # ── Hook callables (passed to engine.set_trade_hooks) ─────────────────────

    def on_open(
        self,
        strategy_name: str,
        code:          str,
        entry_price:   float,
        stop_price:    float,
        tp_price:      float,
        qty:           Optional[int] = None,
    ) -> None:
        """
        Called by the engine when a virtual position is opened.
        Submits a LIMIT BUY at entry_price to FUTU SIMULATE asynchronously.
        The returned order_id is stored so on_close can cancel or sell it.
        """
        if not self._connected or self._ctx is None:
            return

        order_qty = qty or self._default_qty
        key: _OrderKey = (strategy_name, code)

        # Pre-insert a sentinel so on_close always finds this key even if the
        # FUTU API call in _do_place hasn't returned yet (race: max_workers=2).
        with self._lock:
            self._pending_orders[key] = (_NO_ORDER, 0, entry_price)

        def _do_place() -> None:
            order_id = self._place_limit_order(
                code=code,
                side=TrdSide.BUY,
                price=entry_price,
                qty=order_qty,
            )
            with self._lock:
                if key in self._pending_orders:
                    # Normal path: on_close hasn't run yet — store real order_id.
                    self._pending_orders[key] = (order_id, 0, entry_price)
                    cancel_needed = False
                else:
                    # on_close already popped the sentinel; close won the race.
                    cancel_needed = (order_id != _NO_ORDER)
            if cancel_needed:
                self._cancel_order(order_id)
                logger.info(
                    "SIM CANCEL (late) [%s] %s  order_id=%d  reason=close_won_race",
                    strategy_name, code, order_id,
                )
                return
            if order_id != _NO_ORDER:
                logger.info(
                    "SIM BUY  [%s] %s  qty=%d  px=%.4f  order_id=%d",
                    strategy_name, code, order_qty, entry_price, order_id,
                )
            else:
                logger.warning("SIM BUY  [%s] %s — place_order failed.", strategy_name, code)

        self._executor.submit(_do_place)

    def on_close(
        self,
        strategy_name: str,
        code:          str,
        exit_price:    float,
        exit_reason:   str,
    ) -> None:
        """
        Called by the engine when a virtual position is closed.

        Decision tree:
          FILLED_ALL  → place LIMIT SELL at exit_price for full qty
          FILLED_PART → cancel remainder, place LIMIT SELL for filled_qty only
          WAITING / SUBMITTING / DISABLED → cancel; skip sell (never filled)
          unknown / _NO_ORDER → skip silently
        """
        if not self._connected or self._ctx is None:
            return

        key: _OrderKey = (strategy_name, code)

        def _do_close() -> None:
            with self._lock:
                entry = self._pending_orders.pop(key, None)
            if entry is None:
                return

            order_id, _, entry_price = entry
            if order_id == _NO_ORDER:
                # on_open's sentinel was popped; _do_place will self-cancel when it lands.
                logger.info(
                    "SIM CANCEL (sentinel) [%s] %s  reason=%s — waiting for _do_place to self-cancel",
                    strategy_name, code, exit_reason,
                )
                return

            status, filled_qty = self._query_order_status(order_id)

            # stop-loss and force-close exits use market orders to guarantee fill;
            # tp and time_stop use limit orders to capture the target price.
            use_market = exit_reason in ("stop", "loss_cap", "eod_force", "force_close")

            if status in ("FILLED_ALL",):
                qty = filled_qty
                if use_market:
                    logger.info(
                        "SIM SELL(MKT) [%s] %s  qty=%d  reason=%s",
                        strategy_name, code, qty, exit_reason,
                    )
                    sell_id = self._place_market_order(code=code, side=TrdSide.SELL,
                                                       qty=qty)
                else:
                    logger.info(
                        "SIM SELL [%s] %s  qty=%d  px=%.4f  reason=%s",
                        strategy_name, code, qty, exit_price, exit_reason,
                    )
                    sell_id = self._place_limit_order(code=code, side=TrdSide.SELL,
                                                      price=exit_price, qty=qty)
                self._register_sell_entry(sell_id, strategy_name, code,
                                          entry_price, qty, exit_price)

            elif status in ("FILLED_PART",) and filled_qty > 0:
                logger.info(
                    "SIM CANCEL+SELL [%s] %s  partial filled=%d  reason=%s",
                    strategy_name, code, filled_qty, exit_reason,
                )
                self._cancel_order(order_id)
                if use_market:
                    sell_id = self._place_market_order(code=code, side=TrdSide.SELL,
                                                       qty=filled_qty)
                else:
                    sell_id = self._place_limit_order(code=code, side=TrdSide.SELL,
                                                      price=exit_price, qty=filled_qty)
                self._register_sell_entry(sell_id, strategy_name, code,
                                          entry_price, filled_qty, exit_price)

            else:
                # WAITING / SUBMITTING / CANCELLED_ALL / unknown → just cancel
                if status not in ("CANCELLED_ALL", "DELETED", None):
                    self._cancel_order(order_id)
                logger.info(
                    "SIM CANCEL [%s] %s  status=%s  reason=%s",
                    strategy_name, code, status, exit_reason,
                )

        self._executor.submit(_do_close)

    # ── Query ─────────────────────────────────────────────────────────────────

    def get_cash_balance(self) -> Optional[float]:
        """
        Query the SIMULATE account's available cash via accinfo_query.

        Returns ``cash`` (not total_assets) so the capital manager is sized
        against what FUTU can actually fill.  Using total_assets causes every
        place_order to fail with 账户购买力不足 when simulate holdings exist.
        Returns None if the query fails or FUTU is unavailable.
        """
        if not self._connected or self._ctx is None:
            return None
        try:
            ret, df = self._ctx.accinfo_query(
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
            if ret == RET_OK and df is not None and not df.empty:
                row = df.iloc[0]
                total_assets = float(row.get("total_assets", 0.0))
                cash = float(row.get("cash", 0.0))
                logger.info(
                    "FUTU SIMULATE account balance: total_assets=%.2f  cash=%.2f",
                    total_assets, cash,
                )
                return cash if cash > 0 else None
        except Exception as exc:
            logger.warning("get_cash_balance failed: %s", exc)
        return None

    def get_positions(self) -> List[Dict]:
        """
        Query open positions in the SIMULATE account via position_list_query.

        Returns a list of dicts with keys:
          code, qty, cost_price, market_val, unrealized_pnl

        Used at startup to reconcile FUTU's reserved capital with the paper
        engine's restored positions.  Returns [] if unavailable.
        """
        if not self._connected or self._ctx is None:
            return []
        try:
            ret, df = self._ctx.position_list_query(
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
            if ret == RET_OK and df is not None and not df.empty:
                result = []
                for _, row in df.iterrows():
                    qty = int(row.get("qty", 0))
                    if qty <= 0:
                        continue
                    result.append({
                        "code":           str(row.get("code", "")),
                        "qty":            qty,
                        "cost_price":     float(row.get("cost_price", 0.0)),
                        "market_val":     float(row.get("market_val",  0.0)),
                        "unrealized_pnl": float(row.get("pl_val",      0.0)),
                    })
                return result
        except Exception as exc:
            logger.warning("get_positions failed: %s", exc)
        return []

    def get_deals(
        self,
        date: Optional[str] = None,
        code: Optional[str] = None,
    ) -> List[Dict]:
        """
        Retrieve SIMULATE deal history for comparison against paper trades.

        Parameters
        ----------
        date : "YYYY-MM-DD", defaults to today's session date
        code : optional stock code filter (e.g. "HK.09638")

        Returns
        -------
        List of dicts with keys:
          deal_id, order_id, code, trd_side, qty, price, create_time, commission
        """
        if not self._connected or self._ctx is None:
            return []

        date = date or self._session_date
        try:
            ret, df = self._ctx.history_deal_list_query(
                start=date,
                end=date,
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
        except Exception as exc:
            logger.error("get_deals failed: %s", exc)
            return []

        if ret != RET_OK or df is None or df.empty:
            return []

        rows = df.to_dict("records")
        if code:
            rows = [r for r in rows if str(r.get("code", "")) == code]

        # Normalise to a stable schema
        result = []
        for r in rows:
            result.append({
                "deal_id":     r.get("deal_id",    ""),
                "order_id":    r.get("order_id",   ""),
                "code":        r.get("code",        ""),
                "trd_side":    r.get("trd_side",    ""),
                "qty":         r.get("qty",          0),
                "price":       r.get("price",        0.0),
                "create_time": r.get("create_time", ""),
                "commission":  r.get("commission",   0.0),
            })
        return result

    def get_reconciled_pnl(
        self,
        date: Optional[str] = None,
    ) -> Tuple[float, List[Dict]]:
        """
        Compute realized P&L from FUTU order history for the given session date.

        Queries all FILLED_ALL orders via history_order_list_query, then
        FIFO-matches each SELL order against prior BUY orders for the same
        code.  This produces a ground-truth P&L figure independent of the
        push-based pnl_futu tracked by CapitalManager.

        Parameters
        ----------
        date : "YYYY-MM-DD", defaults to today's session date

        Returns
        -------
        (pnl_reconciled, details)
          pnl_reconciled — total realized P&L from matched round-trips
          details        — list of dicts: {code, buy_price, sell_price, qty, pnl}
        """
        if not self._connected or self._ctx is None:
            return 0.0, []

        date = date or self._session_date
        start = f"{date} 00:00:00"
        end   = f"{date} 23:59:59"

        try:
            ret, df = self._ctx.history_order_list_query(
                status_filter_list=[OrderStatus.FILLED_ALL],
                start=start,
                end=end,
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
        except Exception as exc:
            logger.warning("get_reconciled_pnl: history_order_list_query failed: %s", exc)
            return 0.0, []

        if ret != RET_OK or df is None or df.empty:
            logger.debug("get_reconciled_pnl: no filled orders found for %s", date)
            return 0.0, []

        # Sort chronologically so FIFO matching is correct.
        df = df.sort_values("create_time", ascending=True)

        # Build per-code BUY queue: code → [(avg_price, qty), ...]
        buy_queues: Dict[str, List[Tuple[float, float]]] = {}
        # Collect SELL orders for matching.
        sell_orders: List[Tuple[str, float, float]] = []  # (code, avg_price, qty)

        for _, row in df.iterrows():
            code  = str(row.get("code",            ""))
            qty   = float(row.get("dealt_qty",      0.0))
            price = float(row.get("dealt_avg_price", 0.0))
            side  = str(row.get("trd_side",         ""))
            if qty <= 0 or price <= 0 or not code:
                continue
            if "BUY" in side.upper():
                buy_queues.setdefault(code, []).append((price, qty))
            elif "SELL" in side.upper():
                sell_orders.append((code, price, qty))

        # FIFO match each SELL against earlier BUYs for the same code.
        total_pnl = 0.0
        details: List[Dict] = []
        for code, sell_price, sell_qty in sell_orders:
            queue = buy_queues.get(code, [])
            remaining = sell_qty
            idx = 0
            while remaining > 0 and idx < len(queue):
                buy_price, buy_qty = queue[idx]
                matched = min(remaining, buy_qty)
                pnl = (sell_price - buy_price) * matched
                total_pnl += pnl
                details.append({
                    "code":       code,
                    "buy_price":  buy_price,
                    "sell_price": sell_price,
                    "qty":        matched,
                    "pnl":        pnl,
                })
                remaining -= matched
                queue[idx] = (buy_price, buy_qty - matched)
                if queue[idx][1] <= 0:
                    idx += 1

        logger.info(
            "RECONCILE pnl  date=%s  matched_pairs=%d  pnl_reconciled=%+.0f",
            date, len(details), total_pnl,
        )
        return total_pnl, details

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _round_to_tick(price: float, market: str = "HK") -> float:
        """
        Round price to the exchange minimum tick size.

        HK tick table (HKEX rules):
          < 0.25    → 0.001
          < 0.5     → 0.005
          < 10      → 0.01
          < 20      → 0.02
          < 100     → 0.05
          < 200     → 0.1
          < 500     → 0.2
          < 1 000   → 0.5
          < 2 000   → 1.0
          ≥ 2 000   → 2.0

        US / CN stocks use 0.01 (cents) / 0.01 (fen).
        """
        if market == "HK":
            if price < 0.25:
                tick = 0.001
            elif price < 0.5:
                tick = 0.005
            elif price < 10:
                tick = 0.01
            elif price < 20:
                tick = 0.02
            elif price < 100:
                tick = 0.05
            elif price < 200:
                tick = 0.1
            elif price < 500:
                tick = 0.2
            elif price < 1_000:
                tick = 0.5
            elif price < 2_000:
                tick = 1.0
            else:
                tick = 2.0
        else:
            tick = 0.01
        # Use integer arithmetic to avoid floating-point drift
        rounded = round(round(price / tick) * tick, 10)
        # Determine decimal places from tick
        decimals = len(str(tick).rstrip("0").split(".")[-1]) if "." in str(tick) else 0
        return round(rounded, decimals)

    def _place_limit_order(
        self,
        code:  str,
        side:  object,
        price: float,
        qty:   int,
    ) -> int:
        """
        Synchronous FUTU place_order call.
        Returns order_id (int) on success, _NO_ORDER on failure.
        """
        market = code.split(".")[0] if "." in code else "HK"
        price  = self._round_to_tick(price, market)
        try:
            ret, data = self._ctx.place_order(
                price=price,
                qty=qty,
                code=code,
                trd_side=side,
                order_type=OrderType.NORMAL,
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
            if ret == RET_OK and data is not None and not data.empty:
                return int(data["order_id"].iloc[0])
            logger.warning("place_order failed: ret=%s  data=%s", ret, data)
        except Exception as exc:
            logger.error("place_order exception: %s", exc)
        return _NO_ORDER

    def _place_market_order(
        self,
        code: str,
        side: object,
        qty:  int,
    ) -> int:
        """
        Place a market order (OrderType.MARKET).
        Used for stop-loss and force-close exits so the order fills immediately
        rather than resting as a limit that the market may skip past.
        Returns order_id on success, _NO_ORDER on failure.
        """
        try:
            ret, data = self._ctx.place_order(
                price=0,
                qty=qty,
                code=code,
                trd_side=side,
                order_type=OrderType.MARKET,
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
            if ret == RET_OK and data is not None and not data.empty:
                return int(data["order_id"].iloc[0])
            logger.warning("place_market_order failed: ret=%s  data=%s", ret, data)
        except Exception as exc:
            logger.error("place_market_order exception: %s", exc)
        return _NO_ORDER

    def _cancel_order(self, order_id: int) -> bool:
        """
        Cancel a pending order via modify_order(ModifyOrderOp.CANCEL).
        FUTU has no cancel_order method — cancel is a modify operation.
        Returns True on success.
        """
        try:
            ret, data = self._ctx.modify_order(
                modify_order_op=ModifyOrderOp.CANCEL,
                order_id=order_id,
                qty=0,
                price=0,
                trd_env=TrdEnv.SIMULATE,
                acc_id=self._acc_id,
            )
            return ret == RET_OK
        except Exception as exc:
            logger.error("cancel order %d failed: %s", order_id, exc)
            return False

    def cancel_all_orders(self) -> int:
        """
        Cancel every pending BUY order tracked in _pending_orders.

        Called during end-of-day wind-down (phase 2, 15:55 HKT) so no limit
        orders linger into the closing auction or overnight.

        Returns the number of orders for which a cancel was attempted.
        """
        with self._lock:
            keys = list(self._pending_orders.keys())

        if not keys:
            logger.info("cancel_all_orders: no pending orders to cancel.")
            return 0

        logger.info("cancel_all_orders: cancelling %d pending order(s).", len(keys))
        cancelled = 0
        for key in keys:
            with self._lock:
                entry = self._pending_orders.get(key)
            if entry is None:
                continue
            order_id = entry[0]
            if order_id != _NO_ORDER:
                ok = self._cancel_order(order_id)
                strategy_name, code = key
                logger.info(
                    "cancel_all_orders: [%s] %s  order_id=%d  ok=%s",
                    strategy_name, code, order_id, ok,
                )
            cancelled += 1
        return cancelled

    def _register_sell_entry(
        self,
        sell_order_id: int,
        strategy_name: str,
        code:          str,
        entry_price:   float,
        qty:           int,
        fallback_exit: float,
    ) -> None:
        """
        After placing a SELL order, record the mapping sell_order_id → entry so
        _on_deal() can compute actual P&L when the FUTU fill push arrives.

        When deal subscription is inactive (mock / no FUTU) the pnl callback is
        fired immediately using fallback_exit as the estimated fill price.
        """
        if self._use_deal_subscription and sell_order_id != _NO_ORDER:
            with self._lock:
                self._sell_order_entries[sell_order_id] = (strategy_name, code, entry_price)
        else:
            # Fallback: no deal push expected — fire pnl callback immediately.
            if self._on_futu_pnl is not None:
                self._on_futu_pnl((fallback_exit - entry_price) * qty)

    def _on_deal(
        self,
        side:     str,
        code:     str,
        order_id: int,
        price:    float,
        qty:      int,
    ) -> None:
        """
        Called by _TradeDealHandler when FUTU pushes a deal (fill) event.

        For SELL deals on tracked orders: compute P&L from actual fill price and
        fire the pnl callback.
        For SELL deals on orphaned positions: fire the orphan-close callback so
        the capital manager releases the reserved notional and updates pnl_futu.
        BUY deals are ignored — capital is managed through the paper engine.
        """
        if "SELL" not in side.upper():
            return

        with self._lock:
            sell_entry = self._sell_order_entries.pop(order_id, None)
            orphan     = self._orphan_positions.pop(code, None)

        if sell_entry is not None:
            strategy_name, _, buy_entry_price = sell_entry
            pnl = (price - buy_entry_price) * qty
            logger.info(
                "DEAL SELL [%s] %s  qty=%d  price=%.4f  entry=%.4f  pnl=%+.0f",
                strategy_name, code, qty, price, buy_entry_price, pnl,
            )
            if self._on_futu_pnl is not None:
                self._on_futu_pnl(pnl)

        elif orphan is not None:
            cost_price, _ = orphan
            logger.info(
                "DEAL SELL orphan [%s]  qty=%d  price=%.4f  cost=%.4f",
                code, qty, price, cost_price,
            )
            if self._on_orphan_close is not None:
                self._on_orphan_close(code, price)

    def _query_order_status(self, order_id: int) -> Tuple[Optional[str], int]:
        """
        Query order status with up to _STATUS_RETRY attempts.
        Returns (status_string, filled_qty).
        status_string is None if query fails.
        """
        for attempt in range(_STATUS_RETRY):
            try:
                ret, df = self._ctx.order_list_query(
                    order_id=str(order_id),
                    trd_env=TrdEnv.SIMULATE,
                    acc_id=self._acc_id,
                    refresh_cache=True,
                )
                if ret == RET_OK and df is not None and not df.empty:
                    row        = df.iloc[0]
                    status     = str(row.get("order_status", ""))
                    filled_qty = int(row.get("dealt_qty",   0))
                    # Retry if order hasn't settled yet
                    if status in ("SUBMITTING", "UNSUBMITTED") and attempt < _STATUS_RETRY - 1:
                        time.sleep(_STATUS_SLEEP)
                        continue
                    return status, filled_qty
            except Exception as exc:
                logger.warning("order_list_query attempt %d failed: %s", attempt + 1, exc)
            time.sleep(_STATUS_SLEEP)
        return None, 0
