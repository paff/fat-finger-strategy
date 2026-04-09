"""
Paper Trading Framework — Session Runner

Wraps PaperTradingEngine in a simple lifecycle:
    session.run()  →  setup → market_hours loop → teardown

Handles KeyboardInterrupt cleanly.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from .base_strategy import BaseStrategy
from .capital_manager import CapitalManager
from .config import (
    STATUS_INTERVAL_SEC,
    MARKET_CLOSE_HKT,
    WIND_DOWN_STOP_ENTRIES_HKT,
    WIND_DOWN_CANCEL_ORDERS_HKT,
    WIND_DOWN_FORCE_CLOSE_HKT,
)
from .engine import PaperTradingEngine

_HKT = timezone(timedelta(hours=8))

logger = logging.getLogger("pt.session")


class PaperTradingSession:
    """
    Convenience wrapper that owns a PaperTradingEngine and drives its lifecycle.

    Example
    -------
    from paper_trading import PaperTradingSession
    from paper_trading.strategies.fat_finger import FatFingerStrategy

    session = PaperTradingSession(round_trip_cost=0.0037, time_stop_bars=240)
    session.add(FatFingerStrategy())
    session.run()
    """

    def __init__(
        self,
        round_trip_cost: float = 0.0037,
        time_stop_bars: int = 240,
        max_loss_pct: float = 0.0,
        hsi_threshold_pct: float = 1.5,
    ) -> None:
        self._engine = PaperTradingEngine(
            round_trip_cost, time_stop_bars, max_loss_pct, hsi_threshold_pct
        )
        self._running = False
        self._trader = None
        self._capital_mgr: Optional[CapitalManager] = None

    def add(self, strategy: BaseStrategy) -> "PaperTradingSession":
        """Register a strategy.  Returns self for chaining."""
        self._engine.register(strategy)
        return self

    def set_capital_manager(self, cm: CapitalManager) -> "PaperTradingSession":
        """Attach a CapitalManager for position sizing and portfolio guards."""
        self._capital_mgr = cm
        self._engine.set_capital_manager(cm)
        return self

    def set_trader(self, trader: object) -> "PaperTradingSession":
        """
        Attach a FutuSimulateTrader so every signal is also sent to FUTU SIMULATE.
        trader must expose .on_open and .on_close callables.
        Must be called before run().
        """
        self._engine.set_trade_hooks(
            on_open=getattr(trader, "on_open"),
            on_close=getattr(trader, "on_close"),
        )
        self._trader = trader
        return self

    def run(self) -> None:
        """Full session lifecycle.  Blocks until KeyboardInterrupt or session end."""
        try:
            self._engine.setup()
            self._reconcile_futu_capital()
            self._run_loop()
        except KeyboardInterrupt:
            logger.info("Interrupted — shutting down.")
        finally:
            self._engine.teardown()
            # Drain period: give in-flight order push callbacks (TradeOrderHandlerBase)
            # a moment to be delivered before we snapshot pnl_futu and close the
            # context.  Without this, a SELL that fills in the same instant as
            # teardown would be missed by the push handler even though the fill
            # is already recorded in FUTU's order history.
            if self._trader is not None:
                _drain_secs = 3
                logger.info(
                    "Teardown drain: waiting %ds for in-flight push events.",
                    _drain_secs,
                )
                time.sleep(_drain_secs)
            # Reconcile and log capital P&L before closing the FUTU connection
            # so history_order_list_query is still available.
            self._log_session_capital()
            if self._trader is not None:
                _close = getattr(self._trader, "close", None)
                if _close:
                    _close()

    def _reconcile_futu_capital(self) -> None:
        """
        Reconcile CapitalManager with FUTU's actual simulate account state.

        Called after engine.setup() (paper positions already restored) so we
        can cross-reference FUTU positions with paper positions.

        Logic
        -----
        1. Query FUTU open positions.
        2. Build a set of paper-restored position codes.
        3. For each FUTU position:
           - MATCHED  (also in paper): log entry-price divergence between paper
             and FUTU cost basis.  Capital is already reserved by engine.setup().
           - ORPHANED (only in FUTU):  reserve it in CapitalManager under the
             "_futu_residual" strategy so available_capital reflects actual cash.
        4. Log a summary.

        After this step:
          available_capital ≈ total_assets − paper_reserved − orphaned_reserved
                           ≈ FUTU cash (buying power for new orders)
        """
        if self._trader is None or self._capital_mgr is None:
            return

        get_pos = getattr(self._trader, "get_positions", None)
        if get_pos is None:
            return

        futu_positions = get_pos()
        if not futu_positions:
            logger.info("RECONCILE: no open FUTU SIMULATE positions.")
            return

        # Build lookup: code → paper position (restored by engine.setup)
        paper_by_code = {pos.stock_code: pos for pos in self._engine.open_positions()}

        matched = 0
        orphaned = 0
        for fp in futu_positions:
            code = fp["code"]
            qty = fp["qty"]
            cost_price = fp["cost_price"]
            market_val = fp["market_val"]
            unreal_pnl = fp["unrealized_pnl"]

            if code in paper_by_code:
                # Matched — capital already reserved by engine.setup().
                # Log divergence between paper entry and FUTU cost basis.
                paper_pos = paper_by_code[code]
                paper_entry = paper_pos.entry_price
                paper_qty = int(paper_pos.metadata.get("qty", qty))
                divergence = (paper_entry - cost_price) * min(paper_qty, qty)
                logger.info(
                    "RECONCILE matched  [%s] %s  futu_qty=%d  futu_cost=%.4f  "
                    "paper_entry=%.4f  entry_divergence=%+.2f  "
                    "futu_unreal_pnl=%+.2f",
                    paper_pos.strategy_name,
                    code,
                    qty,
                    cost_price,
                    paper_entry,
                    divergence,
                    unreal_pnl,
                )
                matched += 1
            else:
                # Orphaned — not tracked by paper engine.
                # Reserve it so available_capital is reduced to FUTU cash.
                self._capital_mgr.reserve_futu_residual(code, cost_price, qty)
                # Register with the trader so the deal handler can release it
                # automatically when a matching SELL fill arrives.
                _reg = getattr(self._trader, "register_orphan_position", None)
                if _reg is not None:
                    _reg(code, cost_price, qty)
                logger.info(
                    "RECONCILE orphaned %s  qty=%d  cost=%.4f  "
                    "market_val=%.2f  unreal_pnl=%+.2f",
                    code,
                    qty,
                    cost_price,
                    market_val,
                    unreal_pnl,
                )
                orphaned += 1

        logger.info(
            "RECONCILE done: %d matched  %d orphaned  " "avail_capital=%.2f",
            matched,
            orphaned,
            self._capital_mgr.available_capital,
        )

    def _log_session_capital(self) -> None:
        """
        At session end: query FUTU order history to reconcile pnl_futu, then
        append one row to capital.csv.

        Must be called before trader.close() so history_order_list_query
        is still available.
        """
        if self._capital_mgr is None:
            return

        session_date = datetime.now(_HKT).strftime("%Y-%m-%d")
        pnl_paper = self._capital_mgr.realized_pnl_paper
        pnl_futu = self._capital_mgr.realized_pnl_futu

        pnl_reconciled = pnl_futu  # fallback: use push-based value if FUTU unavailable
        if self._trader is not None:
            _get_rec = getattr(self._trader, "get_reconciled_pnl", None)
            if _get_rec is not None:
                pnl_reconciled, _ = _get_rec(session_date)

        divergence = pnl_reconciled - pnl_futu
        logger.info(
            "SESSION CAPITAL  date=%s  pnl_paper=%+.0f  pnl_futu=%+.0f  "
            "pnl_reconciled=%+.0f  divergence=%+.0f",
            session_date,
            pnl_paper,
            pnl_futu,
            pnl_reconciled,
            divergence,
        )

        trade_logger = getattr(self._engine, "_trade_logger", None)
        if trade_logger is not None:
            trade_logger.log_session_capital(
                session_date=session_date,
                pnl_paper=pnl_paper,
                pnl_futu=pnl_futu,
                pnl_futu_reconciled=pnl_reconciled,
                divergence=divergence,
            )

    def _run_loop(self) -> None:
        self._running = True
        _close_h, _close_m = (int(x) for x in MARKET_CLOSE_HKT.split(":"))
        _stop_h, _stop_m = (int(x) for x in WIND_DOWN_STOP_ENTRIES_HKT.split(":"))
        _cancel_h, _cancel_m = (int(x) for x in WIND_DOWN_CANCEL_ORDERS_HKT.split(":"))
        _fclose_h, _fclose_m = (int(x) for x in WIND_DOWN_FORCE_CLOSE_HKT.split(":"))
        logger.info(
            "Market hours — monitoring active.  "
            "Wind-down: stop=%s  cancel=%s  force-close=%s  auto-stop=%s HKT.  "
            "Ctrl-C to stop early.",
            WIND_DOWN_STOP_ENTRIES_HKT,
            WIND_DOWN_CANCEL_ORDERS_HKT,
            WIND_DOWN_FORCE_CLOSE_HKT,
            MARKET_CLOSE_HKT,
        )
        last = time.time()
        _entries_stopped = False
        _orders_cancelled = False
        _force_closed = False
        while self._running:
            time.sleep(1)
            # ── Heartbeat watchdog (B3 disconnection recovery) ────────────────
            self._engine.check_heartbeat()

            now_hkt = datetime.now(_HKT)
            now_hm = (now_hkt.hour, now_hkt.minute)

            # Phase 1 — 15:50: stop new entries
            if not _entries_stopped and now_hm >= (_stop_h, _stop_m):
                self._engine.stop_new_entries()
                _entries_stopped = True

            # Phase 2 — 15:55: cancel pending FUTU orders
            if not _orders_cancelled and now_hm >= (_cancel_h, _cancel_m):
                if self._trader is not None:
                    _cancel = getattr(self._trader, "cancel_all_orders", None)
                    if _cancel:
                        logger.info(
                            "Wind-down phase 2: cancelling pending FUTU orders."
                        )
                        _cancel()
                _orders_cancelled = True

            # Phase 3 — 15:58: force-close any remaining open positions
            if not _force_closed and now_hm >= (_fclose_h, _fclose_m):
                self._engine.wind_down_close()
                _force_closed = True

            if now_hm >= (_close_h, _close_m):
                logger.info(
                    "Market closed (%s HKT) — stopping session.", MARKET_CLOSE_HKT
                )
                break
            if time.time() - last >= STATUS_INTERVAL_SEC:
                logger.info(self._engine.status_line())
                last = time.time()
