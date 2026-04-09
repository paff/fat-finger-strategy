"""
Paper Trading Framework — Multi-Strategy Event Engine

The engine is the central event router.  It:
  1. Merges subscription lists from all registered strategies.
  2. Owns the WindowRegistry (one rolling bar buffer per code, shared).
  3. Routes each K_1M bar to every strategy that cares about that code.
  4. Delegates position open/close decisions to PositionManager.
  5. Delegates signal detection entirely to the strategy's on_bar().

The engine makes no trading decisions itself.  It is strategy-agnostic.

Thread safety:
  FUTU K_1M / QUOTE callbacks arrive in a background SDK thread.
  All state objects (WindowRegistry, PositionManager) are internally locked.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import datetime
from typing import Callable, Dict, List, Optional

from .base_strategy import BaseStrategy
from .capital_manager import CapitalManager
from .config import SLOT_BUDGET, WARMUP_BARS
from .handlers import KlineHandler, QuoteHandler
from .hsi_filter import HsiTrendFilter, HSI_CODE
from .models import PaperTrade
from .performance_monitor import PerformanceMonitor
from .position_manager import PositionManager
from .rolling_window import WindowRegistry
from .subscription_manager import SubscriptionManager
from .trade_logger import TradeLogger
from .warmup_cache import WarmupCache
from risk import build_default_pipeline, FilterContext
from risk.circuit_breaker import DailyCircuitBreaker as _DailyCircuitBreaker
from risk.pipeline import RiskFilterPipeline

logger = logging.getLogger("pt.engine")

try:
    from futu import OpenQuoteContext, KLType, AuType, RET_OK, Market, SecurityType

    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False
    OpenQuoteContext = None  # type: ignore[assignment,misc]
    RET_OK = 0

    class KLType:  # type: ignore[no-redef]
        K_1M = "K_1M"

    class AuType:  # type: ignore[no-redef]
        QFQ = "QFQ"

    class Market:  # type: ignore[no-redef]
        HK = "HK"
        US = "US"
        CN = "CN"

    class SecurityType:  # type: ignore[no-redef]
        STOCK = "STOCK"


from .config import FUTU_HOST, FUTU_PORT, FUTU_RSA_FILE


class PaperTradingEngine:
    """
    Multi-strategy paper trading engine.

    Usage
    -----
    engine = PaperTradingEngine(round_trip_cost=0.0037, time_stop_bars=240)
    engine.register(FatFingerStrategy())
    engine.register(AnotherStrategy())
    engine.setup()        # connect, subscribe, warm up
    engine.run()          # block during market hours
    engine.teardown()     # force-close, log, disconnect
    """

    def __init__(
        self,
        round_trip_cost: float = 0.0037,
        time_stop_bars: int = 240,
        max_loss_pct: float = 0.0,
        hsi_threshold_pct: float = 1.5,
        max_daily_loss_pct: float = 0.05,
        max_consecutive_stops: int = 3,
        risk_pipeline: Optional[RiskFilterPipeline] = None,
    ) -> None:
        self._cost = round_trip_cost
        self._time_stop = time_stop_bars
        self._max_loss_pct = max_loss_pct

        # ── Risk filter pipeline ──────────────────────────────────────────────
        # Accept a custom pipeline or build the default one.
        # The HsiTrendFilter is owned here so the engine can feed it QUOTE ticks.
        if risk_pipeline is not None:
            self._risk_pipeline = risk_pipeline
            self._hsi_filter = None  # caller manages HSI updates externally
        else:
            self._hsi_filter = (
                HsiTrendFilter(hsi_threshold_pct) if hsi_threshold_pct > 0 else None
            )
            self._risk_pipeline = build_default_pipeline(
                hsi_filter=self._hsi_filter,
                hsi_threshold_pct=hsi_threshold_pct,
                max_daily_loss_pct=max_daily_loss_pct,
                max_consecutive_stops=max_consecutive_stops,
            )

        self._strategies: List[BaseStrategy] = []
        self._code_strategies: Dict[str, List[BaseStrategy]] = defaultdict(list)
        self._quote_ctx: Optional[object] = None
        self._sub_mgr: Optional[SubscriptionManager] = None
        self._window_reg: Optional[WindowRegistry] = None
        self._pos_mgr: Optional[PositionManager] = None
        self._trade_logger: TradeLogger = TradeLogger()
        self._perf_mon: PerformanceMonitor = PerformanceMonitor()
        self._last_prices: Dict[str, float] = {}
        self._lot_sizes: Dict[str, int] = {}
        self._session_date = datetime.now().strftime("%Y-%m-%d")
        # Optional simulate-order hooks — set via set_trade_hooks().
        # Stored as plain Callable so no trade symbols are imported here.
        self._on_open_hook: Optional[Callable[..., None]] = None
        self._on_close_hook: Optional[Callable[..., None]] = None
        # Optional capital manager — set via set_capital_manager().
        self._capital_mgr: Optional[CapitalManager] = None
        # Wind-down flag: set by stop_new_entries() to block all new opens.
        self._entries_blocked: bool = False
        self._last_data_time: float = time.time()

    # ── Strategy registration ─────────────────────────────────────────────────

    def register(self, strategy: BaseStrategy) -> None:
        """Add a strategy to the engine.  Must be called before setup()."""
        if any(s.name == strategy.name for s in self._strategies):
            raise ValueError(f"Strategy name '{strategy.name}' is already registered.")
        self._strategies.append(strategy)
        logger.info(
            "Registered strategy: %s (%d codes)", strategy.name, len(strategy.k1m_codes)
        )

    def set_capital_manager(self, cm: CapitalManager) -> None:
        """
        Attach a CapitalManager.  Must be called before setup().

        When set, every signal is gated through can_open() and qty is computed
        from fixed-fractional risk sizing.  The computed qty is stored in
        signal.metadata["qty"] and forwarded to the simulate-order hook.
        """
        self._capital_mgr = cm
        logger.info("CapitalManager attached: %s", cm.summary_line())

    def set_trade_hooks(
        self,
        on_open: Callable[..., None],
        on_close: Callable[..., None],
    ) -> None:
        """
        Register callbacks from an external simulate trader.
        Must be called before setup().

        on_open(strategy_name, code, entry_price, stop_price, tp_price)
        on_close(strategy_name, code, exit_price, exit_reason)

        No trade classes are imported here — the engine stores plain callables
        and fires them at the appropriate moment.
        """
        self._on_open_hook = on_open
        self._on_close_hook = on_close

    def _fire_on_open(
        self,
        strategy_name: str,
        code: str,
        entry_price: float,
        stop_price: float,
        tp_price: float,
        qty: Optional[int] = None,
    ) -> None:
        if self._on_open_hook is None:
            return
        try:
            self._on_open_hook(
                strategy_name=strategy_name,
                code=code,
                entry_price=entry_price,
                stop_price=stop_price,
                tp_price=tp_price,
                qty=qty,
            )
        except Exception as exc:
            logger.warning("on_open_hook error [%s %s]: %s", strategy_name, code, exc)

    def _fire_on_close(
        self, strategy_name: str, code: str, exit_price: float, exit_reason: str
    ) -> None:
        if self._on_close_hook is None:
            return
        try:
            self._on_close_hook(
                strategy_name=strategy_name,
                code=code,
                exit_price=exit_price,
                exit_reason=exit_reason,
            )
        except Exception as exc:
            logger.warning("on_close_hook error [%s %s]: %s", strategy_name, code, exc)

    def _on_trade_closed(self, trade: PaperTrade) -> None:
        """Central handler for every closed trade: log, perf, capital release, hook."""
        self._trade_logger.log_trade(trade)
        self._perf_mon.update(trade)
        if self._capital_mgr is not None:
            self._capital_mgr.release(
                trade.strategy_name, trade.stock_code, trade.exit_price
            )
            self._capital_mgr.record_trade(trade.strategy_name, trade.net_ret_pct)
        # Inform the risk pipeline (circuit breaker tracks consecutive stops).
        self._risk_pipeline.record_trade(trade.exit_reason, trade.net_ret_pct)
        self._fire_on_close(
            trade.strategy_name, trade.stock_code, trade.exit_price, trade.exit_reason
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """
        1. Build reverse index (code → strategies).
        2. Connect to FUTU OpenD.
        3. Subscribe K_1M for union of all strategy codes.
        4. Subscribe QUOTE for union of all strategy quote_codes.
        5. Warm up rolling windows.
        6. Restore persisted positions.
        7. Call on_session_start() on each strategy.
        """
        if not self._strategies:
            raise RuntimeError(
                "No strategies registered.  Call engine.register() first."
            )
        if not FUTU_AVAILABLE:
            raise RuntimeError("futu package not installed.")

        # ── Build index and merged subscription lists ─────────────────────────
        k1m_set = set()
        quote_set = set()
        for strat in self._strategies:
            for c in strat.k1m_codes:
                self._code_strategies[c].append(strat)
                k1m_set.add(c)
            for c in strat.quote_codes:
                quote_set.add(c)
            self._perf_mon.register(
                strat.name, strat.baseline_win_rate, strat.baseline_ev_pct
            )

        # Always subscribe HSI QUOTE so the trend filter stays current.
        if self._hsi_filter is not None:
            quote_set.add(HSI_CODE)

        k1m_codes = list(k1m_set)
        quote_codes = list(quote_set)

        # Quota check
        total_slots = len(k1m_codes) + len(quote_codes)
        if total_slots > SLOT_BUDGET:
            logger.warning(
                "Subscription plan (%d slots) exceeds budget (%d). "
                "Consider reducing quote_codes.",
                total_slots,
                SLOT_BUDGET,
            )

        logger.info(
            "Strategies: %d | K_1M codes: %d | QUOTE codes: %d | Total slots: %d",
            len(self._strategies),
            len(k1m_codes),
            len(quote_codes),
            total_slots,
        )

        # ── Connect ───────────────────────────────────────────────────────────
        logger.info("Connecting to FUTU OpenD at %s:%s ...", FUTU_HOST, FUTU_PORT)
        if FUTU_RSA_FILE:
            from futu import SysConfig

            SysConfig.enable_proto_encrypt(True)
            SysConfig.set_init_rsa_file(FUTU_RSA_FILE)
            logger.info("RSA encryption enabled: %s", FUTU_RSA_FILE)
        self._quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)

        # ── Register FUTU push handlers ───────────────────────────────────────
        self._quote_ctx.set_handler(KlineHandler(self._on_bar))
        self._quote_ctx.set_handler(QuoteHandler(self._on_quote))

        # ── Initialise shared rolling window registry ─────────────────────────
        self._window_reg = WindowRegistry(codes=k1m_codes)

        # ── Initialise position manager ───────────────────────────────────────
        self._pos_mgr = PositionManager(
            round_trip_cost=self._cost,
            time_stop_bars=self._time_stop,
            max_loss_pct=self._max_loss_pct,
        )

        # ── Subscribe ─────────────────────────────────────────────────────────
        self._sub_mgr = SubscriptionManager(self._quote_ctx)
        logger.info("Subscribing %d codes to K_1M ...", len(k1m_codes))
        self._sub_mgr.subscribe_k1m(k1m_codes, is_first_push=True)

        if quote_codes:
            logger.info("Subscribing %d codes to QUOTE ...", len(quote_codes))
            self._sub_mgr.subscribe_quote(quote_codes, is_first_push=True)

        logger.info("Active subscription slots: %d", self._sub_mgr.slot_count)

        # ── Fetch board lot sizes (only when capital manager is active) ───────
        if self._capital_mgr is not None:
            self._fetch_lot_sizes(k1m_codes)

        # ── Warm up rolling windows ───────────────────────────────────────────
        self._warmup(k1m_codes)

        # ── Restore persisted state ───────────────────────────────────────────
        self._pos_mgr.load_state()
        n_restored = self._pos_mgr.open_count()
        logger.info("Open positions restored: %d", n_restored)

        # Re-sync capital manager with restored positions so that avail/reserved
        # and slot counts are accurate from the first heartbeat.
        if self._capital_mgr is not None and n_restored > 0:
            for pos in self._pos_mgr.open_positions():
                qty = int(pos.metadata.get("qty", 0))
                if qty > 0:
                    self._capital_mgr.reserve(
                        pos.strategy_name, pos.stock_code, pos.entry_price, qty
                    )
                else:
                    logger.warning(
                        "Restored position [%s] %s has no qty in metadata — "
                        "capital reserve skipped.",
                        pos.strategy_name,
                        pos.stock_code,
                    )

        # ── Risk pipeline reset ───────────────────────────────────────────────
        self._risk_pipeline.reset()
        logger.info(
            "Risk pipeline active: filters=%s",
            self._risk_pipeline.filter_names(),
        )

        # ── Strategy session hooks ────────────────────────────────────────────
        for strat in self._strategies:
            strat.on_session_start(self._session_date)

        logger.info("=== Engine ready ===")

    def teardown(self) -> None:
        """Force-close residuals, log session stats, disconnect, call on_session_end."""
        logger.info("=== Engine teardown ===")
        bar_time = datetime.now().isoformat()

        if self._pos_mgr and self._pos_mgr.open_count() > 0:
            trades = self._pos_mgr.force_close_all(self._last_prices, bar_time)
            for t in trades:
                self._on_trade_closed(t)

        self._perf_mon.print_all_summaries(self._session_date)
        for stats in self._perf_mon.get_all_stats(self._session_date):
            self._trade_logger.log_session_stats(stats)

        for strat in self._strategies:
            strat.on_session_end(self._session_date)

        if self._sub_mgr:
            self._sub_mgr.unsubscribe_all()
        if self._quote_ctx:
            try:
                self._quote_ctx.close()
            except Exception:
                pass

    # ── Wind-down ─────────────────────────────────────────────────────────────

    def stop_new_entries(self) -> None:
        """
        Phase 1 of end-of-day wind-down: block all new position opens.
        Existing positions continue to be managed (stop/TP/time-stop still fire).
        Safe to call multiple times.
        """
        if not self._entries_blocked:
            self._entries_blocked = True
            open_n = self._pos_mgr.open_count() if self._pos_mgr else 0
            logger.info(
                "Wind-down phase 1: new entries BLOCKED.  "
                "Open positions still managed: %d",
                open_n,
            )

    # ── Heartbeat watchdog ───────────────────────────────────────────────────

    def check_heartbeat(self) -> bool:
        """
        Check if market data has stalled (B3 Disconnection).
        If timeout reached and positions are open, force-close them.
        Returns True if a timeout is currently active.
        """
        if self._pos_mgr is None or self._pos_mgr.open_count() == 0:
            # No positions to protect — heartbeat still updates but no action taken
            # Reset the timer so we don't trigger immediately when a position opens
            # after a long period of no data (e.g. overnight or lunch break).
            self._last_data_time = time.time()
            return False

        from .config import HEARTBEAT_TIMEOUT_MINS

        elapsed_mins = (time.time() - self._last_data_time) / 60.0
        if elapsed_mins > HEARTBEAT_TIMEOUT_MINS:
            logger.error(
                "HEARTBEAT TIMEOUT: No data for %.1f mins (limit %d).  "
                "Recovering from B3 disconnection — force-closing %d positions.",
                elapsed_mins,
                HEARTBEAT_TIMEOUT_MINS,
                self._pos_mgr.open_count(),
            )
            self.wind_down_close()
            return True

        return False

    def wind_down_close(self) -> None:
        """
        Phase 3 of end-of-day wind-down: force-close all remaining open positions
        at the last known price.  Called at 15:58 HKT so positions are flat before
        the 16:00 closing auction.
        """
        if self._pos_mgr is None or self._pos_mgr.open_count() == 0:
            logger.info("Wind-down phase 3: no open positions — nothing to close.")
            return
        n = self._pos_mgr.open_count()
        logger.info(
            "Wind-down phase 3: force-closing %d open position(s) at last price.", n
        )
        bar_time = datetime.now().isoformat()
        trades = self._pos_mgr.force_close_all(self._last_prices, bar_time)
        for t in trades:
            self._on_trade_closed(t)
        logger.info("Wind-down phase 3: %d position(s) closed.", len(trades))

    # ── Event callbacks (FUTU handler thread) ─────────────────────────────────

    def _on_bar(self, code: str, bar: dict) -> None:
        """
        Called by KlineHandler on every K_1M push.
        Routes to all strategies that subscribed to this code.
        """
        self._last_data_time = time.time()
        # Update shared rolling window
        self._window_reg.push_bar(code, bar)
        self._last_prices[code] = bar["close"]
        # Use bar time_key when it belongs to today; fall back to wall clock
        # for closing-auction bars (FUTU emits time_key=16:00:00 for the entire
        # 16:00–16:10 auction window, so the push arrives up to 10 min late).
        raw_tk = str(bar.get("time_key", ""))
        bar_time = (
            raw_tk
            if raw_tk.startswith(self._session_date)
            else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        for strat in self._code_strategies.get(code, []):
            # 1. Check exit for any open position this strategy has on this code
            if self._pos_mgr.has_open(strat.name, code):
                trade = self._pos_mgr.update_position(strat.name, code, bar, bar_time)
                if trade is not None:
                    self._on_trade_closed(trade)
                continue  # no new entry on same bar as exit

            # 2. Guard: one trade per strategy+code per session
            if self._pos_mgr.traded_today(strat.name, code):
                continue

            # 3. Guard: wind-down mode — no new entries after 15:50
            if self._entries_blocked:
                continue

            # 4. Guard: window must be ready
            window = self._window_reg.get(code)
            if window is None or not window.is_ready:
                continue

            # 4. Delegate signal detection to the strategy
            window_df = window.to_dataframe()
            signal = strat.on_bar(code, bar, window_df)
            if signal is None:
                continue

            # 4b. Risk pipeline — 5-layer entry filter
            daily_pct = 0.0
            if self._capital_mgr is not None:
                daily_pct = (
                    self._capital_mgr.realized_pnl_paper
                    / self._capital_mgr.initial_capital
                )
            _cb = next(
                (
                    f
                    for f in self._risk_pipeline._filters
                    if isinstance(f, _DailyCircuitBreaker)
                ),
                None,
            )
            risk_ctx = FilterContext(
                session_date=self._session_date,
                signal_code=code,
                signal_bar_time=bar_time,
                daily_realized_pct=daily_pct,
                consecutive_stops=_cb.consecutive_stops if _cb else 0,
                daily_stop_count=_cb.daily_stop_count if _cb else 0,
            )
            risk_result = self._risk_pipeline.check_entry(risk_ctx)
            if not risk_result:
                logger.debug(
                    "Risk pipeline blocked [%s] %s: %s — %s",
                    strat.name,
                    code,
                    risk_result.filter_name,
                    risk_result.reason,
                )
                continue

            # 5. Capital gate + qty sizing (if CapitalManager is attached)
            qty: Optional[int] = None
            if self._capital_mgr is not None:
                lot_size = self._lot_sizes.get(code, 1)
                allowed, qty, reason = self._capital_mgr.can_open(
                    signal.entry_price,
                    signal.stop_price,
                    lot_size=lot_size,
                    strategy_name=strat.name,
                )
                if not allowed:
                    logger.debug(
                        "Capital gate blocked [%s] %s: %s", strat.name, code, reason
                    )
                    continue
                signal.metadata["qty"] = qty

            # 6. Open virtual position
            self._perf_mon.record_signal(strat.name)
            self._pos_mgr.open_position(strat.name, code, signal)
            if self._capital_mgr is not None and qty:
                self._capital_mgr.reserve(strat.name, code, signal.entry_price, qty)
            self._fire_on_open(
                strat.name,
                code,
                signal.entry_price,
                signal.stop_price,
                signal.tp_price,
                qty=qty,
            )

    def _on_quote(self, code: str, quote: dict) -> None:
        """
        Called by QuoteHandler on every QUOTE tick.
        Provides intra-bar stop/TP resolution for active positions.
        """
        self._last_data_time = time.time()
        # Feed HSI quotes into the trend filter.
        if code == HSI_CODE:
            if self._hsi_filter is not None:
                self._hsi_filter.update(
                    open_price=float(quote.get("open_price", 0.0)),
                    last_price=float(quote.get("last_price", 0.0)),
                )
            return  # HSI is an index — no positions to update

        pseudo_bar = {
            "high": quote.get("high_price", 0.0),
            "low": quote.get("low_price", 0.0),
            "close": quote.get("last_price", 0.0),
        }
        if pseudo_bar["low"] <= 0:
            return

        # FUTU quote update_time is "HH:MM:SS" with no date — prepend session date.
        raw_time = quote.get("update_time", "")
        bar_time = (
            f"{self._session_date} {raw_time}"
            if raw_time and len(raw_time) == 8
            else raw_time or datetime.now().isoformat()
        )
        for strat in self._code_strategies.get(code, []):
            if not self._pos_mgr.has_open(strat.name, code):
                continue
            trade = self._pos_mgr.update_position(
                strat.name, code, pseudo_bar, bar_time
            )
            if trade is not None:
                self._on_trade_closed(trade)

    # ── Lot sizes ─────────────────────────────────────────────────────────────

    def _fetch_lot_sizes(self, codes: List[str], batch: int = 200) -> None:
        """
        Fetch board lot size for every code via get_stock_basicinfo.
        Results cached in self._lot_sizes.  Codes missing from the response
        fall back to lot_size=1 at query time.

        Batched in groups of `batch` to stay within FUTU API limits.
        """
        logger.info("Fetching board lot sizes for %d codes ...", len(codes))
        fetched = 0
        for i in range(0, len(codes), batch):
            chunk = codes[i : i + batch]
            try:
                ret, df = self._quote_ctx.get_stock_basicinfo(
                    Market.HK, SecurityType.STOCK, chunk
                )
                if ret == RET_OK and df is not None and not df.empty:
                    for _, row in df.iterrows():
                        code = str(row["code"])
                        lot_size = int(row.get("lot_size", 1)) or 1
                        self._lot_sizes[code] = lot_size
                    fetched += len(df)
                else:
                    logger.warning(
                        "get_stock_basicinfo batch %d failed: %s", i // batch, df
                    )
            except Exception as exc:
                logger.warning(
                    "get_stock_basicinfo batch %d error: %s", i // batch, exc
                )

        logger.info(
            "Lot sizes fetched: %d/%d  (missing codes default to 1).",
            fetched,
            len(codes),
        )

    # ── Warmup ────────────────────────────────────────────────────────────────

    def _warmup(self, codes: List[str]) -> None:
        logger.info("Warming up %d rolling windows ...", len(codes))
        cache = WarmupCache(date=self._session_date.replace("-", ""))

        cached_codes, missing_codes = cache.partition(codes)
        logger.info(
            "Warmup cache: %d hit / %d miss (fetching miss from FUTU).",
            len(cached_codes),
            len(missing_codes),
        )

        n_ok = 0

        # ── Load from cache ───────────────────────────────────────────────────
        for code in cached_codes:
            bars = cache.get(code)
            if bars:
                self._window_reg.warmup_stock(code, bars)
                self._last_prices[code] = bars[-1]["close"]
                n_ok += 1

        # ── Fetch missing codes from FUTU ─────────────────────────────────────
        for code in missing_codes:
            try:
                ret, df = self._quote_ctx.get_cur_kline(
                    code, WARMUP_BARS, KLType.K_1M, AuType.QFQ
                )
                if ret == RET_OK and df is not None and not df.empty:
                    bars = [
                        {
                            "time_key": str(r["time_key"]),
                            "open": float(r["open"]),
                            "high": float(r["high"]),
                            "low": float(r["low"]),
                            "close": float(r["close"]),
                            "volume": float(r.get("volume", 0)),
                        }
                        for _, r in df.iterrows()
                    ]
                    self._window_reg.warmup_stock(code, bars)
                    if bars:
                        self._last_prices[code] = bars[-1]["close"]
                    cache.put(code, bars)
                    n_ok += 1
            except Exception as exc:
                logger.debug("Warmup failed for %s: %s", code, exc)

        cache.flush()
        logger.info(
            "Warmup done: %d/%d stocks, %d windows ready.",
            n_ok,
            len(codes),
            self._window_reg.ready_count(),
        )

    def open_positions(self) -> list:
        """Return all currently open paper positions.  Empty list before setup()."""
        if self._pos_mgr is None:
            return []
        return list(self._pos_mgr.open_positions())

    # ── Status ────────────────────────────────────────────────────────────────

    def status_line(self) -> str:
        open_n = self._pos_mgr.open_count() if self._pos_mgr else 0
        ready_n = self._window_reg.ready_count() if self._window_reg else 0
        total_n = self._window_reg.total_count() if self._window_reg else 0
        stats = self._perf_mon.get_all_stats(self._session_date)
        parts = [f"windows={ready_n}/{total_n}  open={open_n}"]
        for s in stats:
            parts.append(
                f"[{s.strategy_name}] sig={s.n_signals} trd={s.n_trades} "
                f"wr={s.win_rate:.0%}"
            )
        if self._hsi_filter is not None:
            pct = self._hsi_filter.intraday_pct
            hsi_str = f"{pct:+.2f}%" if pct is not None else "N/A"
            ok = self._hsi_filter.is_market_ok()
            parts.append(f"hsi={hsi_str}({'OK' if ok else 'BLOCKED'})")
        parts.append(self._risk_pipeline.status_line())
        if self._capital_mgr is not None:
            parts.append(self._capital_mgr.summary_line())
        return "  ".join(parts)
