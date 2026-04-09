"""
Paper Trading Framework — Capital Manager

Tracks available capital, sizes positions, and enforces portfolio-level guards.

Two sizing modes
----------------
Fixed-fractional (default)
    risk_notional  = available_capital × risk_per_trade_pct
    qty            = floor(risk_notional / (entry − stop))

Kelly Criterion (opt-in via enable_kelly=True)
    Uses a per-strategy KellySizer that maintains a rolling window of closed
    trades and computes f* = (p·b − q)/b (half-Kelly by default).
    Falls back to risk_per_trade_pct during the warmup phase (< min_trades).
    See kelly_sizer.py for the full formula and parameter reference.

Portfolio guards (both modes)
    1. max_positions     — hard cap on concurrent open positions
    2. max_exposure_pct  — total open notional ≤ initial_capital × max_exposure_pct
    3. board lot rounding — qty rounded DOWN to nearest lot_size multiple

Usage
-----
    # Fixed-fractional
    cm = CapitalManager(initial_capital=500_000, max_positions=10,
                        risk_per_trade_pct=0.01, max_exposure_pct=0.50)

    # Kelly Criterion (half-Kelly, activates after 20 trades)
    cm = CapitalManager(initial_capital=500_000, max_positions=10,
                        risk_per_trade_pct=0.01, max_exposure_pct=0.50,
                        enable_kelly=True, kelly_fraction=0.5,
                        kelly_min_trades=20, kelly_lookback=50,
                        kelly_max_risk_pct=0.05)

    engine.set_capital_manager(cm)

Qty sizing
----------
    risk_notional  = available_capital * risk_per_trade_pct
    qty            = floor(risk_notional / (entry_price - stop_price))
    qty is further capped so (total_reserved + entry*qty) ≤ initial_capital * max_exposure_pct.

Thread safety
-------------
All public methods are protected by a single lock; they are called from the
FUTU SDK callback thread via the engine.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Dict, List, Optional, Tuple

from .kelly_sizer import KellySizer

logger = logging.getLogger("pt.capital")

_Key = Tuple[str, str]   # (strategy_name, stock_code)


class CapitalManager:
    """
    Capital allocator and portfolio-level guard for paper trading.

    Parameters
    ----------
    initial_capital     : starting account equity in base currency (e.g. HKD)
    max_positions       : maximum concurrent open positions (all strategies combined)
    risk_per_trade_pct  : fraction of *available* capital at risk per trade
                          e.g. 0.01 → 1% of available capital
    max_exposure_pct    : maximum total open notional as fraction of initial_capital
                          e.g. 0.50 → total entry_price*qty across open positions ≤ 50% of capital
    min_qty             : minimum shares per order (default 1)
    """

    def __init__(
        self,
        initial_capital:    float,
        max_positions:      int   = 10,
        risk_per_trade_pct: float = 0.01,
        max_exposure_pct:   float = 0.50,
        min_qty:            int   = 1,
        # Kelly Criterion parameters
        enable_kelly:       bool  = False,
        kelly_fraction:     float = 0.5,
        kelly_min_trades:   int   = 20,
        kelly_lookback:     int   = 50,
        kelly_max_risk_pct: float = 0.05,
        kelly_min_risk_pct: float = 0.002,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")
        if not (0 < risk_per_trade_pct < 1):
            raise ValueError("risk_per_trade_pct must be between 0 and 1 exclusive")
        if not (0 < max_exposure_pct <= 1):
            raise ValueError("max_exposure_pct must be between 0 and 1")

        self._initial_capital    = initial_capital
        self._max_positions      = max_positions
        self._risk_per_trade_pct = risk_per_trade_pct
        self._max_exposure_pct   = max_exposure_pct
        self._min_qty            = min_qty

        # Kelly state
        self._kelly_enabled      = enable_kelly
        self._kelly_fraction     = kelly_fraction
        self._kelly_min_trades   = kelly_min_trades
        self._kelly_lookback     = kelly_lookback
        self._kelly_max_risk_pct = kelly_max_risk_pct
        self._kelly_min_risk_pct = kelly_min_risk_pct
        self._sizers: Dict[str, KellySizer] = {}   # one per strategy name

        self._lock:          threading.Lock                 = threading.Lock()
        self._reserved:      Dict[_Key, Tuple[float, int]]  = {}  # (entry_price, qty)
        self._pnl_paper:     float                          = 0.0  # in-memory paper engine P&L
        self._pnl_futu:      float                          = 0.0  # P&L confirmed by FUTU fills

        logger.info(
            "CapitalManager init: capital=%.0f  max_pos=%d  risk=%.1f%%  "
            "max_exp=%.0f%%  kelly=%s%s",
            initial_capital, max_positions,
            risk_per_trade_pct * 100, max_exposure_pct * 100,
            "ON" if enable_kelly else "OFF",
            f" (f={kelly_fraction} min={kelly_min_trades} lb={kelly_lookback})"
            if enable_kelly else "",
        )

    # ── Read-only properties ──────────────────────────────────────────────────

    @property
    def initial_capital(self) -> float:
        return self._initial_capital

    @property
    def reserved_notional(self) -> float:
        """Total notional locked in open positions (entry_price × qty)."""
        with self._lock:
            return sum(ep * qty for ep, qty in self._reserved.values())

    @property
    def available_capital(self) -> float:
        """
        Capital not currently reserved in open positions.

        Uses FUTU-confirmed P&L (pnl_futu) as the basis so the figure never
        exceeds what FUTU's simulate account actually holds, preventing
        '账户余额不足' (insufficient balance) rejections when orders are sent.
        """
        with self._lock:
            reserved = sum(ep * qty for ep, qty in self._reserved.values())
        return self._initial_capital + self._pnl_futu - reserved

    @property
    def open_count(self) -> int:
        with self._lock:
            return len(self._reserved)

    @property
    def realized_pnl(self) -> float:
        """Paper engine P&L (in-memory assumption). Alias for realized_pnl_paper."""
        with self._lock:
            return self._pnl_paper

    @property
    def realized_pnl_paper(self) -> float:
        """P&L as assumed by the in-memory paper engine (ideal fills, no slippage)."""
        with self._lock:
            return self._pnl_paper

    @property
    def realized_pnl_futu(self) -> float:
        """P&L confirmed by actual FUTU SIMULATE fills (reflects tick rounding & partial fills)."""
        with self._lock:
            return self._pnl_futu

    # ── Gate + sizing ─────────────────────────────────────────────────────────

    def _sizer_for(self, strategy_name: str) -> Optional[KellySizer]:
        """Lazily create and return the KellySizer for a strategy (Kelly mode only)."""
        if not self._kelly_enabled or not strategy_name:
            return None
        if strategy_name not in self._sizers:
            self._sizers[strategy_name] = KellySizer(
                strategy_name  = strategy_name,
                kelly_fraction = self._kelly_fraction,
                min_trades     = self._kelly_min_trades,
                lookback       = self._kelly_lookback,
                max_risk_pct   = self._kelly_max_risk_pct,
                min_risk_pct   = self._kelly_min_risk_pct,
                fallback_pct   = self._risk_per_trade_pct,
            )
        return self._sizers[strategy_name]

    def record_trade(self, strategy_name: str, net_ret_pct: float) -> None:
        """
        Feed a closed trade into the Kelly sizer for its strategy.
        Call this from the engine's _on_trade_closed handler.
        No-op when Kelly is disabled.
        """
        sizer = self._sizer_for(strategy_name)
        if sizer is not None:
            sizer.record(net_ret_pct)
            logger.debug(
                "Kelly [%s] recorded net=%.3f%%  %s",
                strategy_name, net_ret_pct, sizer.summary_line(),
            )

    def record_futu_pnl(self, pnl: float) -> None:
        """
        Record P&L from a confirmed FUTU SIMULATE fill.
        Called by FutuSimulateTrader when a round-trip (BUY+SELL) is completed.

        Tracks separately from the paper engine P&L so both can be compared:
          realized_pnl_paper — ideal fills assumed by the paper engine
          realized_pnl_futu  — actual fills confirmed by FUTU (includes tick
                               rounding and partial-fill effects)
        """
        with self._lock:
            self._pnl_futu += pnl
        logger.info(
            "CAPITAL futu_pnl  pnl=%+.0f  futu_total=%+.0f  "
            "paper_total=%+.0f  divergence=%+.0f",
            pnl, self._pnl_futu, self._pnl_paper,
            self._pnl_futu - self._pnl_paper,
        )

    def reserve_futu_residual(self, code: str, cost_price: float, qty: int) -> None:
        """
        Reserve capital for a FUTU position that has no matching paper position
        (i.e. orphaned from a previous session).

        Stored under the reserved strategy key "_futu_residual" so it is visible
        in the capital summary and correctly reduces available_capital to match
        FUTU's actual buying power (cash).
        """
        self.reserve("_futu_residual", code, cost_price, qty)
        logger.info(
            "CAPITAL futu_residual [%s]  qty=%d  cost=%.4f  notional=%.0f  "
            "(orphaned FUTU position — not tracked by paper engine)",
            code, qty, cost_price, cost_price * qty,
        )

    def release_futu_residual_close(self, code: str, sell_price: float) -> None:
        """
        Release an orphaned FUTU position when a SELL deal is confirmed.

        Frees the reserved notional from _reserved and books the round-trip P&L
        directly into pnl_futu (not pnl_paper — orphaned positions are not
        tracked by the paper engine).

        Called by FutuSimulateTrader._on_deal() via the orphan-close callback
        registered in run.py.
        """
        with self._lock:
            entry = self._reserved.pop(("_futu_residual", code), None)
            if entry is None:
                logger.warning(
                    "release_futu_residual_close: no orphan reserved for %s — "
                    "already released or never registered", code,
                )
                return
            cost_price, qty = entry
            pnl = (sell_price - cost_price) * qty
            self._pnl_futu += pnl

        logger.info(
            "CAPITAL futu_residual close [%s]  sell=%.4f  cost=%.4f  qty=%d  "
            "pnl=%+.0f  futu_total=%+.0f  avail=%.0f",
            code, sell_price, cost_price, qty, pnl,
            self._pnl_futu, self.available_capital,
        )

    def can_open(
        self,
        entry_price:   float,
        stop_price:    float,
        lot_size:      int = 1,
        strategy_name: str = "",
    ) -> Tuple[bool, int, str]:
        """
        Decide whether to open a new position and compute order qty.

        qty is rounded DOWN to the nearest board lot (lot_size).  If the
        rounded qty is 0 the trade is blocked — the capital at risk per trade
        is too small to buy even one lot.

        Returns
        -------
        (allowed, qty, reason)
          allowed : True if all guards pass
          qty     : shares to trade, always a multiple of lot_size (0 if blocked)
          reason  : block reason string (empty when allowed)
        """
        lot_size = max(1, lot_size)

        # Resolve risk fraction: Kelly (per-strategy) or fixed
        sizer = self._sizer_for(strategy_name)
        risk_pct = sizer.fraction() if sizer is not None else self._risk_per_trade_pct

        with self._lock:
            n_open   = len(self._reserved)
            reserved = sum(ep * q for ep, q in self._reserved.values())

            # Guard 1: max concurrent positions
            if n_open >= self._max_positions:
                return False, 0, f"max_positions={self._max_positions} reached ({n_open} open)"

            # Guard 2: entry above stop
            risk_per_share = entry_price - stop_price
            if risk_per_share <= 0:
                return False, 0, f"entry_price ({entry_price}) <= stop_price ({stop_price})"

            # Guard 3: available capital
            available = self._initial_capital + self._pnl_paper - reserved
            if available <= 0:
                return False, 0, "no available capital"

            # Qty from risk fraction (fixed or Kelly), rounded down to board lot
            risk_notional = available * risk_pct
            raw_qty = math.floor(risk_notional / risk_per_share)
            qty = (raw_qty // lot_size) * lot_size
            qty = max(lot_size, qty)   # at least one lot

            # Guard 4: max exposure cap
            max_remaining_notional = (
                self._initial_capital * self._max_exposure_pct - reserved
            )
            if max_remaining_notional <= 0:
                return False, 0, "max_exposure reached"

            trade_notional = qty * entry_price
            if trade_notional > max_remaining_notional:
                # Scale down to fit exposure, keeping lot alignment
                qty = (math.floor(max_remaining_notional / entry_price) // lot_size) * lot_size
                if qty <= 0:
                    return False, 0, "trade_notional exceeds remaining exposure budget"

        mode = (
            f"kelly({'active' if sizer and sizer.is_active else 'warmup'}) "
            f"f={risk_pct:.3%}"
            if sizer is not None
            else f"fixed f={risk_pct:.3%}"
        )
        logger.debug(
            "can_open [%s] %s  qty=%d  notional=%.0f",
            strategy_name, mode, qty, qty * entry_price,
        )
        return True, qty, ""

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def reserve(
        self,
        strategy_name: str,
        code:          str,
        entry_price:   float,
        qty:           int,
    ) -> None:
        """Lock capital for an open position. Call immediately after open_position()."""
        with self._lock:
            self._reserved[(strategy_name, code)] = (entry_price, qty)
            reserved = sum(ep * q for ep, q in self._reserved.values())

        logger.info(
            "CAPITAL reserve [%s] %s  qty=%d  notional=%.0f  "
            "total_reserved=%.0f  avail=%.0f",
            strategy_name, code, qty, entry_price * qty,
            reserved,
            self._initial_capital + self._pnl_futu - reserved,
        )

    def release(
        self,
        strategy_name: str,
        code:          str,
        exit_price:    float,
    ) -> None:
        """
        Free reserved capital and book realized P&L.
        Call after a position closes (stop / tp / time_stop / force-close).
        """
        with self._lock:
            entry = self._reserved.pop((strategy_name, code), None)
            if entry is None:
                return
            entry_price, qty = entry
            pnl = (exit_price - entry_price) * qty
            self._pnl_paper += pnl
            realized = self._pnl_paper

        logger.info(
            "CAPITAL release [%s] %s  qty=%d  pnl=%+.0f  "
            "realized_total=%+.0f  avail=%.0f",
            strategy_name, code, qty, pnl, realized, self.available_capital,
        )

    # ── Status ────────────────────────────────────────────────────────────────

    def kelly_summary_lines(self) -> List[str]:
        """One summary line per strategy that has a Kelly sizer."""
        return [s.summary_line() for s in self._sizers.values()]

    def summary_line(self) -> str:
        """One-line status string for heartbeat logs."""
        kelly_part = ""
        if self._kelly_enabled and self._sizers:
            parts = []
            for s in self._sizers.values():
                m = s.metrics()
                status = "active" if m["status"] == "active" else f"warmup({m['n']})"
                parts.append(f"{m['strategy']}:{status} f={m['kelly_f']:.2%}")
            kelly_part = "  kelly[" + "  ".join(parts) + "]"
        return (
            f"capital: init={self._initial_capital:.0f}  "
            f"avail={self.available_capital:.0f}  "
            f"reserved={self.reserved_notional:.0f}  "
            f"pnl_paper={self._pnl_paper:+.0f}  "
            f"pnl_futu={self._pnl_futu:+.0f}  "
            f"pos={self.open_count}/{self._max_positions}"
            f"{kelly_part}"
        )
