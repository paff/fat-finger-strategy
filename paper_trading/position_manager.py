"""
Paper Trading Framework — Multi-Strategy Virtual Position Manager

Positions are keyed on (strategy_name, stock_code).  This allows multiple
strategies to hold positions in the same stock simultaneously.

One trade maximum per (strategy, code) per session date.
Exits: stop → TP → time-stop  (priority order, per bar).
State persists atomically to JSON after every change.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .config import STATE_FILE
from .models import PaperPosition, PaperTrade, SignalEvent

logger = logging.getLogger("pt.positions")

_Key = Tuple[str, str]   # (strategy_name, stock_code)


class PositionManager:
    """Thread-safe virtual position state machine for multiple strategies."""

    def __init__(
        self,
        round_trip_cost:   float,
        time_stop_bars:    int,
        max_loss_pct:      float = 0.0,
        state_file:        str   = STATE_FILE,
    ) -> None:
        self._cost           = round_trip_cost
        self._time_stop      = time_stop_bars
        self._max_loss_pct   = max_loss_pct   # 0 = disabled
        self._state_file     = state_file
        self._lock           = threading.Lock()
        self._positions:       Dict[_Key, PaperPosition] = {}
        self._last_trade_date: Dict[_Key, str]           = {}
        self._session_date   = datetime.now().strftime("%Y-%m-%d")
        os.makedirs(os.path.dirname(state_file), exist_ok=True)

    # ── Persistence ───────────────────────────────────────────────────────────

    def load_state(self) -> None:
        if not os.path.exists(self._state_file):
            logger.info("No state file — starting clean.")
            return
        try:
            with open(self._state_file, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("State file unreadable (%s) — starting clean.", exc)
            return

        if data.get("session_date") != self._session_date:
            logger.info("Stale state file (%s) — discarding.", data.get("session_date"))
            return

        with self._lock:
            for raw_key, d in data.get("open_positions", {}).items():
                strat, code = raw_key.split("|", 1)
                self._positions[(strat, code)] = PaperPosition.from_dict(d)
            for raw_key, date in data.get("last_trade_date", {}).items():
                strat, code = raw_key.split("|", 1)
                self._last_trade_date[(strat, code)] = date

        logger.info("Restored %d open position(s).", len(self._positions))

    def save_state(self) -> None:
        with self._lock:
            pos_snap  = {f"{k[0]}|{k[1]}": v.to_dict() for k, v in self._positions.items()}
            date_snap = {f"{k[0]}|{k[1]}": v for k, v in self._last_trade_date.items()}

        payload = {
            "schema_version":  1,
            "saved_at":        datetime.now().isoformat(),
            "session_date":    self._session_date,
            "open_positions":  pos_snap,
            "last_trade_date": date_snap,
        }
        tmp = self._state_file + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, self._state_file)
        except OSError as exc:
            logger.error("Failed to save state: %s", exc)

    # ── Position lifecycle ────────────────────────────────────────────────────

    def open_position(
        self,
        strategy_name: str,
        code:          str,
        signal:        SignalEvent,
    ) -> Optional[PaperPosition]:
        """Open a virtual position.  Returns None if already in trade or traded today."""
        key = (strategy_name, code)
        with self._lock:
            if key in self._positions:
                return None
            if self._last_trade_date.get(key) == self._session_date:
                return None
            pos = PaperPosition(
                strategy_name=strategy_name,
                stock_code=code,
                entry_time=signal.bar_time,
                entry_price=signal.entry_price,
                stop_price=signal.stop_price,
                tp_price=signal.tp_price,
                bars_since_entry=0,
                metadata=signal.metadata,
            )
            self._positions[key] = pos

        logger.info(
            "OPEN  [%s] %s  entry=%.4f  stop=%.4f  tp=%.4f",
            strategy_name, code, signal.entry_price, signal.stop_price, signal.tp_price,
        )
        self.save_state()
        return pos

    def update_position(
        self,
        strategy_name: str,
        code:          str,
        bar:           dict,
        bar_time:      str,
    ) -> Optional[PaperTrade]:
        """
        Advance one bar.  Checks stop → TP → time-stop.
        Returns a closed PaperTrade if an exit triggered, else None.
        bar keys: high, low, close
        """
        key = (strategy_name, code)
        with self._lock:
            pos = self._positions.get(key)
            if pos is None:
                return None

            pos.bars_since_entry += 1
            lo = float(bar["low"])
            hi = float(bar["high"])
            cl = float(bar["close"])

            exit_px     = 0.0
            exit_reason = ""

            # Hard loss cap: checked first so a gap-down past the structural
            # stop still triggers a close (prevents >max_loss_pct drawdowns).
            if self._max_loss_pct > 0:
                loss_cap_px = pos.entry_price * (1.0 - self._max_loss_pct)
                if lo <= loss_cap_px:
                    exit_px, exit_reason = loss_cap_px, "loss_cap"

            if not exit_reason:
                if lo <= pos.stop_price:
                    exit_px, exit_reason = pos.stop_price, "stop"
                elif hi >= pos.tp_price:
                    exit_px, exit_reason = pos.tp_price, "tp"
                elif pos.bars_since_entry >= self._time_stop:
                    exit_px, exit_reason = cl, "time_stop"

            if not exit_reason:
                return None

            gross = (exit_px - pos.entry_price) / pos.entry_price
            net   = gross - self._cost

            # Clamp exit_time: QUOTE ticks can carry stale update_time that
            # predates the K_1M bar's time_key used as entry_time, producing
            # negative hold durations (NEG_HOLD_TIME bug, ~19% of trades).
            exit_time = (
                max(bar_time, pos.entry_time)
                if bar_time and pos.entry_time
                else bar_time
            )

            trade = PaperTrade(
                strategy_name=pos.strategy_name,
                stock_code=pos.stock_code,
                entry_time=pos.entry_time,
                exit_time=exit_time,
                entry_price=pos.entry_price,
                exit_price=exit_px,
                stop_price=pos.stop_price,
                tp_price=pos.tp_price,
                exit_reason=exit_reason,
                gross_ret_pct=round(gross * 100, 4),
                net_ret_pct=round(net * 100, 4),
                session_date=self._session_date,
                metadata=pos.metadata,
            )
            del self._positions[key]
            self._last_trade_date[key] = self._session_date

        logger.info(
            "CLOSE [%s] %s  %s  px=%.4f  net=%.3f%%",
            strategy_name, code, exit_reason, exit_px, trade.net_ret_pct,
        )
        self.save_state()
        return trade

    def force_close_all(
        self,
        last_prices: Dict[str, float],
        bar_time:    str,
    ) -> List[PaperTrade]:
        """Force-close all open positions at EOD using last known prices."""
        trades = []
        with self._lock:
            keys = list(self._positions.keys())

        for key in keys:
            strat, code = key
            price = last_prices.get(code, 0.0)
            if price <= 0:
                logger.warning("No last price for %s [%s] — skipping.", code, strat)
                continue
            with self._lock:
                pos = self._positions.pop(key, None)
                if pos is None:
                    continue
                self._last_trade_date[key] = self._session_date

            gross = (price - pos.entry_price) / pos.entry_price
            net   = gross - self._cost
            # Same clamp for force-close (entry_time guard, consistent with update_position).
            force_exit_time = (
                max(bar_time, pos.entry_time)
                if bar_time and pos.entry_time
                else bar_time
            )
            trades.append(PaperTrade(
                strategy_name=pos.strategy_name,
                stock_code=pos.stock_code,
                entry_time=pos.entry_time,
                exit_time=force_exit_time,
                entry_price=pos.entry_price,
                exit_price=price,
                stop_price=pos.stop_price,
                tp_price=pos.tp_price,
                exit_reason="time_stop",
                gross_ret_pct=round(gross * 100, 4),
                net_ret_pct=round(net * 100, 4),
                session_date=self._session_date,
                metadata=pos.metadata,
            ))
            logger.info("FORCE-CLOSE [%s] %s  px=%.4f  net=%.3f%%", strat, code, price, net * 100)

        self.save_state()
        return trades

    # ── Queries ───────────────────────────────────────────────────────────────

    def has_open(self, strategy_name: str, code: str) -> bool:
        with self._lock:
            return (strategy_name, code) in self._positions

    def traded_today(self, strategy_name: str, code: str) -> bool:
        with self._lock:
            return self._last_trade_date.get((strategy_name, code)) == self._session_date

    def open_count(self, strategy_name: Optional[str] = None) -> int:
        with self._lock:
            if strategy_name is None:
                return len(self._positions)
            return sum(1 for k in self._positions if k[0] == strategy_name)

    def open_positions(self) -> List[PaperPosition]:
        """Return a snapshot of all open positions (used by engine to replay capital reserves)."""
        with self._lock:
            return list(self._positions.values())
