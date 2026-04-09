"""
Paper Trading Framework — Per-Strategy Performance Monitor

Tracks live metrics per strategy and compares against each strategy's
declared baseline (win_rate, ev_pct from BaseStrategy properties).
Emits warnings when metrics diverge materially.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Dict, List

from .models import PaperTrade, SessionStats

logger = logging.getLogger("pt.perf")

_DRIFT_WIN_RATE_PP = 0.10   # alert threshold: >10pp below baseline
_DRIFT_EV_FRACTION = 0.50   # alert threshold: <50% of baseline EV
_MIN_SAMPLE        = 20     # minimum trades before alerts fire


class StrategyMonitor:
    """Tracks metrics for a single strategy."""

    def __init__(
        self,
        strategy_name:    str,
        baseline_win_rate: float,
        baseline_ev_pct:  float,
    ) -> None:
        self.name              = strategy_name
        self._baseline_wr      = baseline_win_rate
        self._baseline_ev      = baseline_ev_pct
        self._lock             = threading.Lock()
        self._trades: List[PaperTrade] = []
        self._n_signals:  int  = 0

    def record_signal(self) -> None:
        with self._lock:
            self._n_signals += 1

    def update(self, trade: PaperTrade) -> None:
        with self._lock:
            self._trades.append(trade)
            n = len(self._trades)
        logger.info(
            "[%s] trade #%d  %s  %s  net=%.3f%%",
            self.name, n, trade.stock_code, trade.exit_reason, trade.net_ret_pct,
        )
        if n >= _MIN_SAMPLE and n % 5 == 0:
            for w in self._check_divergence():
                logger.warning(w)

    def _check_divergence(self) -> List[str]:
        with self._lock:
            trades = list(self._trades)
        n = len(trades)
        if n < _MIN_SAMPLE:
            return []
        wr  = sum(1 for t in trades if t.net_ret_pct > 0) / n
        ev  = sum(t.net_ret_pct for t in trades) / n
        out = []
        if wr < self._baseline_wr - _DRIFT_WIN_RATE_PP:
            out.append(
                f"[{self.name}] WIN RATE DRIFT: {wr:.1%} vs baseline {self._baseline_wr:.1%} "
                f"after {n} trades."
            )
        if ev < self._baseline_ev * _DRIFT_EV_FRACTION:
            out.append(
                f"[{self.name}] EV DRIFT: {ev:.3f}% vs baseline {self._baseline_ev:.3f}% "
                f"after {n} trades."
            )
        return out

    def get_stats(self, session_date: str = "") -> SessionStats:
        with self._lock:
            trades  = list(self._trades)
            signals = self._n_signals
        n = len(trades)
        n_wins       = sum(1 for t in trades if t.net_ret_pct > 0)
        n_losses     = sum(1 for t in trades if t.exit_reason == "stop")
        n_time_stops = sum(1 for t in trades if t.exit_reason == "time_stop")
        wr  = n_wins / n if n else 0.0
        ev  = sum(t.net_ret_pct for t in trades) / n if n else 0.0
        return SessionStats(
            strategy_name=self.name,
            session_date=session_date or datetime.now().strftime("%Y-%m-%d"),
            n_signals=signals,
            n_trades=n,
            n_wins=n_wins,
            n_losses=n_losses,
            n_time_stops=n_time_stops,
            win_rate=wr,
            avg_ev_pct=ev,
            vs_baseline_win_rate=wr - self._baseline_wr,
            vs_baseline_ev_pct=ev - self._baseline_ev,
        )

    def print_summary(self, session_date: str = "") -> None:
        s = self.get_stats(session_date)
        sep = "-" * 60
        print(sep)
        print(f"  [{s.strategy_name}]  {s.session_date}")
        print(sep)
        print(f"  Signals  : {s.n_signals}")
        print(f"  Trades   : {s.n_trades}  (W={s.n_wins}  L={s.n_losses}  T={s.n_time_stops})")
        if s.n_trades:
            sign = "+" if s.vs_baseline_win_rate >= 0 else ""
            print(f"  Win rate : {s.win_rate:.1%}  (baseline {self._baseline_wr:.1%},  "
                  f"{sign}{s.vs_baseline_win_rate*100:.1f}pp)")
            sign = "+" if s.vs_baseline_ev_pct >= 0 else ""
            print(f"  Avg EV   : {s.avg_ev_pct:.3f}%  (baseline {self._baseline_ev:.3f}%,  "
                  f"{sign}{s.vs_baseline_ev_pct:.3f}pp)")
        print(sep)


class PerformanceMonitor:
    """Aggregates StrategyMonitor instances for all running strategies."""

    def __init__(self) -> None:
        self._monitors: Dict[str, StrategyMonitor] = {}

    def register(self, name: str, baseline_wr: float, baseline_ev: float) -> None:
        self._monitors[name] = StrategyMonitor(name, baseline_wr, baseline_ev)

    def record_signal(self, strategy_name: str) -> None:
        m = self._monitors.get(strategy_name)
        if m:
            m.record_signal()

    def update(self, trade: PaperTrade) -> None:
        m = self._monitors.get(trade.strategy_name)
        if m:
            m.update(trade)

    def get_all_stats(self, session_date: str = "") -> List[SessionStats]:
        return [m.get_stats(session_date) for m in self._monitors.values()]

    def print_all_summaries(self, session_date: str = "") -> None:
        for m in self._monitors.values():
            m.print_summary(session_date)
