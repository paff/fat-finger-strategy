"""
Paper Trading Framework — Kelly Criterion Position Sizer

Computes the optimal risk fraction per trade from live trade history using
the Kelly Criterion, then scales it by a safety multiplier (half-Kelly by default).

Formula
-------
Given a rolling window of closed trades:

    p = win rate  (fraction of trades with net_ret_pct > 0)
    q = 1 − p
    b = avg_win_pct / avg_loss_pct   (odds ratio)

    full Kelly  f* = (p·b − q) / b  =  p − q/b
    used Kelly  f  = f* × kelly_fraction           (default 0.5 → half-Kelly)
    clamped     f  = clamp(f, min_risk_pct, max_risk_pct)

Behaviour
---------
* **Warmup phase** (< min_trades): returns `fallback_pct` unchanged.
* **Negative edge** (f* ≤ 0): clamps to `min_risk_pct` (don't quit, but size tiny).
* **All wins / all losses**: edge-case guards prevent ZeroDivisionError.
* **Rolling window**: only the most recent `lookback` trades influence the fraction,
  so the sizer adapts to changing market regimes.

One KellySizer instance is maintained per strategy name inside CapitalManager.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Deque, Dict, List, Optional

logger = logging.getLogger("pt.kelly")


class KellySizer:
    """
    Rolling Kelly Criterion calculator for one strategy.

    Parameters
    ----------
    kelly_fraction : safety multiplier on full Kelly (0.5 = half-Kelly)
    min_trades     : trades required before switching from fallback to Kelly
    lookback       : max trades kept in rolling window
    max_risk_pct   : absolute cap on the returned fraction (e.g. 0.05 = 5%)
    min_risk_pct   : floor — never bet less than this (e.g. 0.002 = 0.2%)
    fallback_pct   : fraction used during warmup (should match CapitalManager.risk_per_trade_pct)
    """

    def __init__(
        self,
        strategy_name:  str,
        kelly_fraction: float = 0.5,
        min_trades:     int   = 20,
        lookback:       int   = 50,
        max_risk_pct:   float = 0.05,
        min_risk_pct:   float = 0.002,
        fallback_pct:   float = 0.01,
    ) -> None:
        self._name           = strategy_name
        self._kelly_fraction = kelly_fraction
        self._min_trades     = min_trades
        self._max_risk_pct   = max_risk_pct
        self._min_risk_pct   = min_risk_pct
        self._fallback_pct   = fallback_pct

        self._lock:    threading.Lock      = threading.Lock()
        self._history: Deque[float]        = deque(maxlen=lookback)

    # ── Data ingestion ────────────────────────────────────────────────────────

    def record(self, net_ret_pct: float) -> None:
        """Feed a closed trade's net return (percent, e.g. 1.62 for +1.62%)."""
        with self._lock:
            self._history.append(net_ret_pct)

    # ── Kelly fraction ────────────────────────────────────────────────────────

    def fraction(self) -> float:
        """
        Current risk fraction to use for position sizing.

        Returns fallback_pct during warmup.  Once min_trades is reached,
        returns the half-Kelly (or kelly_fraction-Kelly) estimate, clamped
        to [min_risk_pct, max_risk_pct].
        """
        with self._lock:
            history = list(self._history)

        if len(history) < self._min_trades:
            return self._fallback_pct

        wins   = [r for r in history if r > 0]
        losses = [r for r in history if r <= 0]
        n      = len(history)

        # Edge cases: all wins or all losses — unreliable statistics
        if not wins or not losses:
            return self._fallback_pct

        p = len(wins) / n
        q = 1.0 - p
        avg_win  = sum(wins)   / len(wins)
        avg_loss = abs(sum(losses) / len(losses))

        if avg_loss == 0:
            return self._max_risk_pct

        b = avg_win / avg_loss               # odds ratio
        full_kelly = (p * b - q) / b         # = p − q/b

        if full_kelly <= 0:
            # Negative edge — strategy is losing money; use minimum size
            logger.warning(
                "[%s] Kelly f*=%.3f (negative edge). "
                "win_rate=%.1f%% odds=%.2f. Using min_risk=%.2f%%.",
                self._name, full_kelly, p * 100, b, self._min_risk_pct * 100,
            )
            return self._min_risk_pct

        f = full_kelly * self._kelly_fraction
        f = max(self._min_risk_pct, min(self._max_risk_pct, f))
        return f

    # ── Status ────────────────────────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        """True once min_trades have been recorded (Kelly is live)."""
        with self._lock:
            return len(self._history) >= self._min_trades

    @property
    def trade_count(self) -> int:
        with self._lock:
            return len(self._history)

    def metrics(self) -> Dict:
        """Full Kelly metrics dict for logging / status lines."""
        with self._lock:
            history = list(self._history)

        n = len(history)
        if n == 0:
            return {
                "strategy": self._name, "n": 0,
                "status": "warmup", "kelly_f": self._fallback_pct,
            }

        wins   = [r for r in history if r > 0]
        losses = [r for r in history if r <= 0]
        p      = len(wins) / n if n else 0.0

        avg_win  = sum(wins)   / len(wins)   if wins   else 0.0
        avg_loss = abs(sum(losses) / len(losses)) if losses else 0.0
        b        = avg_win / avg_loss if avg_loss > 0 else 0.0
        full_k   = (p * b - (1 - p)) / b if b > 0 else 0.0

        return {
            "strategy":   self._name,
            "n":          n,
            "status":     "active" if n >= self._min_trades else "warmup",
            "win_rate":   round(p, 4),
            "avg_win":    round(avg_win,  4),
            "avg_loss":   round(avg_loss, 4),
            "odds_ratio": round(b,        4),
            "full_kelly": round(full_k,   4),
            "kelly_f":    round(self.fraction(), 4),
        }

    def summary_line(self) -> str:
        m = self.metrics()
        if m["status"] == "warmup":
            return (
                f"kelly[{self._name}] warmup {m['n']}/{self._min_trades}  "
                f"f={self._fallback_pct:.2%}(fixed)"
            )
        return (
            f"kelly[{self._name}] n={m['n']}  "
            f"wr={m['win_rate']:.1%}  b={m['odds_ratio']:.2f}  "
            f"f*={m['full_kelly']:.2%}  f={m['kelly_f']:.2%}"
        )
