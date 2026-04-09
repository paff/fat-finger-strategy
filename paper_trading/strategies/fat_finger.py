"""
Paper Trading Strategy Adapter — Fat Finger (守株待兔)

Wraps the existing fat-finger signal logic into the BaseStrategy interface.

Subscription plan:
    k1m_codes    All stocks from fat_finger_historical_all.csv  (~541 stocks)
    quote_codes  Top stocks from hit_rate_screener_results.csv  (~165 stocks)

Signal: rolling W-min drop ≥ 4.37% on 1-min bars → standing limit entry.
Calls detect_shocks() from strategies.mean_reversion.fat_finger.walk_forward
verbatim — same function used in the backtest.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import pandas as pd

from ..base_strategy import BaseStrategy
from ..models import SignalEvent

logger = logging.getLogger("pt.strategy.fat_finger")

# ── Import signal logic from the existing strategy module ─────────────────────
from strategies.mean_reversion.fat_finger.walk_forward import detect_shocks
from strategies.mean_reversion.fat_finger.config import (
    THRESHOLD_PCT,
    ENTRY_ALPHA,
    STOP_BUFFER_PCT,
    TP_R_MULTIPLE,
)

# ── Watchlist CSVs ────────────────────────────────────────────────────────────
SUBSCRIPTION_CSV = os.path.join("data", "historical", "csv", "fat_finger_historical_all.csv")
TRADING_CSV      = os.path.join("data", "historical", "csv", "processed", "hit_rate_screener_results.csv")

# Stocks excluded from trading due to consistently negative real-trading EV.
# (See docs/TODO.md — real paper-trading performance, not backtest EV.)
BLACKLISTED_CODES: frozenset = frozenset({"HK.00135", "HK.02145", "HK.01112"})

# Backtest baseline (Top 10 stocks, from MC report)
_BASELINE_WIN_RATE = 0.89
_BASELINE_EV_PCT   = 1.35


def _load_subscription_universe(path: str) -> List[str]:
    import pandas as pd
    if not os.path.exists(path):
        logger.warning("Subscription CSV not found: %s — skipping broad universe.", path)
        return []
    df = pd.read_csv(path)
    codes = df["stock_code"].dropna().astype(str).str.strip().tolist()
    codes = list(dict.fromkeys(codes))
    logger.info("Fat finger: loaded %d subscription codes from %s", len(codes), path)
    return codes


def _load_trading_watchlist(path: str) -> Dict[str, int]:
    import pandas as pd
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Trading watchlist not found: {path}\n"
            "Run: python -m strategies.mean_reversion.fat_finger.hit_rate_screener"
        )
    df = pd.read_csv(path)
    result = {
        str(row["stock_code"]).strip(): int(row["best_W_min"])
        for _, row in df.iterrows()
        if pd.notna(row.get("stock_code")) and pd.notna(row.get("best_W_min"))
    }
    logger.info("Fat finger: loaded %d trading codes from %s", len(result), path)
    return result


class FatFingerStrategy(BaseStrategy):
    """
    Standing-limit intraday mean-reversion strategy.
    Detects W-min rolling drops ≥ 4.37% and enters limit buy above the shock low.
    """

    def __init__(
        self,
        subscription_csv: str = SUBSCRIPTION_CSV,
        trading_csv:      str = TRADING_CSV,
    ) -> None:
        self._sub_csv    = subscription_csv
        self._trade_csv  = trading_csv
        self._trading_wl: Dict[str, int] = {}
        self._k1m:        List[str]      = []
        self._quote:      List[str]      = []
        self._loaded      = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._trading_wl = _load_trading_watchlist(self._trade_csv)
        for code in BLACKLISTED_CODES:
            if self._trading_wl.pop(code, None) is not None:
                logger.info("Fat finger: removed blacklisted code %s from trading watchlist", code)
        sub_universe     = _load_subscription_universe(self._sub_csv)

        # K_1M: union of broad universe + trading watchlist (trading first)
        seen = set(self._trading_wl.keys())
        k1m  = list(self._trading_wl.keys())
        for c in sub_universe:
            if c not in seen:
                k1m.append(c)
                seen.add(c)
        self._k1m   = k1m
        self._quote = list(self._trading_wl.keys())
        self._loaded = True

    # ── BaseStrategy interface ────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "fat_finger"

    @property
    def k1m_codes(self) -> List[str]:
        self._ensure_loaded()
        return self._k1m

    @property
    def quote_codes(self) -> List[str]:
        self._ensure_loaded()
        return self._quote

    def get_window_w(self, code: str) -> int:
        self._ensure_loaded()
        return self._trading_wl.get(code, 10)

    @property
    def baseline_win_rate(self) -> float:
        return _BASELINE_WIN_RATE

    @property
    def baseline_ev_pct(self) -> float:
        return _BASELINE_EV_PCT

    def on_bar(
        self,
        code:      str,
        bar:       dict,
        window_df: pd.DataFrame,
    ) -> Optional[SignalEvent]:
        """
        Detects a fat-finger shock on the current bar and returns a SignalEvent.
        Only fires for stocks in the trading watchlist (those with calibrated W).
        """
        self._ensure_loaded()

        if code not in self._trading_wl:
            return None

        W = self._trading_wl[code]
        if len(window_df) < W + 1:
            return None

        # detect_shocks resets index to 0..n-1 internally
        shocks   = detect_shocks(window_df, W, THRESHOLD_PCT)
        last_idx = len(window_df) - 1

        if last_idx not in shocks.index:
            return None

        row       = shocks.loc[last_idx]
        shock_low = float(row["shock_low"])
        if shock_low <= 0:
            return None

        entry = shock_low * (1.0 + ENTRY_ALPHA)
        stop  = shock_low * (1.0 - STOP_BUFFER_PCT)
        risk  = max(entry - stop, 1e-8)
        tp    = entry + TP_R_MULTIPLE * risk

        return SignalEvent(
            entry_price=entry,
            stop_price=stop,
            tp_price=tp,
            bar_time=str(bar.get("time_key", "")),
            metadata={
                "shock_low": shock_low,
                "ref_close": float(row["ref_close"]),
                "drop_pct":  float(row["drop_pct"]),
                "bar_W":     W,
            },
        )
