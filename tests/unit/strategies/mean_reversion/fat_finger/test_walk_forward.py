"""
Unit Tests — strategies/mean_reversion/fat_finger/walk_forward.py
=================================================================
Covers:
    SimulateIntradayTrades — tp exit, stop exit, time-stop exit,
                             no-fill (TTL expired), overlapping-trade suppression,
                             EOD force-exit (never carry overnight)

All tests use synthetic DataFrames — no FUTU / DuckDB dependency.

Run:
    pytest tests/unit/strategies/mean_reversion/fat_finger/test_walk_forward.py -v
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

# ── Project root on path ──────────────────────────────────────────────────────
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")
    ),
)

from strategies.mean_reversion.fat_finger.config import (
    ENTRY_ALPHA, STOP_BUFFER_PCT, TP_R_MULTIPLE,
    TTL_BARS, TIME_STOP_BARS, ROUND_TRIP_COST,
)
from strategies.mean_reversion.fat_finger.walk_forward import simulate_intraday_trades


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def _entry_tp_stop(shock_low: float):
    entry = shock_low * (1.0 + ENTRY_ALPHA)
    stop  = shock_low * (1.0 - STOP_BUFFER_PCT)
    risk  = entry - stop
    tp    = entry + TP_R_MULTIPLE * risk
    return entry, tp, stop


def _make_df(
    n: int,
    base: float = 100.0,
    shock_at: int = 5,
    shock_low_val: float = 91.0,
    hi_after: float | None = None,
    lo_after: float | None = None,
    date: str = "2022-01-03",
) -> pd.DataFrame:
    """
    Single-day df with shock_low set at shock_at.
    hi_after / lo_after override high/low for bars strictly after shock_at.
    Fill model: walk_forward scans bars [shock_at+1 .. shock_at+TTL_BARS] for
    low <= entry.  Set lo_after <= entry to guarantee a fill at shock_at+1.
    """
    entry, _, _ = _entry_tp_stop(shock_low_val)
    rows = []
    for i in range(n):
        after = i > shock_at
        hi = hi_after if (hi_after is not None and after) else base + 0.1
        lo = lo_after if (lo_after is not None and after) else base - 0.1
        rows.append({
            "time_key":  f"{date} 09:{i:02d}:00",
            "open":      base,
            "high":      hi,
            "low":       lo,
            "close":     base,
            "shock_low": shock_low_val if i == shock_at else float("nan"),
        })
    return pd.DataFrame(rows)


def _make_two_day_df(
    day1_bars:     int   = 10,
    day2_bars:     int   = 10,
    base:          float = 100.0,
    shock_at:      int   = 5,
    shock_low_val: float = 91.0,
    hi_after:      float | None = None,
    lo_after:      float | None = None,
) -> pd.DataFrame:
    """df spanning two trading days; shock on day 1."""
    rows = []
    for i in range(day1_bars):
        after = i > shock_at
        hi = hi_after if (hi_after is not None and after) else base + 0.1
        lo = lo_after if (lo_after is not None and after) else base - 0.1
        rows.append({
            "time_key":  f"2022-01-03 09:{i:02d}:00",
            "open":      base, "high": hi, "low": lo, "close": base,
            "shock_low": shock_low_val if i == shock_at else float("nan"),
        })
    for i in range(day2_bars):
        rows.append({
            "time_key":  f"2022-01-04 09:{i:02d}:00",
            "open":      base, "high": base + 0.1, "low": base - 0.1, "close": base,
            "shock_low": float("nan"),
        })
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# SimulateIntradayTrades
# ═════════════════════════════════════════════════════════════════════════════

class TestSimulateIntradayTrades:

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame(columns=["time_key", "open", "high", "low", "close", "shock_low"])
        result = simulate_intraday_trades(df, pd.Index([]))
        assert result == []

    def test_no_shock_indices_returns_empty(self):
        df = _make_df(n=30, shock_at=5, shock_low_val=91.0)
        result = simulate_intraday_trades(df, pd.Index([]))
        assert result == []

    def test_tp_exit(self):
        """Fill within TTL, TP hit → exit_reason == 'tp', net_ret > 0."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        df = _make_df(
            n=60, shock_at=5, shock_low_val=shock_low_val,
            lo_after=stop + 0.1,  # fills (lo <= entry) but won't trigger stop (lo > stop)
            hi_after=tp + 1.0,    # TP hit at bar 7
        )
        result = simulate_intraday_trades(df, pd.Index([5]))
        assert len(result) == 1
        assert result[0].exit_reason == "tp"
        assert result[0].net_ret > 0

    def test_stop_exit(self):
        """Fill within TTL, stop hit → exit_reason == 'stop', net_ret < 0."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        df = _make_df(
            n=60, shock_at=5, shock_low_val=shock_low_val,
            lo_after=stop - 1.0,    # fills AND hits stop at bar 6
            hi_after=tp - 1.0,      # never hits TP
        )
        result = simulate_intraday_trades(df, pd.Index([5]))
        assert len(result) == 1
        assert result[0].exit_reason == "stop"
        assert result[0].net_ret < 0

    def test_no_fill_within_ttl_skipped(self):
        """If low never reaches entry within TTL_BARS, no trade recorded."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        # lo_after is well above entry → no fill
        df = _make_df(
            n=60, shock_at=5, shock_low_val=shock_low_val,
            lo_after=entry + 5.0,
            hi_after=tp - 1.0,
        )
        result = simulate_intraday_trades(df, pd.Index([5]))
        assert result == []

    def test_time_stop_exit(self):
        """Fill OK, neither TP nor stop hit within TIME_STOP_BARS → time_stop."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        n = TIME_STOP_BARS + 20
        df = _make_df(
            n=n, base=entry + 0.5,
            shock_at=0, shock_low_val=shock_low_val,
            lo_after=entry - 0.1,       # fill at bar 1
            hi_after=entry + 0.5 + 0.1, # between stop and TP
        )
        df.at[0, "shock_low"] = shock_low_val
        result = simulate_intraday_trades(df, pd.Index([0]))
        assert len(result) == 1
        assert result[0].exit_reason == "time_stop"

    def test_overlapping_trade_suppressed(self):
        """Second shock inside an open trade window must be skipped."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        df = _make_df(
            n=80, shock_at=5, shock_low_val=shock_low_val,
            lo_after=stop + 0.1,  # fills without triggering stop
            hi_after=tp + 1.0,    # TP hit
        )
        # Second shock at bar 7 — inside the TP-exit bar window
        df.at[7, "shock_low"] = shock_low_val

        result = simulate_intraday_trades(df, pd.Index([5, 7]))
        assert len(result) == 1
        assert result[0].exit_reason == "tp"

    # ── EOD force-exit ────────────────────────────────────────────────────────

    def test_eod_force_exit_reason(self):
        """Fill late day 1; TIME_STOP_BARS overflows to day 2 → eod_force."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        df = _make_two_day_df(
            day1_bars=10, day2_bars=10,
            shock_at=5, shock_low_val=shock_low_val,
            lo_after=stop + 0.1,  # fills (lo <= entry) but won't trigger stop
            hi_after=tp - 1.0,    # never hits TP
        )
        result = simulate_intraday_trades(df, pd.Index([5]))
        assert len(result) == 1
        assert result[0].exit_reason == "eod_force"

    def test_eod_force_exit_price_is_last_day1_close(self):
        """Exit price must equal close of the last bar of day 1."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)
        eod_close = 95.5

        rows = []
        day1_bars = 10
        for i in range(day1_bars):
            after = i > 5
            lo = stop + 0.1 if after else 100.0 - 0.1   # fills without stop trigger
            hi = tp - 1.0   if after else 100.0 + 0.1   # never TP
            cl = eod_close   if i == day1_bars - 1 else 100.0
            rows.append({
                "time_key":  f"2022-01-03 09:{i:02d}:00",
                "open": 100.0, "high": hi, "low": lo, "close": cl,
                "shock_low": shock_low_val if i == 5 else float("nan"),
            })
        for i in range(5):
            rows.append({
                "time_key":  f"2022-01-04 09:{i:02d}:00",
                "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0,
                "shock_low": float("nan"),
            })
        df = pd.DataFrame(rows)

        result = simulate_intraday_trades(df, pd.Index([5]))
        assert len(result) == 1
        assert result[0].exit_reason == "eod_force"
        assert abs(result[0].exit_price - eod_close) < 1e-6

    def test_eod_force_does_not_block_next_day_trade(self):
        """After eod_force, a shock on day 2 must produce a new independent trade."""
        shock_low_val = 91.0
        entry, tp, stop = _entry_tp_stop(shock_low_val)

        rows = []
        # day 1: shock at bar 5, fill at bar 6, no TP/stop → eod_force at bar 9
        for i in range(10):
            after = i > 5
            lo = stop + 0.1 if after else 100.0 - 0.1   # fills without stop trigger
            hi = tp - 1.0   if after else 100.0 + 0.1   # never TP
            rows.append({
                "time_key":  f"2022-01-03 09:{i:02d}:00",
                "open": 100.0, "high": hi, "low": lo, "close": 100.0,
                "shock_low": shock_low_val if i == 5 else float("nan"),
            })
        # day 2: shock at bar 0 (index 10), fill at bar 1 (index 11), TP hit at bar 1
        for i in range(10):
            rows.append({
                "time_key":  f"2022-01-04 09:{i:02d}:00",
                "open": 100.0,
                "high": tp + 1.0  if i > 0 else 100.1,
                "low":  stop + 0.1 if i > 0 else 100.0 - 0.1,  # fills without stop trigger
                "close": 100.0,
                "shock_low": shock_low_val if i == 0 else float("nan"),
            })
        df = pd.DataFrame(rows)

        result = simulate_intraday_trades(df, pd.Index([5, 10]))
        assert len(result) == 2
        assert result[0].exit_reason == "eod_force"
        assert result[1].exit_reason == "tp"
