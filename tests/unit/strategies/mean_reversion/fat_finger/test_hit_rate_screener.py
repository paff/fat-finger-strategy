"""
Unit Tests — strategies/mean_reversion/fat_finger/hit_rate_screener.py
=========================================================
Covers:
    CompoundCagr              — pure compounding + annualisation
    YearsCovered              — actual data range clipping
    SimulateStandingLimit     — fill-at-bar-i, TP exit, stop exit, time-stop exit,
                                overlapping-trade suppression
    RunPeriodStandingLimit    — shock detection pipeline + simulation integration
    ScreenOneStock            — W selection by CAGR, 252/yr compounding cap
    RunHitRateScreenerCacheOnly — cache_only flag skips uncached stocks;
                                  fetch_intraday_klines never called for uncached

All tests use synthetic DataFrames — no FUTU / DuckDB dependency.

Run:
    pytest tests/unit/strategies/mean_reversion/fat_finger/test_hit_rate_screener.py -v
"""
from __future__ import annotations

import math
import os
import sys
from typing import List
from unittest.mock import patch, MagicMock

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
    THRESHOLD_PCT, ENTRY_ALPHA, STOP_BUFFER_PCT,
    TP_R_MULTIPLE, TIME_STOP_BARS, ROUND_TRIP_COST,
    W_CANDIDATES,
)
from strategies.mean_reversion.fat_finger.hit_rate_screener import (
    _compound_cagr,
    _years_covered,
    _simulate_standing_limit,
    _run_period_standing_limit,
    _screen_one_stock,
    _fetch_and_screen_one,
    _load_earnings_cal,
    TRADING_DAYS_PER_YEAR,
)


# ═════════════════════════════════════════════════════════════════════════════
# Helpers / builders
# ═════════════════════════════════════════════════════════════════════════════

def _make_ohlcv(
    n: int,
    base: float = 100.0,
    date: str = "2022-01-03",
) -> pd.DataFrame:
    """
    Flat 1-min OHLCV DataFrame (no shocks).
    time_key format matches FUTU: 'YYYY-MM-DD HH:MM:SS'.
    """
    rows = []
    for i in range(n):
        hh = 9 + i // 60
        mm = i % 60
        rows.append({
            "time_key": f"{date} {hh:02d}:{mm:02d}:00",
            "open":     base,
            "high":     base + 0.10,
            "low":      base - 0.10,
            "close":    base,
            "volume":   10_000,
            "turnover": 1_000_000,
        })
    return pd.DataFrame(rows)


def _make_shock_df(
    n_pre:      int   = 15,
    n_post:     int   = 50,
    base:       float = 100.0,
    shock_frac: float = -0.06,      # must exceed THRESHOLD_PCT (4.37%)
    recover_to: float | None = None,
    date:       str   = "2022-01-03",
) -> pd.DataFrame:
    """
    DataFrame with one shock bar in the middle.

    Structure:
        bars [0, n_pre)   — stable at `base`
        bar  [n_pre]      — shock: close drops by shock_frac, low even lower
        bars [n_pre+1, …) — recover to base (or recover_to if specified)
    """
    if recover_to is None:
        recover_to = base

    rows = []
    idx  = 0
    for i in range(n_pre):
        hh, mm = divmod(idx, 60)
        rows.append({
            "time_key": f"{date} {9+hh:02d}:{mm:02d}:00",
            "open":  base, "high":  base + 0.1,
            "low":   base - 0.1, "close": base,
            "volume": 10_000, "turnover": 1_000_000,
        })
        idx += 1

    # shock bar
    shock_close = base * (1.0 + shock_frac)
    shock_low   = shock_close * 0.995          # low slightly below shock_close
    hh, mm = divmod(idx, 60)
    rows.append({
        "time_key": f"{date} {9+hh:02d}:{mm:02d}:00",
        "open":  base, "high":  base,
        "low":   shock_low, "close": shock_close,
        "volume": 10_000, "turnover": 1_000_000,
    })
    idx += 1

    for i in range(n_post):
        hh, mm = divmod(idx, 60)
        rows.append({
            "time_key": f"{date} {9+hh:02d}:{mm:02d}:00",
            "open":  recover_to, "high":  recover_to + 0.1,
            "low":   recover_to - 0.1, "close": recover_to,
            "volume": 10_000, "turnover": 1_000_000,
        })
        idx += 1

    return pd.DataFrame(rows)


def _make_screener_df(
    n_years:    int   = 3,
    shocks_per_year: int = 2,
    shock_frac: float = -0.06,
    base:       float = 100.0,
) -> pd.DataFrame:
    """
    Multi-year 1-min DataFrame with `shocks_per_year` shocks per year.
    Each shock is placed near the start of each calendar month, with enough
    flat bars between shocks.
    """
    all_rows: list = []
    from datetime import date, timedelta

    start_date = date(2020, 1, 3)
    shock_interval_days = max(1, int(252 / shocks_per_year))  # approx trading days

    current_day = start_date
    shocks_placed = 0
    total_shocks = n_years * shocks_per_year

    for day_offset in range(n_years * 252 + 50):
        d = start_date + timedelta(days=day_offset)
        if d.weekday() >= 5:          # skip weekends
            continue
        date_str = d.isoformat()
        is_shock_day = (shocks_placed < total_shocks and
                        day_offset % shock_interval_days == 0)

        if is_shock_day:
            chunk = _make_shock_df(
                n_pre=10, n_post=30,
                base=base, shock_frac=shock_frac,
                date=date_str,
            )
            shocks_placed += 1
        else:
            chunk = _make_ohlcv(n=40, base=base, date=date_str)

        all_rows.append(chunk)

    return pd.concat(all_rows, ignore_index=True)


# ═════════════════════════════════════════════════════════════════════════════
# CompoundCagr
# ═════════════════════════════════════════════════════════════════════════════

class TestCompoundCagr:
    def test_empty_returns_zero(self):
        assert _compound_cagr([], 1.0) == 0.0

    def test_zero_years_returns_zero(self):
        assert _compound_cagr([5.0, 5.0], 0.0) == 0.0

    def test_negative_years_returns_zero(self):
        assert _compound_cagr([5.0], -1.0) == 0.0

    def test_single_trade_one_year(self):
        # One trade of +10% net, 1 year → CAGR = 10%
        result = _compound_cagr([10.0], 1.0)
        assert abs(result - 10.0) < 1e-6

    def test_single_trade_two_years(self):
        # One trade of +10% net, 2 years → CAGR = (1.10^0.5 - 1) * 100 ≈ 4.88%
        expected = (1.10 ** 0.5 - 1.0) * 100.0
        result = _compound_cagr([10.0], 2.0)
        assert abs(result - expected) < 1e-6

    def test_two_trades_compound(self):
        # +5% then +5% → compound = 1.05^2 = 1.1025, over 1yr → CAGR = 10.25%
        result = _compound_cagr([5.0, 5.0], 1.0)
        expected = (1.05 * 1.05 - 1.0) * 100.0
        assert abs(result - expected) < 1e-6

    def test_losing_trades(self):
        # Two -2% trades → compound = 0.98^2 = 0.9604 → CAGR < 0
        result = _compound_cagr([-2.0, -2.0], 1.0)
        expected = (0.98 * 0.98 - 1.0) * 100.0
        assert result < 0.0
        assert abs(result - expected) < 1e-6

    def test_break_even(self):
        # +10% then -10% ≠ 0 (compound math); ≈ -1%
        result = _compound_cagr([10.0, -10.0], 1.0)
        # 1.10 * 0.90 = 0.99 → CAGR = -1%
        assert abs(result - (-1.0)) < 1e-6


# ═════════════════════════════════════════════════════════════════════════════
# YearsCovered
# ═════════════════════════════════════════════════════════════════════════════

class TestYearsCovered:
    def _make_df(self, dates: list) -> pd.DataFrame:
        return pd.DataFrame({"time_key": pd.Series(dates, dtype=str)})

    def test_empty_df_returns_zero(self):
        df = self._make_df([])
        assert _years_covered(df, "2022-01-01", "2022-12-31") == 0.0

    def test_no_overlap_returns_zero(self):
        df = self._make_df(["2020-01-01 09:00:00", "2020-12-31 15:00:00"])
        assert _years_covered(df, "2022-01-01", "2022-12-31") == 0.0

    def test_exact_one_year(self):
        # 365 days = ~0.999 years; should be ≥ 0.98
        df = self._make_df(["2022-01-01 09:00:00", "2022-12-31 15:00:00"])
        result = _years_covered(df, "2021-01-01", "2023-12-31")
        assert 0.95 <= result <= 1.05

    def test_clipped_to_actual_data(self):
        # Request 2016-2025 but data only exists in 2022
        df = self._make_df(["2022-06-01 09:00:00", "2022-09-30 15:00:00"])
        result = _years_covered(df, "2016-01-01", "2025-12-31")
        # Actual span: 2022-06-01 to 2022-09-30 ≈ 0.33 years
        assert 0.20 <= result <= 0.50

    def test_single_bar_minimum(self):
        # A single bar should return the minimum (1/365.25)
        df = self._make_df(["2022-01-01 09:00:00"])
        result = _years_covered(df, "2022-01-01", "2022-12-31")
        assert result == pytest.approx(1.0 / 365.25, rel=1e-3)

    def test_multi_year_span(self):
        df = self._make_df(["2020-01-01 09:00:00", "2022-12-31 15:00:00"])
        result = _years_covered(df, "2019-01-01", "2024-01-01")
        # 2020-01-01 to 2022-12-31 ≈ 3 years
        assert 2.9 <= result <= 3.1


# ═════════════════════════════════════════════════════════════════════════════
# SimulateStandingLimit
# ═════════════════════════════════════════════════════════════════════════════

class TestSimulateStandingLimit:
    """
    Build minimal df_p with shock_low, then call _simulate_standing_limit.
    df_p must already have: time_key, open, high, low, close, shock_low.
    """

    def _make_df_p(
        self,
        n: int = 60,
        base: float = 100.0,
        shock_at: int = 5,
        shock_low_val: float = 91.0,    # ~9% below base → triggers THRESHOLD_PCT
        hi_after: float | None = None,  # high of bars after shock
        lo_after: float | None = None,  # low of bars after shock
    ) -> pd.DataFrame:
        """
        Minimal pre-processed df_p (as produced inside _run_period_standing_limit).
        shock_low column is set to shock_low_val at shock_at, NaN elsewhere.
        """
        rows = []
        for i in range(n):
            hi = hi_after if (hi_after is not None and i > shock_at) else base + 0.1
            lo = lo_after if (lo_after is not None and i > shock_at) else base - 0.1
            rows.append({
                "time_key":  f"2022-01-03 09:{i:02d}:00",
                "open":      base,
                "high":      hi,
                "low":       lo,
                "close":     base,
                "shock_low": shock_low_val if i == shock_at else float("nan"),
            })
        return pd.DataFrame(rows)

    def _entry_tp_stop(self, shock_low: float):
        entry = shock_low * (1.0 + ENTRY_ALPHA)
        stop  = shock_low * (1.0 - STOP_BUFFER_PCT)
        risk  = entry - stop
        tp    = entry + TP_R_MULTIPLE * risk
        return entry, tp, stop

    def test_no_events_returns_empty(self):
        df_p = self._make_df_p()
        results = _simulate_standing_limit(df_p, [], W=1)
        assert results == []

    def test_invalid_index_skipped(self):
        # Only pass indices where shock_low is NaN (0) → should be skipped
        df_p = self._make_df_p()
        df_p["shock_low"] = 0.0          # force all shock_lows to 0
        results = _simulate_standing_limit(df_p, [5], W=1)
        assert results == []

    def test_tp_exit(self):
        """TP reached: exit_reason == 'tp', net_ret > 0."""
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        # Make bars after shock bar reach the TP
        df_p = self._make_df_p(
            n=60,
            shock_at=5,
            shock_low_val=shock_low_val,
            hi_after=tp + 1.0,    # definitely hits TP
            lo_after=stop + 1.0,  # does NOT hit stop
        )
        results = _simulate_standing_limit(df_p, [5], W=1)
        assert len(results) == 1
        net_ret, reason, _ = results[0]
        assert reason == "tp"
        expected_gross = (tp - entry) / entry
        expected_net   = (expected_gross - ROUND_TRIP_COST) * 100.0
        assert abs(net_ret - expected_net) < 0.01

    def test_stop_exit(self):
        """Stop reached: exit_reason == 'stop', net_ret < 0."""
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        df_p = self._make_df_p(
            n=60,
            shock_at=5,
            shock_low_val=shock_low_val,
            hi_after=tp - 1.0,   # does NOT hit TP
            lo_after=stop - 1.0, # definitely hits stop
        )
        results = _simulate_standing_limit(df_p, [5], W=1)
        assert len(results) == 1
        net_ret, reason, _ = results[0]
        assert reason == "stop"
        expected_gross = (stop - entry) / entry
        expected_net   = (expected_gross - ROUND_TRIP_COST) * 100.0
        assert abs(net_ret - expected_net) < 0.01

    def test_time_stop_exit(self):
        """No TP/stop within TIME_STOP_BARS → time_stop, exits at close."""
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        # flat bars — never reach TP or stop
        n = TIME_STOP_BARS + 20
        df_p = self._make_df_p(
            n=n,
            base=entry + 0.01,    # close is just above entry (between stop and tp)
            shock_at=0,
            shock_low_val=shock_low_val,
            hi_after=entry + 0.01 + 0.1,
            lo_after=entry + 0.01 - 0.1,
        )
        # Manually set shock_low on bar 0
        df_p.at[0, "shock_low"] = shock_low_val
        results = _simulate_standing_limit(df_p, [0], W=1)
        assert len(results) == 1
        _, reason, _ = results[0]
        assert reason == "time_stop"

    def test_overlapping_trade_suppressed(self):
        """
        Two shocks close together — second must be suppressed if it falls within
        the trade window of the first.
        """
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        n = 80
        df_p = self._make_df_p(
            n=n,
            shock_at=5,
            shock_low_val=shock_low_val,
            hi_after=tp + 1.0,   # first trade hits TP immediately
            lo_after=stop + 1.0,
        )
        # First trade fills at bar 5, exits TP at bar 6 → in_trade_until = 6.
        # A second shock at bar 6 satisfies 6 <= 6 → suppressed.
        df_p.at[6, "shock_low"] = shock_low_val

        results = _simulate_standing_limit(df_p, [5, 6], W=1)
        # Only one trade because bar 6 == in_trade_until
        assert len(results) == 1

    def test_multiple_independent_trades(self):
        """Shocks far apart should each produce a trade."""
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        n = 300
        rows = []
        for i in range(n):
            rows.append({
                "time_key":  f"2022-01-03 {9+i//60:02d}:{i%60:02d}:00",
                "open":      100.0,
                "high":      tp + 1.0,
                "low":       stop + 1.0,
                "close":     100.0,
                "shock_low": float("nan"),
            })
        df_p = pd.DataFrame(rows)
        # Two shocks 100 bars apart → independent
        df_p.at[10, "shock_low"]  = shock_low_val
        df_p.at[200, "shock_low"] = shock_low_val

        results = _simulate_standing_limit(df_p, [10, 200], W=1)
        assert len(results) == 2
        assert all(r[1] == "tp" for r in results)

    def test_net_return_includes_round_trip_cost(self):
        """Verify ROUND_TRIP_COST is subtracted from gross return."""
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        df_p = self._make_df_p(
            n=60, shock_at=5, shock_low_val=shock_low_val,
            hi_after=tp + 1.0,
            lo_after=stop + 1.0,
        )
        results = _simulate_standing_limit(df_p, [5], W=1)
        net_ret, _, _ = results[0]
        gross = (tp - entry) / entry * 100.0
        assert abs(net_ret - (gross - ROUND_TRIP_COST * 100.0)) < 0.01

    # ── EOD force-exit tests ──────────────────────────────────────────────────

    def _make_two_day_df_p(
        self,
        day1_bars:     int   = 10,
        day2_bars:     int   = 10,
        base:          float = 100.0,
        shock_at:      int   = 5,
        shock_low_val: float = 91.0,
        hi_after:      float | None = None,
        lo_after:      float | None = None,
    ) -> pd.DataFrame:
        """df_p spanning two trading days; shock on day 1."""
        rows = []
        for i in range(day1_bars):
            hi = hi_after if (hi_after is not None and i > shock_at) else base + 0.1
            lo = lo_after if (lo_after is not None and i > shock_at) else base - 0.1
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

    def test_eod_force_exit_reason(self):
        """Fill late day 1; TIME_STOP_BARS overflows to day 2 → must exit eod_force."""
        shock_low_val = 91.0
        entry, tp, stop = self._entry_tp_stop(shock_low_val)

        df_p = self._make_two_day_df_p(
            day1_bars=10, day2_bars=10,
            shock_at=5, shock_low_val=shock_low_val,
            hi_after=tp - 1.0,    # never hits TP
            lo_after=stop + 1.0,  # never hits stop
        )
        results = _simulate_standing_limit(df_p, [5], W=1)
        assert len(results) == 1
        _, reason, _ = results[0]
        assert reason == "eod_force"

    def test_eod_force_exit_price_is_last_day1_close(self):
        """Exit price must be close of the last bar of day 1."""
        shock_low_val = 91.0
        entry_val = shock_low_val * (1.0 + ENTRY_ALPHA)
        _, tp, stop = self._entry_tp_stop(shock_low_val)
        eod_close = 95.5

        rows = []
        day1_bars = 10
        for i in range(day1_bars):
            hi = tp - 1.0 if i > 5 else 100.1
            lo = stop + 1.0 if i > 5 else 99.9
            cl = eod_close if i == day1_bars - 1 else 100.0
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
        df_p = pd.DataFrame(rows)

        results = _simulate_standing_limit(df_p, [5], W=1)
        assert len(results) == 1
        net_ret, reason, _ = results[0]
        assert reason == "eod_force"
        expected_gross = (eod_close - entry_val) / entry_val
        expected_net   = (expected_gross - ROUND_TRIP_COST) * 100.0
        assert abs(net_ret - expected_net) < 0.01

    def test_eod_force_does_not_block_next_day_trade(self):
        """After eod_force, a shock on day 2 must produce an independent trade."""
        shock_low_val = 91.0
        _, tp, stop = self._entry_tp_stop(shock_low_val)

        rows = []
        # day 1: shock at bar 5, no TP/stop → eod_force at bar 9
        for i in range(10):
            rows.append({
                "time_key":  f"2022-01-03 09:{i:02d}:00",
                "open": 100.0,
                "high": tp - 1.0 if i > 5 else 100.1,
                "low":  stop + 1.0 if i > 5 else 99.9,
                "close": 100.0,
                "shock_low": shock_low_val if i == 5 else float("nan"),
            })
        # day 2: shock at bar 0, TP hit at bar 1
        for i in range(10):
            rows.append({
                "time_key":  f"2022-01-04 09:{i:02d}:00",
                "open": 100.0,
                "high": tp + 1.0 if i > 0 else 100.1,
                "low":  stop + 1.0,
                "close": 100.0,
                "shock_low": shock_low_val if i == 0 else float("nan"),
            })
        df_p = pd.DataFrame(rows)

        results = _simulate_standing_limit(df_p, [5, 10], W=1)
        assert len(results) == 2
        assert results[0][1] == "eod_force"
        assert results[1][1] == "tp"


# ═════════════════════════════════════════════════════════════════════════════
# RunPeriodStandingLimit
# ═════════════════════════════════════════════════════════════════════════════

class TestRunPeriodStandingLimit:
    def test_no_data_in_window_returns_empty(self):
        df = _make_ohlcv(n=50, date="2022-01-03")
        result = _run_period_standing_limit(df, W=1, start="2023-01-01", end="2023-12-31")
        assert result == []

    def test_no_shocks_returns_empty(self):
        """Flat price, no bars drop ≥ THRESHOLD_PCT."""
        df = _make_ohlcv(n=200, base=100.0, date="2022-01-03")
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert result == []

    def test_one_shock_produces_trade(self):
        """Single shock bar should produce exactly one simulated trade."""
        # shock_frac = -0.06 well exceeds THRESHOLD_PCT (4.37%)
        df = _make_shock_df(n_pre=20, n_post=50, shock_frac=-0.06, date="2022-01-03")
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert len(result) >= 1

    def test_result_is_tuple_of_three(self):
        """Each result is (net_ret_pct, exit_reason, entry_time)."""
        df = _make_shock_df(n_pre=20, n_post=50, shock_frac=-0.06, date="2022-01-03")
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert len(result) >= 1
        for item in result:
            net_ret, reason, ts = item
            assert isinstance(net_ret, float)
            assert reason in ("tp", "stop", "time_stop", "eod_force")
            assert isinstance(ts, str)

    def test_date_filter_respected(self):
        """Shocks outside the date window must not produce trades."""
        df = _make_shock_df(n_pre=5, n_post=30, shock_frac=-0.06, date="2020-06-15")
        # Window is 2022, but data is in 2020 → no trades
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert result == []

    def test_larger_W_sees_same_shock(self):
        """W=1 and W=3 should both detect a -6% single-bar shock."""
        df = _make_shock_df(n_pre=20, n_post=60, shock_frac=-0.06, date="2022-01-03")
        r1 = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        r3 = _run_period_standing_limit(df, W=3, start="2022-01-01", end="2022-12-31")
        assert len(r1) >= 1
        assert len(r3) >= 1


# ═════════════════════════════════════════════════════════════════════════════
# ScreenOneStock
# ═════════════════════════════════════════════════════════════════════════════

# Module-level shared DataFrame so all TestScreenOneStock tests reuse it
# instead of rebuilding independently. _make_screener_df is the most expensive
# fixture in this file; sharing it cuts 6 redundant builds down to 1.
_SCREEN_DF_SMALL  = None   # n_years=1, shocks_per_year=15  — general tests
_SCREEN_DF_DENSE  = None   # n_years=1, shocks_per_year=300 — cap test


def _get_screen_df_small():
    global _SCREEN_DF_SMALL
    if _SCREEN_DF_SMALL is None:
        _SCREEN_DF_SMALL = _make_screener_df(n_years=1, shocks_per_year=15, shock_frac=-0.06)
    return _SCREEN_DF_SMALL


def _get_screen_df_dense():
    global _SCREEN_DF_DENSE
    if _SCREEN_DF_DENSE is None:
        _SCREEN_DF_DENSE = _make_screener_df(n_years=1, shocks_per_year=300, shock_frac=-0.06)
    return _SCREEN_DF_DENSE


class TestScreenOneStock:
    def test_returns_none_when_no_data(self):
        df = pd.DataFrame(columns=["time_key", "open", "high", "low", "close",
                                   "volume", "turnover"])
        result = _screen_one_stock("HK.TEST", df, "2022-01-01", "2022-12-31")
        assert result is None

    def test_returns_none_when_no_shocks(self):
        """Flat price → no trades → None."""
        df = _make_ohlcv(n=200, base=100.0, date="2022-01-03")
        result = _screen_one_stock("HK.TEST", df, "2022-01-01", "2022-12-31")
        assert result is None

    def test_returns_dict_with_expected_keys(self):
        """With shocks present, result should be a dict with all expected fields."""
        result = _screen_one_stock("HK.TEST", _get_screen_df_small(),
                                   "2020-01-01", "2020-12-31")
        if result is None:
            pytest.skip("No shocks detected in synthetic data")

        expected_keys = {
            "stock_code", "best_W_min", "years_data",
            "total_shocks_per_yr", "real_hits_per_yr", "real_fraction",
            "n_trades", "n_trades_capped", "trades_per_yr",
            "win_rate", "avg_win_pct", "avg_loss_pct", "ev_per_trade_pct",
            "cagr_pct", "hurst_exp",
        }
        assert expected_keys == set(result.keys())

    def test_best_W_in_candidates(self):
        """best_W_min must be one of W_CANDIDATES."""
        result = _screen_one_stock("HK.TEST", _get_screen_df_small(),
                                   "2020-01-01", "2020-12-31")
        if result is None:
            pytest.skip("No shocks detected in synthetic data")
        assert result["best_W_min"] in W_CANDIDATES

    def test_capped_trades_not_exceed_252_per_year(self):
        """
        n_trades_capped ≤ n_years × TRADING_DAYS_PER_YEAR.

        Uses a dense-shock DataFrame (300 shocks/yr) to guarantee the 252/yr cap
        is triggered, but keeps n_years=1 to limit DataFrame size.
        """
        result = _screen_one_stock("HK.TEST", _get_screen_df_dense(),
                                   "2020-01-01", "2020-12-31")
        if result is None:
            pytest.skip("No shocks detected in synthetic data")

        max_allowed = result["years_data"] * TRADING_DAYS_PER_YEAR
        assert result["n_trades_capped"] <= math.ceil(max_allowed)

    def test_win_rate_in_valid_range(self):
        result = _screen_one_stock("HK.TEST", _get_screen_df_small(),
                                   "2020-01-01", "2020-12-31")
        if result is None:
            pytest.skip("No shocks detected in synthetic data")
        assert 0.0 <= result["win_rate"] <= 1.0

    def test_stock_code_preserved(self):
        result = _screen_one_stock("HK.99999", _get_screen_df_small(),
                                   "2020-01-01", "2020-12-31")
        if result is None:
            pytest.skip("No shocks detected in synthetic data")
        assert result["stock_code"] == "HK.99999"

    def test_selects_highest_cagr_among_w_candidates(self):
        """
        The returned row should have the highest CAGR across all tested W values.
        We verify this by running all W values manually and checking the max.
        """
        df     = _get_screen_df_small()
        start  = "2020-01-01"
        end    = "2020-12-31"
        result = _screen_one_stock("HK.TEST", df, start, end)
        if result is None:
            pytest.skip("No shocks detected in synthetic data")

        n_years   = _years_covered(df, start, end)
        best_cagr = float("-inf")
        for W in W_CANDIDATES:
            trades = _run_period_standing_limit(df, W, start, end)
            if not trades:
                continue
            nets   = [t[0] for t in trades]
            capped = nets[: int(n_years * TRADING_DAYS_PER_YEAR)]
            cagr   = _compound_cagr(capped, n_years)
            if cagr > best_cagr:
                best_cagr = cagr

        if math.isinf(best_cagr):
            pytest.skip("No W produced trades")

        assert abs(result["cagr_pct"] - round(best_cagr, 2)) < 0.01


# ═════════════════════════════════════════════════════════════════════════════
# TestNoRecoveryPreFilter
# ═════════════════════════════════════════════════════════════════════════════

class TestNoRecoveryPreFilter:
    """
    The recovery filter (RECOVERY_PCT within RECOVERY_BARS) is a descriptive
    stat only — it must NOT gate which trades are simulated.

    Aligned with the doc change: hit_rate_screener pipeline step 3b was
    corrected from "Classify real fat fingers" (implying pre-filter) to
    "Measure recovery rate... ALL shocks are traded".

    These tests enforce that invariant: even a shock that never recovers
    must produce a simulated trade in _run_period_standing_limit.
    """

    def test_non_recovering_shock_still_simulated(self):
        """
        A shock that stays at the depressed price (never recovers) must still
        produce a trade.  If the recovery filter were incorrectly applied as a
        pre-filter, this would return an empty list.
        """
        # shock_frac=-0.06 (6% drop), recover_to stays at shocked level → no recovery
        df = _make_shock_df(
            n_pre=20, n_post=50,
            shock_frac=-0.06,
            recover_to=100.0 * (1 - 0.06),   # price stays at shock level, never bounces
            date="2022-01-03",
        )
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert len(result) >= 1, (
            "Non-recovering shock must still produce a simulated trade — "
            "recovery filter is descriptive only, not a pre-filter"
        )

    def test_recovering_shock_also_simulated(self):
        """Control: a shock that fully recovers also produces a trade."""
        df = _make_shock_df(
            n_pre=20, n_post=50,
            shock_frac=-0.06,
            recover_to=100.0,   # fully recovers
            date="2022-01-03",
        )
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert len(result) >= 1

    def test_mixed_recovering_and_non_recovering_both_simulated(self):
        """
        Two shocks on different days — one recovers, one does not.
        Both must appear in the simulation output.
        """
        recovering = _make_shock_df(
            n_pre=20, n_post=50, shock_frac=-0.06,
            recover_to=100.0, date="2022-01-03",
        )
        non_recovering = _make_shock_df(
            n_pre=5, n_post=50, shock_frac=-0.06,
            recover_to=100.0 * (1 - 0.06), date="2022-02-01",
        )
        df = pd.concat([recovering, non_recovering], ignore_index=True)
        result = _run_period_standing_limit(df, W=1, start="2022-01-01", end="2022-12-31")
        assert len(result) >= 2, (
            "Both recovering and non-recovering shocks must be simulated"
        )

    def test_screen_one_stock_counts_non_recovering_in_n_trades(self):
        """
        _screen_one_stock must include non-recovering shocks in n_trades.
        This confirms the recovery stat is not used to filter at the
        stock-level aggregation either.
        """
        non_recovering = _make_shock_df(
            n_pre=20, n_post=50, shock_frac=-0.06,
            recover_to=100.0 * (1 - 0.06), date="2022-01-03",
        )
        result = _screen_one_stock("HK.TEST", non_recovering,
                                   "2022-01-01", "2022-12-31")
        assert result is not None, "Non-recovering shock stock must not return None"
        assert result["n_trades"] >= 1


# ═════════════════════════════════════════════════════════════════════════════
# RunHitRateScreenerCacheOnly
# ═════════════════════════════════════════════════════════════════════════════

_MODULE = "strategies.mean_reversion.fat_finger.hit_rate_screener"
_WF_MODULE = "strategies.mean_reversion.fat_finger.walk_forward"


class TestRunHitRateScreenerCacheOnly:
    """
    Verifies the cache_only flag in run_hit_rate_screener().

    After the streaming pipeline refactor, run_hit_rate_screener dispatches via
    ThreadPoolExecutor → _fetch_and_screen_one (fetch + compute combined).
    _fetch_one_stock and _screen_one_stock no longer appear in the pipeline.

    - cache_only=True  → _is_stock_cached() gates work_list;
                         _fetch_and_screen_one is only called for cached stocks.
    - cache_only=False → _fetch_and_screen_one is called for every stock.

    No real DuckDB or FUTU connection is made.
    """

    _STOCKS = ["HK.00001", "HK.00002", "HK.00003"]
    _CACHED = {"HK.00001", "HK.00003"}   # HK.00002 is NOT cached

    @patch(f"{_MODULE}._fetch_and_screen_one", return_value=None)
    @patch(f"{_MODULE}.load_stock_list", return_value=_STOCKS)
    def test_cache_only_skips_uncached_stocks(self, _mock_load, mock_fetch_screen):
        """
        With cache_only=True, _fetch_and_screen_one must only be called for
        stocks that _is_stock_cached returns True for.
        """
        with patch(f"{_WF_MODULE}._is_stock_cached",
                   side_effect=lambda c, s, e: c in self._CACHED):
            from strategies.mean_reversion.fat_finger.hit_rate_screener import (
                run_hit_rate_screener,
            )
            run_hit_rate_screener(top_n_input=10, top_n_output=10, cache_only=True)

        called_codes = {call.args[0] for call in mock_fetch_screen.call_args_list}
        assert "HK.00002" not in called_codes, (
            "HK.00002 is not cached — must not be passed to _fetch_and_screen_one"
        )
        assert "HK.00001" in called_codes
        assert "HK.00003" in called_codes

    @patch(f"{_MODULE}._fetch_and_screen_one", return_value=None)
    @patch(f"{_MODULE}.load_stock_list", return_value=_STOCKS)
    def test_cache_only_fetch_count_equals_cached_count(self, _mock_load, mock_fetch_screen):
        """_fetch_and_screen_one call count == number of cached stocks."""
        with patch(f"{_WF_MODULE}._is_stock_cached",
                   side_effect=lambda c, s, e: c in self._CACHED):
            from strategies.mean_reversion.fat_finger.hit_rate_screener import (
                run_hit_rate_screener,
            )
            run_hit_rate_screener(top_n_input=10, top_n_output=10, cache_only=True)

        assert mock_fetch_screen.call_count == len(self._CACHED)

    @patch(f"{_MODULE}._fetch_and_screen_one", return_value=None)
    @patch(f"{_MODULE}.load_stock_list", return_value=_STOCKS)
    def test_cache_only_false_fetches_all_stocks(self, _mock_load, mock_fetch_screen):
        """
        With cache_only=False (default), _fetch_and_screen_one is called for
        every stock regardless of DuckDB cache status.
        """
        from strategies.mean_reversion.fat_finger.hit_rate_screener import (
            run_hit_rate_screener,
        )
        run_hit_rate_screener(top_n_input=10, top_n_output=10, cache_only=False)

        assert mock_fetch_screen.call_count == len(self._STOCKS)

    @patch(f"{_MODULE}._fetch_and_screen_one", return_value=None)
    @patch(f"{_MODULE}.load_stock_list", return_value=_STOCKS)
    def test_cache_only_all_cached_fetches_all(self, _mock_load, mock_fetch_screen):
        """When every stock is cached, cache_only=True calls _fetch_and_screen_one for all."""
        with patch(f"{_WF_MODULE}._is_stock_cached", return_value=True):
            from strategies.mean_reversion.fat_finger.hit_rate_screener import (
                run_hit_rate_screener,
            )
            run_hit_rate_screener(top_n_input=10, top_n_output=10, cache_only=True)

        assert mock_fetch_screen.call_count == len(self._STOCKS)

    @patch(f"{_MODULE}._fetch_and_screen_one", return_value=None)
    @patch(f"{_MODULE}.load_stock_list", return_value=_STOCKS)
    def test_cache_only_none_cached_fetches_none(self, _mock_load, mock_fetch_screen):
        """When no stock is cached, cache_only=True calls _fetch_and_screen_one zero times."""
        with patch(f"{_WF_MODULE}._is_stock_cached", return_value=False):
            from strategies.mean_reversion.fat_finger.hit_rate_screener import (
                run_hit_rate_screener,
            )
            run_hit_rate_screener(top_n_input=10, top_n_output=10, cache_only=True)

        assert mock_fetch_screen.call_count == 0

    @patch(f"{_MODULE}._fetch_and_screen_one", return_value=None)
    @patch(f"{_MODULE}.load_stock_list", return_value=_STOCKS)
    def test_no_n_fetch_workers_param(self, _mock_load, _mock_fetch_screen):
        """run_hit_rate_screener no longer accepts n_fetch_workers (removed with two-phase pipeline)."""
        from strategies.mean_reversion.fat_finger.hit_rate_screener import (
            run_hit_rate_screener,
        )
        import inspect
        sig = inspect.signature(run_hit_rate_screener)
        assert "n_fetch_workers" not in sig.parameters, (
            "n_fetch_workers was removed when the two-phase pipeline was replaced "
            "by the streaming pipeline"
        )


# ═════════════════════════════════════════════════════════════════════════════
# TestFetchAndScreenOneGap
# ═════════════════════════════════════════════════════════════════════════════

_EMPTY_KLINE_DF = pd.DataFrame(
    columns=["time_key", "open", "high", "low", "close", "volume", "turnover"]
)


class TestFetchAndScreenOneGap:
    """
    Tests the fetch logic inside _fetch_and_screen_one() — the streaming
    pipeline replacement for the old _fetch_one_stock().

    The same gap-check branches exist:
    - cached_end >= end + no gap  → _futu_fetch not called
    - cached_end >= end + gap     → _futu_fetch called from gap date
    - cached_end < end            → _futu_fetch called from day after cached_end
    - cached_end is None          → _futu_fetch called from start
    - cache_only=True             → no FUTU calls at all

    _screen_one_stock is patched out so only the fetch path is exercised.
    KlineStore is fully mocked — no DuckDB dependency.
    """

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_no_gap_skips_futu_fetch(self, mock_futu_fetch, mock_store_cls, _mock_screen):
        """Fully cached and no gap → _futu_fetch must not be called."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = ("2024-01-01", "2024-12-31")
        mock_store.get_gap_start.return_value = None
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", use_cache=True)

        mock_futu_fetch.assert_not_called()

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_no_gap_calls_get_gap_start(self, _mock_futu_fetch, mock_store_cls, _mock_screen):
        """get_gap_start must be called when the date range is fully covered."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = ("2024-01-01", "2024-12-31")
        mock_store.get_gap_start.return_value = None
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", use_cache=True)

        mock_store.get_gap_start.assert_called_once_with(
            "HK.00001", "2024-01-01", "2024-12-31"
        )

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_gap_triggers_futu_fetch(self, mock_futu_fetch, mock_store_cls, _mock_screen):
        """When get_gap_start returns a date, _futu_fetch must be called."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = ("2024-01-01", "2024-12-31")
        mock_store.get_gap_start.return_value = "2024-06-15"
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", use_cache=True)

        mock_futu_fetch.assert_called_once()

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_gap_fetch_starts_from_gap_date(self, mock_futu_fetch, mock_store_cls, _mock_screen):
        """_futu_fetch must receive the gap date as its start argument."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = ("2024-01-01", "2024-12-31")
        mock_store.get_gap_start.return_value = "2024-06-15"
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", use_cache=True)

        _, call_start, _ = mock_futu_fetch.call_args.args
        assert call_start == "2024-06-15", (
            f"_futu_fetch must start from gap date 2024-06-15; got {call_start}"
        )

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_gap_check_skipped_on_partial_cache(self, _mock_futu_fetch, mock_store_cls, _mock_screen):
        """get_gap_start must NOT be called when cached_end < end (partial cache)."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = ("2024-01-01", "2024-06-30")
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", use_cache=True)

        mock_store.get_gap_start.assert_not_called()

    @patch(f"{_MODULE}.KlineStore")
    def test_cache_only_skips_gap_check(self, mock_store_cls):
        """In cache_only mode, neither get_gap_start nor _futu_fetch must run."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", cache_only=True)

        mock_store.get_gap_start.assert_not_called()
        mock_store.get_cached_range.assert_not_called()

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_no_cache_fetches_from_start(self, mock_futu_fetch, mock_store_cls, _mock_screen):
        """use_cache=False must fetch the full range from start regardless of cached state."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = ("2024-01-01", "2024-06-30")
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one(
            "HK.00001", "2024-01-01", "2024-12-31", use_cache=False, cache_only=False
        )

        mock_futu_fetch.assert_called_once()
        _, call_start, _ = mock_futu_fetch.call_args.args
        assert call_start == "2024-01-01"

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    @patch(f"{_MODULE}._futu_fetch", return_value=iter([]))
    def test_no_cached_end_fetches_from_start(self, mock_futu_fetch, mock_store_cls, _mock_screen):
        """When cached_end is None (stock not in cache at all), fetch must start from start."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.get_cached_range.return_value = (None, None)
        mock_store.read.return_value = _EMPTY_KLINE_DF

        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", use_cache=True)

        mock_futu_fetch.assert_called_once()
        _, call_start, _ = mock_futu_fetch.call_args.args
        assert call_start == "2024-01-01"

    @patch(f"{_MODULE}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE}.KlineStore")
    def test_empty_df_returns_none(self, mock_store_cls, _mock_screen):
        """If DuckDB returns an empty DataFrame, _fetch_and_screen_one must return None."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.read.return_value = _EMPTY_KLINE_DF

        result = _fetch_and_screen_one(
            "HK.00001", "2024-01-01", "2024-12-31", cache_only=True
        )

        assert result is None
        _mock_screen.assert_not_called()

    @patch(f"{_MODULE}._screen_one_stock")
    @patch(f"{_MODULE}.KlineStore")
    def test_non_empty_df_calls_screen_one_stock(self, mock_store_cls, mock_screen):
        """With real data, _screen_one_stock must be called and its result returned."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.read.return_value = _make_ohlcv(n=10, date="2024-01-03")
        expected_row = {"stock_code": "HK.00001", "cagr_pct": 12.5}
        mock_screen.return_value = expected_row

        result = _fetch_and_screen_one(
            "HK.00001", "2024-01-01", "2024-12-31", cache_only=True
        )

        mock_screen.assert_called_once()
        assert result is expected_row


# ═════════════════════════════════════════════════════════════════════════════
# TestLoadEarningsCal
# ═════════════════════════════════════════════════════════════════════════════

class TestLoadEarningsCal:
    """Unit tests for _load_earnings_cal — CSV parsing and date expansion."""

    def test_missing_file_returns_empty(self, tmp_path):
        result = _load_earnings_cal(str(tmp_path / "nonexistent.csv"))
        assert result == {}

    def test_missing_columns_returns_empty(self, tmp_path):
        csv = tmp_path / "bad.csv"
        csv.write_text("ticker,announcement\nHK.00700,2024-01-01\n")
        result = _load_earnings_cal(str(csv))
        assert result == {}

    def test_valid_csv_expands_window(self, tmp_path):
        csv = tmp_path / "earnings.csv"
        csv.write_text("stock_code,date,reason\nHK.00700,2024-03-15,annual\n")
        result = _load_earnings_cal(str(csv), blackout_days=2)

        assert "HK.00700" in result
        blackout = result["HK.00700"]
        # ±2 days around 2024-03-15 → 5 dates: 13, 14, 15, 16, 17
        assert "2024-03-13" in blackout
        assert "2024-03-14" in blackout
        assert "2024-03-15" in blackout
        assert "2024-03-16" in blackout
        assert "2024-03-17" in blackout
        assert len(blackout) == 5

    def test_window_size_one(self, tmp_path):
        csv = tmp_path / "earnings.csv"
        csv.write_text("stock_code,date,reason\nHK.09992,2024-06-01,interim\n")
        result = _load_earnings_cal(str(csv), blackout_days=1)
        blackout = result["HK.09992"]
        assert blackout == frozenset({"2024-05-31", "2024-06-01", "2024-06-02"})

    def test_multiple_stocks(self, tmp_path):
        csv = tmp_path / "earnings.csv"
        csv.write_text(
            "stock_code,date,reason\n"
            "HK.00700,2024-01-10,annual\n"
            "HK.00005,2024-02-20,interim\n"
        )
        result = _load_earnings_cal(str(csv), blackout_days=0)
        assert "HK.00700" in result
        assert "HK.00005" in result
        assert result["HK.00700"] == frozenset({"2024-01-10"})
        assert result["HK.00005"] == frozenset({"2024-02-20"})

    def test_invalid_date_row_skipped(self, tmp_path):
        csv = tmp_path / "earnings.csv"
        csv.write_text(
            "stock_code,date,reason\n"
            "HK.00700,not-a-date,annual\n"
            "HK.00005,2024-02-20,interim\n"
        )
        result = _load_earnings_cal(str(csv), blackout_days=0)
        assert "HK.00700" not in result    # bad row skipped
        assert "HK.00005" in result        # good row kept

    def test_returns_frozensets(self, tmp_path):
        csv = tmp_path / "earnings.csv"
        csv.write_text("stock_code,date,reason\nHK.00700,2024-01-01,annual\n")
        result = _load_earnings_cal(str(csv))
        assert isinstance(result["HK.00700"], frozenset)

    def test_duplicate_dates_deduplicated(self, tmp_path):
        csv = tmp_path / "earnings.csv"
        csv.write_text(
            "stock_code,date,reason\n"
            "HK.00700,2024-01-10,annual\n"
            "HK.00700,2024-01-10,interim\n"   # same stock, same date
        )
        result = _load_earnings_cal(str(csv), blackout_days=0)
        assert result["HK.00700"] == frozenset({"2024-01-10"})


# ═════════════════════════════════════════════════════════════════════════════
# TestSimulateStandingLimitBlackout
# ═════════════════════════════════════════════════════════════════════════════

class TestSimulateStandingLimitBlackout:
    """
    Verify that _simulate_standing_limit skips shocks whose fill_date falls
    inside the earnings_blackout frozenset, and trades normally otherwise.
    """

    def _shock_df_on_date(self, date: str) -> pd.DataFrame:
        return _make_shock_df(n_pre=15, n_post=50, base=100.0,
                              shock_frac=-0.06, date=date)

    def test_shock_on_blackout_date_skipped(self):
        date = "2022-03-15"
        df = self._shock_df_on_date(date)
        W = min(W_CANDIDATES)

        # Detect shock index
        df["ref_close"] = df["close"].shift(W)
        df["shock_low"] = df["low"].rolling(W).min()
        ref = df["ref_close"].replace(0.0, float("nan"))
        df["drop_pct"] = (df["shock_low"] - ref) / ref
        shock_idxs = [int(i) for i in df[df["drop_pct"] <= -THRESHOLD_PCT].dropna(
            subset=["ref_close", "shock_low"]).index]
        assert shock_idxs, "test setup: shock must be detected"

        blackout = frozenset({date})
        result = _simulate_standing_limit(df, shock_idxs, W,
                                          earnings_blackout=blackout)
        assert result == [], "shock on blackout date must produce no trade"

    def test_shock_not_on_blackout_date_trades(self):
        shock_date   = "2022-03-15"
        blackout_date = "2022-03-20"      # different date — no blackout on shock day
        df = self._shock_df_on_date(shock_date)
        W = min(W_CANDIDATES)

        df["ref_close"] = df["close"].shift(W)
        df["shock_low"] = df["low"].rolling(W).min()
        ref = df["ref_close"].replace(0.0, float("nan"))
        df["drop_pct"] = (df["shock_low"] - ref) / ref
        shock_idxs = [int(i) for i in df[df["drop_pct"] <= -THRESHOLD_PCT].dropna(
            subset=["ref_close", "shock_low"]).index]
        assert shock_idxs

        blackout = frozenset({blackout_date})
        result = _simulate_standing_limit(df, shock_idxs, W,
                                          earnings_blackout=blackout)
        assert len(result) > 0, "shock NOT on blackout date must produce trades"

    def test_empty_blackout_unchanged(self):
        date = "2022-03-15"
        df = self._shock_df_on_date(date)
        W = min(W_CANDIDATES)

        df["ref_close"] = df["close"].shift(W)
        df["shock_low"] = df["low"].rolling(W).min()
        ref = df["ref_close"].replace(0.0, float("nan"))
        df["drop_pct"] = (df["shock_low"] - ref) / ref
        shock_idxs = [int(i) for i in df[df["drop_pct"] <= -THRESHOLD_PCT].dropna(
            subset=["ref_close", "shock_low"]).index]

        without_blackout = _simulate_standing_limit(df, shock_idxs, W)
        with_empty       = _simulate_standing_limit(df, shock_idxs, W,
                                                    earnings_blackout=frozenset())
        assert without_blackout == with_empty


# ═════════════════════════════════════════════════════════════════════════════
# TestRunPeriodStandingLimitBlackout
# ═════════════════════════════════════════════════════════════════════════════

class TestRunPeriodStandingLimitBlackout:
    """
    Verify earnings_blackout propagates through _run_period_standing_limit
    and reduces the trade count when shocks fall on blackout dates.
    """

    def test_blackout_reduces_trades(self):
        shock_date = "2022-03-15"
        df = _make_shock_df(n_pre=15, n_post=50, date=shock_date)
        W  = min(W_CANDIDATES)

        without = _run_period_standing_limit(df, W, shock_date, shock_date)
        with_bl = _run_period_standing_limit(df, W, shock_date, shock_date,
                                             earnings_blackout=frozenset({shock_date}))
        assert len(with_bl) < len(without), (
            "blackout on shock date must reduce trade count"
        )
        assert with_bl == []

    def test_no_blackout_baseline_unchanged(self):
        shock_date = "2022-03-15"
        df = _make_shock_df(n_pre=15, n_post=50, date=shock_date)
        W  = min(W_CANDIDATES)

        r1 = _run_period_standing_limit(df, W, shock_date, shock_date)
        r2 = _run_period_standing_limit(df, W, shock_date, shock_date,
                                        earnings_blackout=frozenset())
        assert r1 == r2


# ═════════════════════════════════════════════════════════════════════════════
# TestScreenOneStockEarningsCal
# ═════════════════════════════════════════════════════════════════════════════

class TestScreenOneStockEarningsCal:
    """
    Verify _screen_one_stock passes earnings_cal down the chain so trades on
    blackout dates are excluded from the CAGR calculation.
    """

    def test_earnings_cal_reduces_n_trades(self):
        # Build a 3-year dataset with one shock per year, all on Jan 3.
        shock_dates = ["2020-01-03", "2021-01-04", "2022-01-03"]
        chunks = [_make_shock_df(n_pre=15, n_post=50, date=d) for d in shock_dates]
        # pad between shock days with flat bars
        flat_chunks = [_make_ohlcv(n=40, date="2020-06-01"),
                       _make_ohlcv(n=40, date="2021-06-01")]
        df = pd.concat(chunks + flat_chunks, ignore_index=True).sort_values("time_key").reset_index(drop=True)

        row_no_bl = _screen_one_stock("HK.TEST", df)
        # Blackout ALL three shock dates
        earnings_cal = {
            "HK.TEST": frozenset(shock_dates)
        }
        row_with_bl = _screen_one_stock("HK.TEST", df, earnings_cal=earnings_cal)

        if row_no_bl is not None and row_with_bl is not None:
            assert row_with_bl["n_trades"] <= row_no_bl["n_trades"], (
                "blackout filter must not increase trade count"
            )

    def test_unknown_stock_in_cal_no_effect(self):
        """earnings_cal for a different stock must not affect the current stock."""
        df = _make_screener_df(n_years=2, shocks_per_year=2)
        earnings_cal = {"HK.OTHER": frozenset(["2020-01-03"])}

        row_without = _screen_one_stock("HK.TEST", df)
        row_with    = _screen_one_stock("HK.TEST", df, earnings_cal=earnings_cal)

        # Results should be identical since the blackout is for a different code.
        if row_without is not None and row_with is not None:
            assert row_with["n_trades"] == row_without["n_trades"]


# ═════════════════════════════════════════════════════════════════════════════
# TestFetchAndScreenOnePassesEarningsCal
# ═════════════════════════════════════════════════════════════════════════════

_MODULE_PATH = "strategies.mean_reversion.fat_finger.hit_rate_screener"


class TestFetchAndScreenOnePassesEarningsCal:
    """
    Verify _fetch_and_screen_one forwards earnings_cal to _screen_one_stock.
    """

    @patch(f"{_MODULE_PATH}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE_PATH}.KlineStore")
    def test_earnings_cal_forwarded_to_screen(self, mock_store_cls, mock_screen):
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.read.return_value = _make_ohlcv(n=10, date="2024-01-03")

        cal = {"HK.00001": frozenset({"2024-01-03"})}
        _fetch_and_screen_one(
            "HK.00001", "2024-01-01", "2024-12-31",
            cache_only=True, earnings_cal=cal
        )

        mock_screen.assert_called_once()
        _, kwargs = mock_screen.call_args
        # earnings_cal may be passed as positional or keyword
        call_args = mock_screen.call_args
        passed_cal = (
            call_args.kwargs.get("earnings_cal")
            or (call_args.args[4] if len(call_args.args) > 4 else None)
        )
        assert passed_cal == cal, "earnings_cal must be forwarded to _screen_one_stock"

    @patch(f"{_MODULE_PATH}._screen_one_stock", return_value=None)
    @patch(f"{_MODULE_PATH}.KlineStore")
    def test_default_empty_earnings_cal(self, mock_store_cls, mock_screen):
        """Omitting earnings_cal must not raise — defaults to empty dict."""
        mock_store = MagicMock()
        mock_store_cls.return_value = mock_store
        mock_store.read.return_value = _make_ohlcv(n=10, date="2024-01-03")

        # Must not raise
        _fetch_and_screen_one("HK.00001", "2024-01-01", "2024-12-31", cache_only=True)
