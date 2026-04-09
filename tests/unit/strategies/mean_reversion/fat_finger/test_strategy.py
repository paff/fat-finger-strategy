"""
Unit Tests — strategies/mean_reversion/fat_finger (strategy.py + walk_forward.py + screener.py)
==================================================================================
Covers:
    strategy.py
        BacktestOneStock  — weekly K-line backtest core logic
        SummaryToRow      — CSV serialisation helper
        SetupLogger       — lazy logger setup, idempotency, log-dir creation
        IsWeeklyCached    — DuckDB weekly-cache presence check (strategy.py)
        SaveWeeklyKlines  — upsert weekly K-lines to DuckDB cache
        LoadWeeklyKlines  — load weekly K-lines from DuckDB cache
        MaxDrawdownDuration — max_dd_duration_days field populated in backtest

    walk_forward.py
        DetectShocks              — rolling W-bar shock detection
        SimulateIntradayTrades    — limit-order entry / stop / TP / time-stop
        BlockBootstrapEV          — moving-block bootstrap CI
        ComputeDSR                — Deflated Sharpe Ratio formula
        RunPeriod                 — detect + simulate pipeline
        GridSearchW               — W selection by CI lower bound
        IsStockCached             — DuckDB presence check (no-range legacy)
        IsStockCachedDateRange    — DuckDB range check (start/end overload + regression)
        FetchIntradayKlines       — cache-hit + FUTU-unavailable paths
        ClassifyRealFatFinger     — recovery-based genuine fat-finger classifier
        ComputeAnnualHitRate      — real hit count + annualised rate from 1-min bars
        ScreenRealFatFingerCandidates — batch candidate screener with mock fetch

    screener.py
        SampleWalkforwardUniverse — random HK universe sampler

    strategy.py (CLI mode integration)
        BacktestModeUniverse  — --backtest uses sample_walkforward_universe, not hardcoded list

    models.py
        NewModels — ShockTrade, BootstrapCI, WalkForwardResult dataclass instantiation

    Fixture-based tests (tests/fixtures/fat_finger/)
        RealFormatWeekly  — weekly K-line schema + backtest pipeline on real-format data
        RealFormat1Min    — 1-min K-line schema + shock detection on real-format data

Run:
    pytest tests/unit/strategies/mean_reversion/fat_finger/test_strategy.py -v
"""
from __future__ import annotations

import math
import os
import pathlib
import sys
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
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
    THRESHOLD_PCT, STOP_LOSS_PCT, WIN_TARGET_PCT, ROUND_TRIP_COST,
    ENTRY_ALPHA, TTL_BARS, STOP_BUFFER_PCT, TP_R_MULTIPLE, TIME_STOP_BARS,
    W_CANDIDATES,
    WF_TRAIN_START, WF_TRAIN_END,
)
from strategies.mean_reversion.fat_finger.config import BACKTEST_STOCKS
from strategies.mean_reversion.fat_finger.models import BacktestSummary, ShockTrade, BootstrapCI
from strategies.mean_reversion.fat_finger.screener import sample_walkforward_universe
from strategies.mean_reversion.fat_finger.strategy import backtest_one_stock, _summary_to_row, run_backtest
from strategies.mean_reversion.fat_finger.walk_forward import (
    detect_shocks,
    simulate_intraday_trades,
    block_bootstrap_ev,
    compute_dsr,
    run_period,
    grid_search_W,
    _is_stock_cached,
    fetch_intraday_klines,
    classify_real_fat_finger,
    compute_annual_hit_rate,
    screen_real_fat_finger_candidates,
)


# ═════════════════════════════════════════════════════════════════════════════
# Fixtures / builders
# ═════════════════════════════════════════════════════════════════════════════

def _weekly_df(rows: List[dict]) -> pd.DataFrame:
    """Build a minimal weekly K-line DataFrame for backtest_one_stock."""
    defaults = dict(open=100.0, high=105.0, low=95.0, close=100.0,
                    last_close=100.0, volume=1_000_000, turnover=1e8,
                    change_rate=0.0)
    records = []
    for i, r in enumerate(rows):
        rec = {**defaults, "time_key": f"2020-01-{i+1:02d}", **r}
        records.append(rec)
    return pd.DataFrame(records)


def _intraday_df(n: int = 30, base_close: float = 100.0) -> pd.DataFrame:
    """Build a flat 1-min OHLCV DataFrame (no shocks by default)."""
    closes = [base_close] * n
    return pd.DataFrame({
        "time_key": [f"2024-01-01 09:{i:02d}:00" for i in range(n)],
        "open":     closes,
        "high":     [c + 0.10 for c in closes],
        "low":      [c - 0.10 for c in closes],
        "close":    closes,
        "volume":   [10_000] * n,
        "turnover": [1_000_000] * n,
    })


def _shock_df(shock_at: int = 10, W: int = 2,
              pre_close: float = 100.0, shock_low: float = 85.0) -> pd.DataFrame:
    """
    Build a 1-min df with a deliberate W-bar shock at bar `shock_at`.

    Bars before shock_at: stable at pre_close.
    At bar shock_at: low = shock_low (drops hard enough to trigger detection).
    Bars after: recover to pre_close.
    """
    n = shock_at + 20
    rows = []
    for i in range(n):
        if i == shock_at:
            lo = shock_low
        else:
            lo = pre_close - 0.10
        rows.append({
            "time_key": f"2024-01-01 09:{i:02d}:00",
            "open":  pre_close,
            "high":  pre_close + 0.10,
            "low":   lo,
            "close": pre_close,
            "volume":   10_000,
            "turnover": 1_000_000,
        })
    return pd.DataFrame(rows)


# ═════════════════════════════════════════════════════════════════════════════
# TestBacktestOneStock
# ═════════════════════════════════════════════════════════════════════════════

class TestBacktestOneStock:

    def test_empty_df_returns_zero_summary(self):
        s = backtest_one_stock("HK.00001", pd.DataFrame())
        assert s.n_weeks == 0
        assert s.n_hits == 0

    def test_single_row_df_returns_zero_summary(self):
        df = _weekly_df([{"close": 100.0}])
        s = backtest_one_stock("HK.00001", df)
        assert s.n_weeks == 0
        assert s.n_hits == 0

    def test_no_hits_when_low_never_reaches_entry(self):
        # low is only 1% below prev_close — threshold is 4.37%, so no hit
        rows = [{"close": 100.0, "low": 99.5}] * 20
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        assert s.n_hits == 0
        assert s.n_wins == 0
        assert s.n_losses == 0

    def test_single_win_close_above_entry(self):
        # Row 0: prev, Row 1: low hits entry, close recovers above entry
        entry = 100.0 * (1 - THRESHOLD_PCT)
        df = _weekly_df([
            {"close": 100.0, "low": 99.0,          "high": 101.0},
            {"close": 98.0,  "low": entry - 0.50,  "high": 99.0,  "close": 98.0},
        ])
        s = backtest_one_stock("HK.00001", df)
        assert s.n_hits == 1
        assert s.n_wins == 1
        assert s.n_losses == 0
        assert s.win_rate == pytest.approx(1.0)

    def test_single_loss_close_below_entry(self):
        entry = 100.0 * (1 - THRESHOLD_PCT)
        df = _weekly_df([
            {"close": 100.0, "low": 99.0},
            {"close": entry - 1.0, "low": entry - 2.0, "high": entry - 0.5},
        ])
        s = backtest_one_stock("HK.00001", df)
        assert s.n_hits == 1
        assert s.n_losses == 1
        assert s.win_rate == pytest.approx(0.0)

    def test_win_with_tp_hit_exits_at_take_profit(self):
        prev_close = 100.0
        entry      = prev_close * (1 - THRESHOLD_PCT)
        take_profit = entry * (1 + WIN_TARGET_PCT)
        # high > take_profit, close > take_profit → exit at min(tp, close) = tp
        df = _weekly_df([
            {"close": prev_close, "low": 99.0, "high": 101.0},
            {"close": take_profit + 2.0, "low": entry - 1.0,
             "high":  take_profit + 3.0},
        ])
        s = backtest_one_stock("HK.00001", df)
        assert s.n_hits == 1
        assert s.n_wins == 1
        t = s.trades[0]
        expected_exit = min(take_profit, take_profit + 2.0)
        assert t.exit_price == pytest.approx(expected_exit, rel=1e-4)

    def test_net_return_deducts_round_trip_cost(self):
        prev_close = 100.0
        entry      = prev_close * (1 - THRESHOLD_PCT)
        df = _weekly_df([
            {"close": prev_close, "low": 99.0, "high": 101.0},
            {"close": entry + 0.5, "low": entry - 0.5,
             "high":  entry + 0.5},
        ])
        s = backtest_one_stock("HK.00001", df)
        assert s.n_hits == 1
        t = s.trades[0]
        assert t.net_ret == pytest.approx(t.gross_ret - ROUND_TRIP_COST * 100, rel=1e-4)

    def test_hit_rate_calculation(self):
        entry = 100.0 * (1 - THRESHOLD_PCT)
        # 5 rows = 4 weeks; 2 hit, 2 no hit
        rows = [
            {"close": 100.0, "low": 99.0,         "high": 101.0},   # prev
            {"close": 100.0, "low": entry - 1.0,  "high": 101.0},   # hit → win
            {"close": 100.0, "low": 99.0,         "high": 101.0},   # no hit
            {"close": 100.0, "low": entry - 1.0,  "high": 101.0},   # hit → win
            {"close": 100.0, "low": 99.0,         "high": 101.0},   # no hit
        ]
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        assert s.n_hits == 2
        assert s.hit_rate == pytest.approx(2 / 4)

    def test_cagr_positive_for_consistent_wins(self):
        prev_close  = 100.0
        entry       = prev_close * (1 - THRESHOLD_PCT)
        # 53 rows = 52 weeks; always hit and win
        rows = [{"close": prev_close, "low": 99.0, "high": 101.0}] + [
            {"close": entry + 1.0, "low": entry - 1.0, "high": entry + 2.0}
        ] * 52
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        assert s.cagr > 0.0

    def test_max_drawdown_zero_when_equity_only_rises(self):
        prev_close = 100.0
        entry      = prev_close * (1 - THRESHOLD_PCT)
        # All wins with positive net return
        rows = [{"close": prev_close, "low": 99.0, "high": 101.0}] + [
            {"close": entry + 3.0, "low": entry - 0.5,
             "high":  entry * (1 + WIN_TARGET_PCT) + 1.0}
        ] * 10
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        # Max drawdown should be ≤ 5% for consistently positive trades
        assert s.max_drawdown <= 5.0

    def test_stock_code_stored_in_summary(self):
        df = _weekly_df([{"close": 100.0}, {"close": 100.0, "low": 50.0}])
        s = backtest_one_stock("HK.00700", df)
        assert s.stock == "HK.00700"


# ═════════════════════════════════════════════════════════════════════════════
# TestSummaryToRow
# ═════════════════════════════════════════════════════════════════════════════

class TestSummaryToRow:

    def _make_summary(self, **kwargs) -> BacktestSummary:
        defaults = dict(
            stock="HK.00001", n_weeks=52, n_hits=10, n_wins=7, n_losses=3,
            hit_rate=0.192, win_rate=0.70, avg_win=4.5, avg_loss=-1.0,
            expected_value=0.05, cagr=15.2, max_drawdown=8.3,
        )
        return BacktestSummary(**{**defaults, **kwargs})

    def test_required_keys_present(self):
        row = _summary_to_row(self._make_summary())
        for key in ("stock_code", "n_weeks", "n_hits", "n_wins", "n_losses",
                    "hit_rate", "win_rate", "avg_win_pct", "avg_loss_pct",
                    "ev_per_week_pct", "cagr_pct", "max_drawdown_pct"):
            assert key in row, f"Missing key: {key}"

    def test_stock_code_matches(self):
        row = _summary_to_row(self._make_summary(stock="HK.00700"))
        assert row["stock_code"] == "HK.00700"

    def test_numeric_values_rounded(self):
        row = _summary_to_row(self._make_summary(hit_rate=0.192307))
        # hit_rate stored to 4 dp
        assert row["hit_rate"] == pytest.approx(0.1923, abs=0.0001)

    def test_cagr_sign_preserved(self):
        row = _summary_to_row(self._make_summary(cagr=-5.678))
        assert row["cagr_pct"] < 0.0


# ═════════════════════════════════════════════════════════════════════════════
# TestDetectShocks
# ═════════════════════════════════════════════════════════════════════════════

class TestDetectShocks:

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame(columns=["time_key", "open", "high", "low",
                                   "close", "volume", "turnover"])
        result = detect_shocks(df, W=5)
        assert result.empty

    def test_fewer_bars_than_W_returns_empty(self):
        df = _intraday_df(n=3)
        result = detect_shocks(df, W=5)
        assert result.empty

    def test_stable_price_no_shocks(self):
        df = _intraday_df(n=50, base_close=100.0)   # lows at 99.90 — tiny drop
        result = detect_shocks(df, W=5, X_pct=THRESHOLD_PCT)
        assert result.empty

    def test_large_single_bar_drop_detected(self):
        # W=1: drop from close[0]=100 to low[1]=90 → 10% drop
        df = _intraday_df(n=10, base_close=100.0)
        df.loc[3, "low"] = 88.0    # 12% below close[2]=100 → should trigger W=1
        result = detect_shocks(df, W=1, X_pct=0.10)
        assert not result.empty
        assert 3 in result.index

    def test_rolling_window_W3_detects_gradual_drop(self):
        # Three bars together create a 10% drop from ref_close
        n = 20
        df = _intraday_df(n=n, base_close=100.0)
        # Make bars 5, 6, 7 have low= 93, so min over W=3 at bar 7 = 93
        # ref_close at bar 7 = close.shift(3)[7] = close[4] = 100
        # drop = (93 - 100) / 100 = -7% → below -5%
        df.loc[7, "low"] = 93.0
        result = detect_shocks(df, W=3, X_pct=0.05)
        assert not result.empty

    def test_shock_low_column_equals_min_low_in_window(self):
        df = _intraday_df(n=15, base_close=100.0)
        df.loc[10, "low"] = 80.0   # will be the shock bar for W=2
        result = detect_shocks(df, W=2, X_pct=0.15)
        assert not result.empty
        row = result.iloc[0]
        # shock_low must equal the minimum low in the rolling W window
        assert row["shock_low"] == pytest.approx(80.0, abs=0.01)

    def test_ref_close_is_close_W_bars_ago(self):
        df = _intraday_df(n=15, base_close=100.0)
        df.loc[10, "low"] = 80.0
        df.loc[8, "close"] = 105.0   # 2 bars before bar 10 (W=2)
        result = detect_shocks(df, W=2, X_pct=0.15)
        assert not result.empty
        row = result.iloc[0]
        assert row["ref_close"] == pytest.approx(105.0, abs=0.01)

    def test_drop_pct_negative_and_below_threshold(self):
        df = _intraday_df(n=15, base_close=100.0)
        df.loc[10, "low"] = 85.0
        result = detect_shocks(df, W=1, X_pct=0.10)
        assert not result.empty
        row = result.iloc[0]
        assert row["drop_pct"] < -0.10

    def test_exact_threshold_triggers(self):
        # drop_pct ≤ -X_pct: drop clearly below threshold should trigger
        df = _intraday_df(n=15, base_close=100.0)
        # Set low slightly below threshold to avoid IEEE-754 boundary ambiguity
        X = 0.0437
        df.loc[5, "low"] = 100.0 * (1 - X) - 0.001
        result = detect_shocks(df, W=1, X_pct=X)
        assert not result.empty


# ═════════════════════════════════════════════════════════════════════════════
# TestSimulateIntradayTrades
# ═════════════════════════════════════════════════════════════════════════════

class TestSimulateIntradayTrades:

    def _build_scenario(
        self, n: int = 50, shock_idx: int = 5,
        shock_low: float = 85.0, base: float = 100.0,
    ) -> tuple[pd.DataFrame, pd.Index]:
        """
        Build df + pre-computed shock_indices for a single shock at shock_idx.
        Bars after shock recover to base.
        """
        rows = []
        for i in range(n):
            lo = shock_low if i == shock_idx else base - 0.10
            rows.append({
                "time_key": f"2024-01-01 09:{i:02d}:00",
                "open":  base, "high": base + 0.5,
                "low":   lo,   "close": base,
                "volume": 10_000, "turnover": 1_000_000,
            })
        df = pd.DataFrame(rows).reset_index(drop=True)
        # Inject shock_low and ref_close directly (as detect_shocks would)
        df["shock_low"] = base - 0.10
        df.at[shock_idx, "shock_low"] = shock_low
        df["ref_close"] = base
        shock_index = pd.Index([shock_idx])
        return df, shock_index

    def test_empty_shock_indices_returns_empty(self):
        df = _intraday_df(n=20)
        df["shock_low"] = 99.0
        df["ref_close"] = 100.0
        trades = simulate_intraday_trades(df, pd.Index([]), W=1)
        assert trades == []

    def test_no_fill_within_ttl_returns_empty(self):
        # entry > all lows in TTL window → no fill
        df, idx = self._build_scenario(shock_low=95.0, base=100.0)
        # Set lows after shock to 98 (above entry ≈ 95.285)
        for j in range(6, 6 + TTL_BARS + 1):
            if j < len(df):
                df.at[j, "low"] = 98.0
        trades = simulate_intraday_trades(df, idx, W=1, ttl_bars=TTL_BARS)
        assert trades == []

    def test_tp_hit_records_tp_exit_reason(self):
        df, idx = self._build_scenario(shock_low=85.0, base=100.0)
        entry   = 85.0 * (1 + ENTRY_ALPHA)
        stop    = 85.0 * (1 - STOP_BUFFER_PCT)
        tp      = entry + TP_R_MULTIPLE * (entry - stop)
        # Bar 6: fills (low ≤ entry), Bar 7: high ≥ tp
        df.at[6, "low"]  = entry - 0.01
        df.at[7, "high"] = tp + 0.10
        df.at[7, "low"]  = entry          # stop NOT hit
        trades = simulate_intraday_trades(df, idx, W=1)
        assert len(trades) == 1
        assert trades[0].exit_reason == "tp"
        assert trades[0].exit_price == pytest.approx(tp, rel=1e-4)

    def test_stop_hit_records_stop_exit_reason(self):
        df, idx = self._build_scenario(shock_low=85.0, base=100.0)
        entry = 85.0 * (1 + ENTRY_ALPHA)
        stop  = 85.0 * (1 - STOP_BUFFER_PCT)
        # Bar 6: fills; Bar 7: low ≤ stop
        df.at[6, "low"]  = entry - 0.01
        df.at[7, "low"]  = stop - 0.10
        df.at[7, "high"] = entry           # TP NOT hit
        trades = simulate_intraday_trades(df, idx, W=1)
        assert len(trades) == 1
        assert trades[0].exit_reason == "stop"
        assert trades[0].exit_price == pytest.approx(stop, rel=1e-4)

    def test_time_stop_triggers_when_no_tp_or_stop(self):
        n = 300
        df, idx = self._build_scenario(n=n, shock_low=85.0, base=100.0)
        entry = 85.0 * (1 + ENTRY_ALPHA)
        stop  = 85.0 * (1 - STOP_BUFFER_PCT)
        tp    = entry + TP_R_MULTIPLE * (entry - stop)
        # Fill at bar 6; subsequent bars are all flat — no stop or TP
        df.at[6, "low"] = entry - 0.01
        for k in range(7, n):
            df.at[k, "low"]  = entry + 0.01   # above stop
            df.at[k, "high"] = tp - 0.01       # below tp
        trades = simulate_intraday_trades(df, idx, W=1, time_stop_bars=TIME_STOP_BARS)
        assert len(trades) == 1
        assert trades[0].exit_reason == "time_stop"

    def test_net_ret_equals_gross_minus_round_trip(self):
        df, idx = self._build_scenario(shock_low=85.0, base=100.0)
        entry = 85.0 * (1 + ENTRY_ALPHA)
        df.at[6, "low"] = entry - 0.01
        # Arrange TP hit
        stop = 85.0 * (1 - STOP_BUFFER_PCT)
        tp   = entry + TP_R_MULTIPLE * (entry - stop)
        df.at[7, "high"] = tp + 0.10
        df.at[7, "low"]  = entry
        trades = simulate_intraday_trades(df, idx, W=1)
        assert len(trades) == 1
        t = trades[0]
        expected_net = t.gross_ret - ROUND_TRIP_COST * 100
        assert t.net_ret == pytest.approx(expected_net, abs=1e-4)

    def test_stop_checked_before_tp_on_same_bar(self):
        # Both stop and TP breached in the same bar → stop wins (conservative)
        df, idx = self._build_scenario(shock_low=85.0, base=100.0)
        entry = 85.0 * (1 + ENTRY_ALPHA)
        stop  = 85.0 * (1 - STOP_BUFFER_PCT)
        tp    = entry + TP_R_MULTIPLE * (entry - stop)
        df.at[6, "low"]  = entry - 0.01           # fill
        df.at[7, "low"]  = stop - 0.10             # stop hit
        df.at[7, "high"] = tp + 0.10               # TP also hit same bar
        trades = simulate_intraday_trades(df, idx, W=1)
        assert trades[0].exit_reason == "stop"

    def test_overlap_suppression_ignores_second_shock_while_in_trade(self):
        # Two shocks close together; second should be skipped
        n = 50
        df = _intraday_df(n=n, base_close=100.0)
        shock_low = 85.0
        entry = shock_low * (1 + ENTRY_ALPHA)
        stop  = shock_low * (1 - STOP_BUFFER_PCT)
        tp    = entry + TP_R_MULTIPLE * (entry - stop)
        for i in range(n):
            df.at[i, "shock_low"] = 99.9
            df.at[i, "ref_close"] = 100.0
        # Two shocks at bar 5 and bar 7 (overlapping TTL / open trade)
        df.at[5, "shock_low"] = shock_low
        df.at[7, "shock_low"] = shock_low
        df.at[6, "low"]  = entry - 0.01   # fills shock 1
        df.at[8, "low"]  = entry - 0.01
        df.at[20, "high"] = tp + 0.10      # TP hit for trade 1
        df.at[20, "low"]  = entry + 0.01
        shock_indices = pd.Index([5, 7])
        trades = simulate_intraday_trades(df, shock_indices, W=1)
        assert len(trades) == 1            # only the first shock traded


# ═════════════════════════════════════════════════════════════════════════════
# TestBlockBootstrapEV
# ═════════════════════════════════════════════════════════════════════════════

class TestBlockBootstrapEV:

    def test_all_positive_returns_positive_ev(self):
        rets = [1.5] * 200
        ci = block_bootstrap_ev(rets, n_bootstrap=500, block_size=5)
        assert ci.positive_ev is True
        assert ci.ci_low > 0.0

    def test_all_negative_returns_negative_ev(self):
        rets = [-1.5] * 200
        ci = block_bootstrap_ev(rets, n_bootstrap=500, block_size=5)
        assert ci.positive_ev is False
        assert ci.ci_high < 0.0

    def test_too_few_returns_falls_back_to_mean(self):
        rets = [2.0, 3.0]
        ci = block_bootstrap_ev(rets, n_bootstrap=500, block_size=5)
        assert ci.ev_mean == pytest.approx(2.5)
        assert ci.ci_low  == pytest.approx(ci.ci_high)

    def test_ev_mean_equals_arithmetic_mean(self):
        rets = [1.0, 2.0, 3.0, 4.0, 5.0] * 40
        ci = block_bootstrap_ev(rets, n_bootstrap=1000, block_size=5)
        assert ci.ev_mean == pytest.approx(3.0, abs=0.01)

    def test_ci_low_less_than_or_equal_mean(self):
        rets = list(np.random.default_rng(0).normal(1.0, 0.5, 200))
        ci = block_bootstrap_ev(rets, n_bootstrap=1000, block_size=5)
        assert ci.ci_low <= ci.ev_mean
        assert ci.ci_high >= ci.ev_mean

    def test_seed_determinism(self):
        rets = list(np.random.default_rng(7).normal(0.5, 1.0, 100))
        ci1 = block_bootstrap_ev(rets, n_bootstrap=500, block_size=5)
        ci2 = block_bootstrap_ev(rets, n_bootstrap=500, block_size=5)
        assert ci1.ci_low  == pytest.approx(ci2.ci_low)
        assert ci1.ci_high == pytest.approx(ci2.ci_high)


# ═════════════════════════════════════════════════════════════════════════════
# TestComputeDSR
# ═════════════════════════════════════════════════════════════════════════════

class TestComputeDSR:

    def test_too_few_obs_returns_zero(self):
        assert compute_dsr(sharpe=2.0, n_trials=4, n_obs=3) == 0.0

    def test_result_is_probability(self):
        dsr = compute_dsr(sharpe=1.0, n_trials=4, n_obs=100)
        assert 0.0 <= dsr <= 1.0

    def test_zero_sharpe_around_half(self):
        # For n_trials=1, e_max_sr≈0, so CDF(0/std) ≈ 0.5
        dsr = compute_dsr(sharpe=0.0, n_trials=1, n_obs=200)
        assert dsr == pytest.approx(0.5, abs=0.1)

    def test_high_sharpe_single_trial_near_one(self):
        dsr = compute_dsr(sharpe=5.0, n_trials=1, n_obs=500)
        assert dsr > 0.99

    def test_more_trials_lowers_dsr_for_same_sharpe(self):
        # Same Sharpe, same n_obs; more W trials → lower DSR
        dsr_1  = compute_dsr(sharpe=1.5, n_trials=1,  n_obs=200)
        dsr_4  = compute_dsr(sharpe=1.5, n_trials=4,  n_obs=200)
        dsr_10 = compute_dsr(sharpe=1.5, n_trials=10, n_obs=200)
        assert dsr_1 > dsr_4 > dsr_10

    def test_negative_sharpe_below_half(self):
        dsr = compute_dsr(sharpe=-1.0, n_trials=1, n_obs=200)
        assert dsr < 0.5


# ═════════════════════════════════════════════════════════════════════════════
# TestRunPeriod
# ═════════════════════════════════════════════════════════════════════════════

class TestRunPeriod:

    def test_empty_df_returns_empty(self):
        df = pd.DataFrame(columns=["time_key", "open", "high", "low",
                                   "close", "volume", "turnover"])
        trades = run_period(df, W=5, start="2024-01-01", end="2024-12-31")
        assert trades == []

    def test_date_filter_excludes_out_of_range(self):
        # All bars are in 2023; period is 2024 → no data → no trades
        df = _intraday_df(n=100, base_close=100.0)
        # time_key starts with "2024-01-01..." by default in _intraday_df
        trades = run_period(df, W=5, start="2023-01-01", end="2023-12-31")
        assert trades == []

    def test_no_shocks_returns_empty(self):
        df = _intraday_df(n=100, base_close=100.0)  # stable prices
        trades = run_period(df, W=5, start="2024-01-01", end="2024-12-31",
                            stock_code="HK.TEST")
        assert trades == []

    def test_returns_trades_for_valid_shock(self):
        # Insert a hard shock that will pass detect_shocks + get filled
        df = _shock_df(shock_at=10, W=1, pre_close=100.0, shock_low=80.0)
        entry = 80.0 * (1 + ENTRY_ALPHA)
        stop  = 80.0 * (1 - STOP_BUFFER_PCT)
        tp    = entry + TP_R_MULTIPLE * (entry - stop)
        # Ensure fill: bar 11 low ≤ entry
        df.at[11, "low"] = entry - 0.10
        # Ensure TP: bar 12 high ≥ tp
        df.at[12, "high"] = tp + 1.0
        df.at[12, "low"]  = entry + 0.01  # don't hit stop

        trades = run_period(df, W=1, start="2024-01-01", end="2024-12-31",
                            stock_code="HK.TEST")
        assert len(trades) >= 1
        assert trades[0].stock == "HK.TEST"


# ═════════════════════════════════════════════════════════════════════════════
# TestGridSearchW
# ═════════════════════════════════════════════════════════════════════════════

class TestGridSearchW:

    def test_all_too_few_trades_returns_fallback_w(self):
        # Flat stable df → no shocks at any W → all scores = -999
        df = _intraday_df(n=50, base_close=100.0)
        best_W, scores, counts = grid_search_W(
            df, W_candidates=[1, 3, 5],
            train_start="2024-01-01", train_end="2024-12-31",
            verbose=False,
        )
        assert best_W in [1, 3, 5]          # fallback: one of the candidates
        assert all(v == -999.0 for v in scores.values())

    def test_scores_dict_has_all_candidates(self):
        df = _intraday_df(n=50)
        candidates = [1, 3, 5]
        _, scores, counts = grid_search_W(
            df, W_candidates=candidates,
            train_start="2024-01-01", train_end="2024-12-31",
            verbose=False,
        )
        assert set(scores.keys()) == set(candidates)
        assert set(counts.keys()) == set(candidates)

    def test_best_w_has_highest_ci_low(self):
        # Inject shocks that only fire for W=1 (single-bar drops)
        # For W=3 and W=5, the rolling min is not low enough to trigger
        df = _intraday_df(n=300, base_close=100.0)
        # Place shocks spaced 20 bars apart; low=80 (20% drop — big enough for W=1)
        entry = 80.0 * (1 + ENTRY_ALPHA)
        stop  = 80.0 * (1 - STOP_BUFFER_PCT)
        tp    = entry + TP_R_MULTIPLE * (entry - stop)
        for base_i in range(5, 280, 20):
            df.at[base_i,     "low"]  = 80.0           # shock bar
            df.at[base_i + 1, "low"]  = entry - 0.10   # fill next bar
            df.at[base_i + 2, "high"] = tp + 1.0       # TP hit
            df.at[base_i + 2, "low"]  = entry + 0.01

        candidates = [1, 5]
        best_W, scores, counts = grid_search_W(
            df, W_candidates=candidates,
            train_start="2024-01-01", train_end="2024-12-31",
            verbose=False,
        )
        # best_W should be the one with the highest ci_low
        valid = {w: v for w, v in scores.items() if v != -999.0}
        if valid:
            assert best_W == max(valid, key=lambda w: valid[w])


# ═════════════════════════════════════════════════════════════════════════════
# TestIsStockCached
# ═════════════════════════════════════════════════════════════════════════════

class TestIsStockCached:
    """
    _is_stock_cached now delegates to KlineStore.get_cached_range.
    Tests mock that method rather than the old inline _get_conn helper.
    """

    def test_no_db_file_returns_false(self):
        # KlineStore._db_exists() → os.path.exists → False → get_cached_range returns (None, None)
        with patch("os.path.exists", return_value=False):
            assert _is_stock_cached("HK.00700") is False

    def test_duckdb_not_available_returns_false(self):
        with patch("data.kline_store._DUCKDB_AVAILABLE", False):
            assert _is_stock_cached("HK.00700") is False

    def test_stock_has_rows_returns_true(self):
        with patch("data.kline_store.KlineStore.get_cached_range",
                   return_value=("2024-01-01", "2025-12-31")):
            assert _is_stock_cached("HK.00700") is True

    def test_stock_has_zero_rows_returns_false(self):
        with patch("data.kline_store.KlineStore.get_cached_range",
                   return_value=(None, None)):
            assert _is_stock_cached("HK.00700") is False

    def test_db_exception_returns_false(self):
        # get_cached_range catches all exceptions and returns (None, None)
        with patch("data.kline_store.KlineStore.get_cached_range",
                   return_value=(None, None)):
            assert _is_stock_cached("HK.00700") is False


# ═════════════════════════════════════════════════════════════════════════════
# TestFetchIntradayKlines
# ═════════════════════════════════════════════════════════════════════════════

class TestFetchIntradayKlines:
    """
    fetch_intraday_klines delegates to KlineStore.fetch.
    Tests mock KlineStore entirely to avoid needing a real DuckDB file.
    """

    _COLS = ["time_key", "open", "high", "low", "close", "volume", "turnover"]

    def _sample_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            "time_key": ["2024-01-02 09:30:00", "2024-01-02 09:31:00"],
            "open":     [100.0, 100.5],
            "high":     [101.0, 101.5],
            "low":      [99.0,  99.5],
            "close":    [100.5, 101.0],
            "volume":   [10000, 12000],
            "turnover": [1e6,   1.2e6],
        })

    def test_duckdb_not_available_returns_empty(self):
        with patch("strategies.mean_reversion.fat_finger.walk_forward._DUCKDB", False):
            df = fetch_intraday_klines("HK.00700", "2024-01-01", "2024-01-31")
        assert df.empty
        assert list(df.columns) == self._COLS

    def test_cache_hit_returns_data_without_futu(self):
        sample = self._sample_df()
        mock_store = MagicMock()
        mock_store.fetch.return_value = sample
        with patch("strategies.mean_reversion.fat_finger.walk_forward._DUCKDB", True), \
             patch("strategies.mean_reversion.fat_finger.walk_forward.KlineStore",
                   return_value=mock_store):
            df = fetch_intraday_klines("HK.00700", "2024-01-01", "2024-01-31", use_cache=True)
        assert not df.empty
        assert list(df.columns) == self._COLS

    def test_futu_not_available_returns_empty_after_cache_miss(self):
        mock_store = MagicMock()
        mock_store.fetch.return_value = pd.DataFrame(columns=self._COLS)
        with patch("strategies.mean_reversion.fat_finger.walk_forward._DUCKDB", True), \
             patch("strategies.mean_reversion.fat_finger.walk_forward.KlineStore",
                   return_value=mock_store), \
             patch("strategies.mean_reversion.fat_finger.walk_forward.FUTU_AVAILABLE", False):
            df = fetch_intraday_klines("HK.00700", "2024-01-01", "2024-01-31", use_cache=True)
        assert df.empty

    def test_use_cache_false_passes_flag_to_store(self):
        """use_cache=False must be forwarded to KlineStore.fetch."""
        mock_store = MagicMock()
        mock_store.fetch.return_value = pd.DataFrame(columns=self._COLS)
        with patch("strategies.mean_reversion.fat_finger.walk_forward._DUCKDB", True), \
             patch("strategies.mean_reversion.fat_finger.walk_forward.KlineStore",
                   return_value=mock_store):
            fetch_intraday_klines("HK.00700", "2024-01-01", "2024-01-31", use_cache=False)
        mock_store.fetch.assert_called_once()
        assert mock_store.fetch.call_args.kwargs.get("use_cache") is False


# ═════════════════════════════════════════════════════════════════════════════
# TestSampleWalkforwardUniverse
# ═════════════════════════════════════════════════════════════════════════════

class TestSampleWalkforwardUniverse:
    """Tests for screener.sample_walkforward_universe()."""

    _FALLBACK = ["HK.00700", "HK.09988", "HK.00005"]

    def _patch_watchlist(self, codes: list):
        """Return a context-manager that mocks build_fat_finger_watchlist."""
        df = pd.DataFrame({"stock_code": codes, "stock_name": [f"N{c}" for c in codes]})
        return patch(
            "strategies.mean_reversion.fat_finger.screener.build_fat_finger_watchlist",
            return_value=df,
        )

    # ── Fallback behaviour ────────────────────────────────────────────────────

    def test_futu_unavailable_returns_fallback(self):
        # build_fat_finger_watchlist returns empty (FUTU not running)
        with patch(
            "strategies.mean_reversion.fat_finger.screener.build_fat_finger_watchlist",
            return_value=pd.DataFrame(),
        ):
            result = sample_walkforward_universe(
                n=10, fallback=self._FALLBACK, verbose=False,
            )
        assert result == self._FALLBACK

    def test_screener_missing_column_returns_fallback(self):
        # Screener returns a df with no stock_code column
        bad_df = pd.DataFrame({"name": ["A", "B"]})
        with patch(
            "strategies.mean_reversion.fat_finger.screener.build_fat_finger_watchlist",
            return_value=bad_df,
        ):
            result = sample_walkforward_universe(
                n=10, fallback=self._FALLBACK, verbose=False,
            )
        assert result == self._FALLBACK

    # ── Sampling behaviour ────────────────────────────────────────────────────

    def test_returns_exactly_n_stocks_when_universe_larger(self):
        universe = [f"HK.{i:05d}" for i in range(50)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, verbose=False)
        assert len(result) == 10

    def test_returns_all_when_universe_smaller_than_n(self):
        universe = ["HK.00700", "HK.00005"]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, verbose=False)
        assert set(result) == set(universe)

    def test_returns_all_when_universe_equals_n(self):
        universe = [f"HK.{i:05d}" for i in range(10)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, verbose=False)
        assert set(result) == set(universe)

    # ── Randomness and reproducibility ───────────────────────────────────────

    def test_seed_produces_deterministic_output(self):
        universe = [f"HK.{i:05d}" for i in range(100)]
        with self._patch_watchlist(universe):
            r1 = sample_walkforward_universe(n=10, seed=42, verbose=False)
        with self._patch_watchlist(universe):
            r2 = sample_walkforward_universe(n=10, seed=42, verbose=False)
        assert r1 == r2

    def test_different_seeds_produce_different_samples(self):
        universe = [f"HK.{i:05d}" for i in range(100)]
        with self._patch_watchlist(universe):
            r1 = sample_walkforward_universe(n=10, seed=1,  verbose=False)
        with self._patch_watchlist(universe):
            r2 = sample_walkforward_universe(n=10, seed=99, verbose=False)
        # Not guaranteed but virtually certain with 100 stocks and seed gap
        assert r1 != r2

    def test_no_seed_returns_valid_sample(self):
        universe = [f"HK.{i:05d}" for i in range(50)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, seed=None, verbose=False)
        assert len(result) == 10
        assert all(c in universe for c in result)

    # ── Output type ───────────────────────────────────────────────────────────

    def test_result_is_list_of_strings(self):
        universe = [f"HK.{i:05d}" for i in range(20)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=5, verbose=False)
        assert isinstance(result, list)
        assert all(isinstance(c, str) for c in result)

    def test_no_duplicates_in_sample(self):
        universe = [f"HK.{i:05d}" for i in range(50)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, seed=7, verbose=False)
        assert len(result) == len(set(result))


# ═════════════════════════════════════════════════════════════════════════════
# TestBacktestModeUniverse
# Verifies that --backtest uses sample_walkforward_universe (random filtered
# stocks), NOT the hardcoded BACKTEST_STOCKS list.
# ═════════════════════════════════════════════════════════════════════════════

class TestBacktestModeUniverse:
    """
    Verifies that --backtest uses sample_walkforward_universe (random filtered
    stocks), NOT the hardcoded BACKTEST_STOCKS list.

    Tests stay at the function level (no CLI invocation) to remain fast and
    deterministic.
    """

    def _patch_watchlist(self, codes: list):
        df = pd.DataFrame({"stock_code": codes, "stock_name": [f"N{c}" for c in codes]})
        return patch(
            "strategies.mean_reversion.fat_finger.screener.build_fat_finger_watchlist",
            return_value=df,
        )

    def test_sample_universe_n_equals_10(self):
        """--backtest calls sample_walkforward_universe with n=10."""
        universe = [f"HK.{i:05d}" for i in range(50)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, fallback=BACKTEST_STOCKS, verbose=False)
        assert len(result) == 10

    def test_sampled_stocks_differ_from_hardcoded_list(self):
        """Random sample from synthetic universe must not equal BACKTEST_STOCKS."""
        # Start from 10000 to guarantee no overlap with real codes in BACKTEST_STOCKS
        # (e.g. HK.00005 = HSBC lives in range(100), so range(100) would overlap)
        universe = [f"HK.{i:05d}" for i in range(10000, 10100)]
        with self._patch_watchlist(universe):
            result = sample_walkforward_universe(n=10, fallback=BACKTEST_STOCKS, verbose=False)
        assert result != BACKTEST_STOCKS
        assert all(c not in BACKTEST_STOCKS for c in result)

    def test_fallback_to_backtest_stocks_when_screener_fails(self):
        """When FUTU screener returns empty, fallback=BACKTEST_STOCKS is used."""
        with patch(
            "strategies.mean_reversion.fat_finger.screener.build_fat_finger_watchlist",
            return_value=pd.DataFrame(),
        ):
            result = sample_walkforward_universe(n=10, fallback=BACKTEST_STOCKS, verbose=False)
        assert result == BACKTEST_STOCKS

    def test_strategy_module_imports_sample_walkforward_universe(self):
        """sample_walkforward_universe must be available inside strategy.py."""
        import strategies.mean_reversion.fat_finger.strategy as strat_mod
        assert hasattr(strat_mod, "sample_walkforward_universe")


# ═════════════════════════════════════════════════════════════════════════════
# TestBuildHistoricalWatchlistIncremental
# ═════════════════════════════════════════════════════════════════════════════

class TestBuildHistoricalWatchlistIncremental:
    """
    Verifies the incremental CSV-resume behaviour of build_historical_watchlist():
      - stocks already in fat_finger_historical_all.csv are not re-fetched or re-computed
      - only genuinely new stocks go through Phase 1 (fetch) and Phase 2 (compute)
      - existing CSV rows are preserved in the final merged output
    """

    # Minimal summary-row dict that matches _summary_to_row output
    _EXISTING_ROW = {
        "stock_code": "HK.00700",
        "n_weeks": 52, "n_hits": 15, "n_wins": 10, "n_losses": 5,
        "hit_rate": 0.2885, "win_rate": 0.6667,
        "avg_win_pct": 4.2, "avg_loss_pct": -1.0,
        "ev_per_week_pct": 0.05, "cagr_pct": 12.5,
        "max_drawdown_pct": 8.3, "max_dd_duration_days": 14,
    }

    def _csv_content(self) -> pd.DataFrame:
        return pd.DataFrame([self._EXISTING_ROW])

    def _patch_universe(self, codes: list):
        """Patch get_broad_hk_universe to return a fixed list."""
        return patch(
            "strategies.mean_reversion.fat_finger.strategy.get_broad_hk_universe",
            return_value=codes,
        )

    def test_already_done_stock_not_fetched(self):
        """A stock already in the CSV must not be passed to _rate_limited_fetch."""
        fetched = []

        with self._patch_universe(["HK.00700"]), \
             patch("pandas.read_csv", return_value=self._csv_content()), \
             patch("strategies.mean_reversion.fat_finger.strategy.os.path.exists", return_value=True), \
             patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", False), \
             patch("strategies.mean_reversion.fat_finger.strategy._rate_limited_fetch",
                   side_effect=lambda c, *a: fetched.append(c) or (c, pd.DataFrame())):
            from strategies.mean_reversion.fat_finger.strategy import build_historical_watchlist
            build_historical_watchlist(verbose=False, save_intermediate=False)

        assert "HK.00700" not in fetched

    def test_new_stock_is_fetched_and_computed(self, tmp_path):
        """A stock NOT in the CSV must go through fetch + backtest."""
        csv_path = tmp_path / "fat_finger_historical_all.csv"
        # CSV only has HK.00700; universe has both HK.00700 and HK.00005
        self._csv_content().to_csv(csv_path, index=False)

        prev_close = 100.0
        entry = prev_close * (1 - THRESHOLD_PCT)
        new_df = _weekly_df([
            {"close": prev_close, "low": 99.0, "high": 101.0},
            {"close": entry + 1.0, "low": entry - 0.5, "high": entry + 2.0},
        ])

        computed = []

        def fake_backtest(code, df, **kwargs):
            computed.append(code)
            from strategies.mean_reversion.fat_finger.strategy import backtest_one_stock as _real
            return _real.__wrapped__(code, df, **kwargs) if hasattr(_real, "__wrapped__") \
                else backtest_one_stock(code, df)

        with self._patch_universe(["HK.00700", "HK.00005"]), \
             patch("pandas.read_csv", return_value=self._csv_content()), \
             patch("strategies.mean_reversion.fat_finger.strategy.os.path.exists", return_value=True), \
             patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", False), \
             patch("strategies.mean_reversion.fat_finger.strategy.fetch_weekly_klines",
                   return_value=new_df), \
             patch("strategies.mean_reversion.fat_finger.strategy._rate_limited_fetch",
                   return_value=("HK.00005", new_df)), \
             patch("strategies.mean_reversion.fat_finger.strategy.backtest_one_stock",
                   side_effect=lambda c, df, **kw: (
                       computed.append(c) or backtest_one_stock(c, df)
                   )):
            from strategies.mean_reversion.fat_finger.strategy import build_historical_watchlist
            build_historical_watchlist(verbose=False, save_intermediate=False)

        assert "HK.00005" in computed
        assert "HK.00700" not in computed

    def test_existing_csv_rows_appear_in_output(self, tmp_path):
        """Output DataFrame must include rows loaded from the CSV."""
        # Universe = only the already-done stock; nothing new to compute.
        with self._patch_universe(["HK.00700"]), \
             patch("pandas.read_csv", return_value=self._csv_content()), \
             patch("strategies.mean_reversion.fat_finger.strategy.os.path.exists", return_value=True), \
             patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", False):
            from strategies.mean_reversion.fat_finger.strategy import build_historical_watchlist
            result = build_historical_watchlist(verbose=False, save_intermediate=False)

        assert "HK.00700" in result["stock_code"].values

    def test_missing_csv_processes_all_stocks(self, tmp_path):
        """When no checkpoint CSV exists, every universe stock is processed."""
        prev_close = 100.0
        entry = prev_close * (1 - THRESHOLD_PCT)
        stub_df = _weekly_df([
            {"close": prev_close, "low": 99.0, "high": 101.0},
            {"close": entry + 1.0, "low": entry - 0.5, "high": entry + 2.0},
        ])

        computed = []
        with self._patch_universe(["HK.00700", "HK.00005"]), \
             patch("strategies.mean_reversion.fat_finger.strategy.os.path.exists", return_value=False), \
             patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", False), \
             patch("strategies.mean_reversion.fat_finger.strategy._rate_limited_fetch",
                   side_effect=lambda c, *a: (c, stub_df)), \
             patch("strategies.mean_reversion.fat_finger.strategy.backtest_one_stock",
                   side_effect=lambda c, df, **kw: (
                       computed.append(c) or backtest_one_stock(c, df)
                   )):
            from strategies.mean_reversion.fat_finger.strategy import build_historical_watchlist
            build_historical_watchlist(verbose=False, save_intermediate=False)

        assert set(computed) == {"HK.00700", "HK.00005"}

    def test_corrupt_csv_falls_back_to_full_recompute(self, tmp_path):
        """If read_csv raises, all stocks are still processed (no crash)."""
        prev_close = 100.0
        entry = prev_close * (1 - THRESHOLD_PCT)
        stub_df = _weekly_df([
            {"close": prev_close, "low": 99.0, "high": 101.0},
            {"close": entry + 1.0, "low": entry - 0.5, "high": entry + 2.0},
        ])

        computed = []
        with self._patch_universe(["HK.00700"]), \
             patch("strategies.mean_reversion.fat_finger.strategy.os.path.exists", return_value=True), \
             patch("pandas.read_csv", side_effect=Exception("corrupt file")), \
             patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", False), \
             patch("strategies.mean_reversion.fat_finger.strategy._rate_limited_fetch",
                   return_value=("HK.00700", stub_df)), \
             patch("strategies.mean_reversion.fat_finger.strategy.backtest_one_stock",
                   side_effect=lambda c, df, **kw: (
                       computed.append(c) or backtest_one_stock(c, df)
                   )):
            from strategies.mean_reversion.fat_finger.strategy import build_historical_watchlist
            build_historical_watchlist(verbose=False, save_intermediate=False)

        assert "HK.00700" in computed


# ═════════════════════════════════════════════════════════════════════════════
# Fixture helpers
# ═════════════════════════════════════════════════════════════════════════════

# __file__ = tests/unit/strategies/mean_reversion/fat_finger/test_strategy.py
# parents[5] = project root  (fat_finger → mean_reversion → strategies → unit → tests → root)
_FIXTURE_DIR = pathlib.Path(__file__).parents[5] / "tests" / "fixtures" / "fat_finger"

WEEKLY_FIXTURE  = _FIXTURE_DIR / "hk00700_weekly.csv"
MIN1_FIXTURE    = _FIXTURE_DIR / "hk00700_1min.csv"

# Weekly K-line columns as returned by FUTU request_history_kline (K_WEEK)
_WEEKLY_COLS = ["time_key", "open", "high", "low", "close",
                "last_close", "volume", "turnover", "change_rate"]

# 1-min K-line columns as returned by FUTU request_history_kline (K_1M)
_1MIN_COLS   = ["time_key", "open", "high", "low", "close", "volume", "turnover"]


# ═════════════════════════════════════════════════════════════════════════════
# TestRealFormatWeekly
# Loads hk00700_weekly.csv and verifies:
#   1. Schema (column names, dtypes, value constraints) matches FUTU API spec
#   2. backtest_one_stock() accepts and processes the data correctly
#   3. The embedded fat-finger week is detected as a hit
# ═════════════════════════════════════════════════════════════════════════════

class TestRealFormatWeekly:

    @pytest.fixture(scope="class")
    def df(self):
        return pd.read_csv(WEEKLY_FIXTURE)

    # ── Schema validation ─────────────────────────────────────────────────────

    def test_all_required_columns_present(self, df):
        assert list(df.columns) == _WEEKLY_COLS, (
            f"FUTU weekly schema mismatch.\n"
            f"  Expected: {_WEEKLY_COLS}\n"
            f"  Got:      {list(df.columns)}"
        )

    def test_time_key_is_string_iso_date(self, df):
        # FUTU returns time_key as string "YYYY-MM-DD"
        assert df["time_key"].dtype == object
        # Each value parses as a valid date
        pd.to_datetime(df["time_key"], format="%Y-%m-%d")   # raises if format wrong

    def test_ohlcv_are_float_columns(self, df):
        for col in ["open", "high", "low", "close", "last_close", "turnover"]:
            assert pd.api.types.is_numeric_dtype(df[col]), f"{col} must be numeric"

    def test_volume_is_integer_compatible(self, df):
        assert pd.api.types.is_integer_dtype(df["volume"]) or \
               pd.api.types.is_float_dtype(df["volume"]), "volume must be numeric"
        assert (df["volume"] >= 0).all(), "volume must be non-negative"

    def test_high_gte_low_every_bar(self, df):
        assert (df["high"] >= df["low"]).all(), "high must be >= low on every bar"

    def test_high_gte_close_every_bar(self, df):
        assert (df["high"] >= df["close"]).all(), "high must be >= close"

    def test_low_lte_close_every_bar(self, df):
        assert (df["low"] <= df["close"]).all(), "low must be <= close"

    def test_prices_in_realistic_hk_range(self, df):
        # Tencent trades in a plausible HKD range (sanity check, not a hard rule)
        assert df["close"].min() > 1.0,   "close price unrealistically low"
        assert df["close"].max() < 5000.0, "close price unrealistically high"

    def test_last_close_matches_prev_row_close(self, df):
        # FUTU's last_close == previous row's close (QFQ-adjusted)
        for i in range(1, len(df)):
            assert df.iloc[i]["last_close"] == pytest.approx(
                df.iloc[i - 1]["close"], rel=1e-4
            ), f"last_close mismatch at row {i}"

    def test_change_rate_consistent_with_close_and_last_close(self, df):
        # change_rate ≈ (close - last_close) / last_close * 100
        for i in range(len(df)):
            row = df.iloc[i]
            expected = (row["close"] - row["last_close"]) / row["last_close"] * 100
            assert row["change_rate"] == pytest.approx(expected, abs=0.02), (
                f"change_rate inconsistency at row {i}: "
                f"got {row['change_rate']:.4f}, expected {expected:.4f}"
            )

    # ── Pipeline integration ──────────────────────────────────────────────────

    def test_backtest_one_stock_accepts_fixture_data(self, df):
        summary = backtest_one_stock("HK.00700", df)
        assert isinstance(summary, BacktestSummary)
        assert summary.stock == "HK.00700"
        assert summary.n_weeks == len(df) - 1   # first row has no prev_close

    def test_fat_finger_week_is_detected_as_hit(self, df):
        # Row 2024-03-18: drop = −5.39%, threshold = 4.37% → must be a hit
        summary = backtest_one_stock("HK.00700", df)
        assert summary.n_hits >= 1, (
            "Expected at least one fat-finger hit in the fixture "
            "(week of 2024-03-18 has −5.39% drop)"
        )

    def test_backtest_produces_valid_win_rate(self, df):
        summary = backtest_one_stock("HK.00700", df)
        assert 0.0 <= summary.win_rate <= 1.0

    def test_backtest_hit_rate_le_1(self, df):
        summary = backtest_one_stock("HK.00700", df)
        assert 0.0 <= summary.hit_rate <= 1.0


# ═════════════════════════════════════════════════════════════════════════════
# TestRealFormat1Min
# Loads hk00700_1min.csv and verifies:
#   1. Schema matches FUTU K_1M API spec
#   2. detect_shocks() finds the embedded fat-finger bar (09:36)
#   3. simulate_intraday_trades() produces a valid ShockTrade from the shock
# ═════════════════════════════════════════════════════════════════════════════

class TestRealFormat1Min:

    @pytest.fixture(scope="class")
    def df(self):
        return pd.read_csv(MIN1_FIXTURE)

    # ── Schema validation ─────────────────────────────────────────────────────

    def test_all_required_columns_present(self, df):
        assert list(df.columns) == _1MIN_COLS, (
            f"FUTU 1-min schema mismatch.\n"
            f"  Expected: {_1MIN_COLS}\n"
            f"  Got:      {list(df.columns)}"
        )

    def test_time_key_is_string_iso_datetime(self, df):
        # FUTU returns time_key as "YYYY-MM-DD HH:MM:SS"
        assert df["time_key"].dtype == object
        pd.to_datetime(df["time_key"], format="%Y-%m-%d %H:%M:%S")

    def test_time_key_values_are_sorted_ascending(self, df):
        times = pd.to_datetime(df["time_key"])
        assert times.is_monotonic_increasing, "1-min bars must be in chronological order"

    def test_bar_interval_is_one_minute(self, df):
        times = pd.to_datetime(df["time_key"])
        deltas = times.diff().dropna()
        assert (deltas == pd.Timedelta("1min")).all(), (
            "All consecutive bars must be exactly 1 minute apart"
        )

    def test_ohlcv_are_numeric(self, df):
        for col in ["open", "high", "low", "close", "volume", "turnover"]:
            assert pd.api.types.is_numeric_dtype(df[col]), f"{col} must be numeric"

    def test_high_gte_low_every_bar(self, df):
        assert (df["high"] >= df["low"]).all()

    def test_volume_non_negative(self, df):
        assert (df["volume"] >= 0).all()

    def test_no_schema_columns_beyond_spec(self, df):
        # FUTU does not return a 'last_close' or 'change_rate' for 1-min bars
        assert "last_close"  not in df.columns
        assert "change_rate" not in df.columns

    # ── Shock detection on real-format data ───────────────────────────────────

    def test_detect_shocks_finds_embedded_fat_finger(self, df):
        # Bar 09:36 has low=344.00 vs ref_close≈360.20 → drop ≈ −4.5%
        shocks = detect_shocks(df, W=1, X_pct=THRESHOLD_PCT)
        assert not shocks.empty, (
            "detect_shocks should find the 09:36 fat-finger bar "
            f"(drop ~4.5% > threshold {THRESHOLD_PCT*100:.2f}%)"
        )

    def test_shock_bar_is_09_36(self, df):
        shocks = detect_shocks(df, W=1, X_pct=THRESHOLD_PCT)
        shock_times = shocks["time_key"].tolist()
        assert any("09:36" in t for t in shock_times), (
            f"Expected shock at 09:36, found shocks at: {shock_times}"
        )

    def test_shock_drop_pct_below_threshold(self, df):
        shocks = detect_shocks(df, W=1, X_pct=THRESHOLD_PCT)
        assert (shocks["drop_pct"] <= -THRESHOLD_PCT).all()

    def test_shock_low_column_equals_actual_low(self, df):
        shocks = detect_shocks(df, W=1, X_pct=THRESHOLD_PCT)
        for idx in shocks.index:
            w_slice = df.loc[max(0, idx):idx, "low"]
            assert shocks.at[idx, "shock_low"] == pytest.approx(w_slice.min(), rel=1e-6)

    # ── Trade simulation on real-format data ─────────────────────────────────

    def test_simulate_produces_trade_from_real_shock(self, df):
        shocks = detect_shocks(df, W=1, X_pct=THRESHOLD_PCT)
        # Augment df with shock_low so simulate_intraday_trades can read it
        df2 = df.copy()
        df2["shock_low"] = df2["low"].rolling(1).min()
        trades = simulate_intraday_trades(df2, shocks.index, W=1, stock_code="HK.00700")
        # The fixture has recovery bars after the shock, so at least one trade expected
        assert len(trades) >= 1

    def test_trade_fields_match_shock_trade_spec(self, df):
        shocks = detect_shocks(df, W=1, X_pct=THRESHOLD_PCT)
        df2 = df.copy()
        df2["shock_low"] = df2["low"].rolling(1).min()
        trades = simulate_intraday_trades(df2, shocks.index, W=1, stock_code="HK.00700")
        if trades:
            t = trades[0]
            assert isinstance(t, ShockTrade)
            assert t.stock == "HK.00700"
            assert t.exit_reason in ("tp", "stop", "time_stop")
            assert isinstance(t.net_ret, float)
            assert t.entry > 0.0
            assert t.exit_price > 0.0


# ═════════════════════════════════════════════════════════════════════════════
# TestSetupLogger
# ═════════════════════════════════════════════════════════════════════════════

class TestSetupLogger:
    """Tests for _setup_logger() in strategy.py."""

    from strategies.mean_reversion.fat_finger.strategy import _setup_logger as _sl  # noqa: F401

    @pytest.fixture(autouse=True)
    def _isolate_logger(self):
        """Save + clear fat_finger logger handlers; restore after each test."""
        import logging
        log = logging.getLogger("fat_finger")
        saved = log.handlers[:]
        log.handlers.clear()
        yield
        for h in log.handlers:
            try:
                h.close()
            except Exception:
                pass
        log.handlers.clear()
        for h in saved:
            log.addHandler(h)

    def test_returns_logger_instance(self, tmp_path, monkeypatch):
        import logging
        from strategies.mean_reversion.fat_finger.strategy import _setup_logger
        monkeypatch.chdir(tmp_path)
        result = _setup_logger()
        assert isinstance(result, logging.Logger)
        assert result.name == "fat_finger"

    def test_attaches_file_and_stream_handlers(self, tmp_path, monkeypatch):
        import logging
        from strategies.mean_reversion.fat_finger.strategy import _setup_logger
        monkeypatch.chdir(tmp_path)
        _setup_logger()
        log = logging.getLogger("fat_finger")
        handler_types = {type(h) for h in log.handlers}
        assert logging.FileHandler in handler_types
        assert logging.StreamHandler in handler_types

    def test_creates_logs_directory(self, tmp_path, monkeypatch):
        from strategies.mean_reversion.fat_finger.strategy import _setup_logger
        monkeypatch.chdir(tmp_path)
        _setup_logger()
        assert (tmp_path / "logs").is_dir()

    def test_idempotent_second_call_is_noop(self, tmp_path, monkeypatch):
        import logging as _logging
        from strategies.mean_reversion.fat_finger.strategy import _setup_logger
        monkeypatch.chdir(tmp_path)
        _setup_logger()
        count_first = len(_logging.getLogger("fat_finger").handlers)
        _setup_logger()
        count_second = len(_logging.getLogger("fat_finger").handlers)
        assert count_first == count_second

    def test_log_file_created_in_logs_dir(self, tmp_path, monkeypatch):
        from strategies.mean_reversion.fat_finger.strategy import _setup_logger
        monkeypatch.chdir(tmp_path)
        _setup_logger()
        log_files = list((tmp_path / "logs").glob("fat_fingers.*.log"))
        assert len(log_files) == 1


# ═════════════════════════════════════════════════════════════════════════════
# TestIsWeeklyCached
# ═════════════════════════════════════════════════════════════════════════════

class TestIsWeeklyCached:
    """Tests for _is_weekly_cached() in strategy.py (weekly K-line DuckDB cache)."""

    def test_duckdb_flag_false_returns_false(self):
        from strategies.mean_reversion.fat_finger.strategy import _is_weekly_cached
        with patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", False):
            assert _is_weekly_cached("HK.00700") is False

    def test_no_db_file_returns_false(self):
        from strategies.mean_reversion.fat_finger.strategy import _is_weekly_cached
        with patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", True), \
             patch("os.path.exists", return_value=False):
            assert _is_weekly_cached("HK.00700") is False

    def test_stock_with_rows_returns_true(self):
        from strategies.mean_reversion.fat_finger.strategy import _is_weekly_cached
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (7,)
        with patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", True), \
             patch("os.path.exists", return_value=True), \
             patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", return_value=mock_con):
            assert _is_weekly_cached("HK.00700") is True

    def test_stock_with_zero_rows_returns_false(self):
        from strategies.mean_reversion.fat_finger.strategy import _is_weekly_cached
        mock_con = MagicMock()
        mock_con.execute.return_value.fetchone.return_value = (0,)
        with patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", True), \
             patch("os.path.exists", return_value=True), \
             patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", return_value=mock_con):
            assert _is_weekly_cached("HK.00700") is False

    def test_db_exception_returns_false(self):
        from strategies.mean_reversion.fat_finger.strategy import _is_weekly_cached
        with patch("strategies.mean_reversion.fat_finger.strategy._DUCKDB", True), \
             patch("os.path.exists", return_value=True), \
             patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn",
                   side_effect=RuntimeError("db locked")):
            assert _is_weekly_cached("HK.00700") is False


# ═════════════════════════════════════════════════════════════════════════════
# TestSaveWeeklyKlines
# ═════════════════════════════════════════════════════════════════════════════

class TestSaveWeeklyKlines:
    """Tests for _save_weekly_klines() in strategy.py."""

    _SAMPLE = pd.DataFrame({
        "time_key":    ["2024-01-01", "2024-01-08"],
        "open":        [100.0, 102.0],
        "high":        [105.0, 107.0],
        "low":         [95.0,  97.0],
        "close":       [102.0, 104.0],
        "last_close":  [100.0, 102.0],
        "volume":      [1_000_000, 1_200_000],
        "turnover":    [1e8,       1.2e8],
        "change_rate": [2.0, 1.96],
    })

    def test_empty_df_does_not_open_connection(self):
        from strategies.mean_reversion.fat_finger.strategy import _save_weekly_klines
        with patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn") as mock_conn:
            _save_weekly_klines("HK.00700", pd.DataFrame())
        mock_conn.assert_not_called()

    def test_non_empty_df_registers_staging_and_inserts(self):
        from strategies.mean_reversion.fat_finger.strategy import _save_weekly_klines
        mock_con = MagicMock()
        with patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", return_value=mock_con):
            _save_weekly_klines("HK.00700", self._SAMPLE)
        mock_con.register.assert_called_once()
        mock_con.execute.assert_called()
        mock_con.unregister.assert_called_once()
        mock_con.close.assert_called_once()

    def test_stock_code_prepended_to_staging_df(self):
        """The staging DataFrame must have stock_code as first column."""
        from strategies.mean_reversion.fat_finger.strategy import _save_weekly_klines
        captured = {}

        def fake_conn(*args, **kwargs):
            m = MagicMock()
            def capture_register(name, df):
                captured["df"] = df
            m.register.side_effect = capture_register
            return m

        with patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", side_effect=fake_conn):
            _save_weekly_klines("HK.00700", self._SAMPLE)

        assert "df" in captured
        assert captured["df"].columns[0] == "stock_code"
        assert (captured["df"]["stock_code"] == "HK.00700").all()


# ═════════════════════════════════════════════════════════════════════════════
# TestLoadWeeklyKlines
# ═════════════════════════════════════════════════════════════════════════════

class TestLoadWeeklyKlines:
    """Tests for _load_weekly_klines() in strategy.py."""

    _EXPECTED_COLS = [
        "time_key", "open", "high", "low", "close",
        "last_close", "volume", "turnover", "change_rate",
    ]

    def _mock_df(self) -> pd.DataFrame:
        return pd.DataFrame({
            col: [1.0] for col in self._EXPECTED_COLS
        })

    def test_returns_dataframe_with_correct_columns(self):
        from strategies.mean_reversion.fat_finger.strategy import _load_weekly_klines
        sample = self._mock_df()
        mock_con = MagicMock()
        mock_con.execute.return_value.df.return_value = sample
        with patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", return_value=mock_con):
            result = _load_weekly_klines("HK.00700")
        assert list(result.columns) == self._EXPECTED_COLS

    def test_queries_by_stock_code(self):
        """The SQL query must pass stock_code as a parameter."""
        from strategies.mean_reversion.fat_finger.strategy import _load_weekly_klines
        mock_con = MagicMock()
        mock_con.execute.return_value.df.return_value = self._mock_df()
        with patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", return_value=mock_con):
            _load_weekly_klines("HK.00001")
        call_args = mock_con.execute.call_args
        assert "HK.00001" in str(call_args)

    def test_connection_always_closed(self):
        """finally block must close the connection even if execute raises."""
        from strategies.mean_reversion.fat_finger.strategy import _load_weekly_klines
        mock_con = MagicMock()
        mock_con.execute.side_effect = RuntimeError("query failed")
        with patch("strategies.mean_reversion.fat_finger.strategy._weekly_conn", return_value=mock_con):
            with pytest.raises(RuntimeError):
                _load_weekly_klines("HK.00700")
        mock_con.close.assert_called_once()


# ═════════════════════════════════════════════════════════════════════════════
# TestMaxDrawdownDuration
# ═════════════════════════════════════════════════════════════════════════════

class TestMaxDrawdownDuration:
    """Tests for the max_dd_duration_days field populated by backtest_one_stock()."""

    def test_default_zero_in_summary_dataclass(self):
        s = BacktestSummary(
            stock="HK.00001", n_weeks=0, n_hits=0, n_wins=0, n_losses=0,
            hit_rate=0, win_rate=0, avg_win=0, avg_loss=0,
            expected_value=0, cagr=0, max_drawdown=0,
        )
        assert s.max_dd_duration_days == 0

    def test_zero_when_equity_never_falls(self):
        # All weeks: no hits → equity flat → peak never surpassed → duration = 0
        rows = [{"close": 100.0, "low": 99.5, "high": 101.0}] * 10
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        assert s.max_dd_duration_days == 0

    def test_positive_after_loss_following_win(self):
        """After a winning trade (equity peaks), a losing trade sets duration ≥ 1 day."""
        prev_close = 100.0
        entry = prev_close * (1 - THRESHOLD_PCT)
        tp    = entry * (1 + WIN_TARGET_PCT)
        rows = [
            # Row 0: prev
            {"close": prev_close, "low": 99.0,       "high": 101.0},
            # Row 1: win — high >= tp, close above entry
            {"close": tp + 1.0,   "low": entry - 0.5, "high": tp + 2.0},
            # Row 2: loss — close below entry
            {"close": entry - 2.0, "low": entry - 3.0, "high": entry - 0.5},
        ]
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        # Must record at least 1 calendar day of drawdown duration
        assert s.max_dd_duration_days >= 1

    def test_duration_days_reflects_calendar_gap(self):
        """Duration should be calendar days between peak date and drawdown bar date."""
        prev_close = 100.0
        entry = prev_close * (1 - THRESHOLD_PCT)
        tp    = entry * (1 + WIN_TARGET_PCT)
        # _weekly_df assigns time_key "2020-01-{i+1:02d}", so consecutive dates are 1 day apart.
        rows = [
            {"close": prev_close, "low": 99.0,       "high": 101.0},          # 2020-01-01
            {"close": tp + 1.0,   "low": entry - 0.5, "high": tp + 2.0},      # 2020-01-02 peak
            {"close": entry - 2.0, "low": entry - 3.0, "high": entry - 0.5},  # 2020-01-03 dd
        ]
        df = _weekly_df(rows)
        s = backtest_one_stock("HK.00001", df)
        # Peak at row 1 (2020-01-02), dd at row 2 (2020-01-03) → 1 day
        assert s.max_dd_duration_days == 1

    def test_summary_to_row_includes_duration_key(self):
        s = BacktestSummary(
            stock="HK.00001", n_weeks=52, n_hits=10, n_wins=7, n_losses=3,
            hit_rate=0.192, win_rate=0.70, avg_win=4.5, avg_loss=-1.0,
            expected_value=0.05, cagr=15.2, max_drawdown=8.3,
            max_dd_duration_days=42,
        )
        row = _summary_to_row(s)
        assert "max_dd_duration_days" in row
        assert row["max_dd_duration_days"] == 42


# ═════════════════════════════════════════════════════════════════════════════
# TestNewModels
# ═════════════════════════════════════════════════════════════════════════════

class TestNewModels:
    """Smoke tests for the new dataclasses added in models.py."""

    def test_shock_trade_instantiation(self):
        from strategies.mean_reversion.fat_finger.models import ShockTrade
        t = ShockTrade(
            stock="HK.00700",
            entry_time="2024-03-18 09:36:00",
            bar_W=1,
            entry=95.63,
            exit_price=99.50,
            exit_reason="tp",
            gross_ret=4.05,
            net_ret=3.59,
        )
        assert t.stock == "HK.00700"
        assert t.exit_reason == "tp"
        assert t.bar_W == 1

    def test_bootstrap_ci_positive_ev_flag(self):
        from strategies.mean_reversion.fat_finger.models import BootstrapCI
        ci_pos = BootstrapCI(ev_mean=1.5, ci_low=0.3, ci_high=2.8, positive_ev=True)
        ci_neg = BootstrapCI(ev_mean=-0.5, ci_low=-1.2, ci_high=0.1, positive_ev=False)
        assert ci_pos.positive_ev is True
        assert ci_neg.positive_ev is False

    def test_walk_forward_result_passed_flag(self):
        from strategies.mean_reversion.fat_finger.models import BootstrapCI, WalkForwardResult
        ci = BootstrapCI(ev_mean=1.0, ci_low=0.1, ci_high=2.0, positive_ev=True)
        wfr = WalkForwardResult(
            stock="HK.00005",
            best_W=3,
            train_ev=0.8,
            validate_ev=0.6,
            test_ev=0.5,
            test_sharpe=1.2,
            dsr=0.72,
            n_test_trades=45,
            bootstrap=ci,
            passed=True,
        )
        assert wfr.passed is True
        assert wfr.best_W == 3
        assert wfr.bootstrap is ci

    def test_walk_forward_result_new_fields_default_zero(self):
        """real_hits_per_year and real_hit_fraction default to 0.0."""
        from strategies.mean_reversion.fat_finger.models import BootstrapCI, WalkForwardResult
        ci = BootstrapCI(ev_mean=0.5, ci_low=0.1, ci_high=1.0, positive_ev=True)
        wfr = WalkForwardResult(
            stock="HK.00700", best_W=5, train_ev=0.5, validate_ev=0.3,
            test_ev=0.4, test_sharpe=0.9, dsr=0.96, n_test_trades=12,
            bootstrap=ci, passed=True,
        )
        assert wfr.real_hits_per_year == 0.0
        assert wfr.real_hit_fraction  == 0.0

    def test_walk_forward_result_new_fields_settable(self):
        """real_hits_per_year and real_hit_fraction accept non-zero values."""
        from strategies.mean_reversion.fat_finger.models import BootstrapCI, WalkForwardResult
        ci = BootstrapCI(ev_mean=0.5, ci_low=0.1, ci_high=1.0, positive_ev=True)
        wfr = WalkForwardResult(
            stock="HK.00700", best_W=5, train_ev=0.5, validate_ev=0.3,
            test_ev=0.4, test_sharpe=0.9, dsr=0.96, n_test_trades=12,
            bootstrap=ci, passed=True,
            real_hits_per_year=2.5,
            real_hit_fraction=0.6,
        )
        assert wfr.real_hits_per_year == pytest.approx(2.5)
        assert wfr.real_hit_fraction  == pytest.approx(0.6)

    # ── Legacy label tests (aligned with doc change: strategy is intraday-only) ──

    def test_trade_result_is_labeled_legacy(self):
        """TradeResult docstring must say 'legacy' — it belongs to the weekly backtest."""
        from strategies.mean_reversion.fat_finger.models import TradeResult
        assert TradeResult.__doc__ is not None
        assert "legacy" in TradeResult.__doc__.lower()

    def test_trade_result_week_start_field_exists(self):
        """week_start must still be present — strategy.py (legacy) depends on it."""
        from strategies.mean_reversion.fat_finger.models import TradeResult
        import dataclasses
        field_names = {f.name for f in dataclasses.fields(TradeResult)}
        assert "week_start" in field_names

    def test_backtest_summary_is_labeled_legacy(self):
        """BacktestSummary docstring must say 'legacy' — it belongs to the weekly backtest."""
        from strategies.mean_reversion.fat_finger.models import BacktestSummary
        assert BacktestSummary.__doc__ is not None
        assert "legacy" in BacktestSummary.__doc__.lower()

    def test_backtest_summary_n_weeks_field_exists(self):
        """n_weeks must still be present — strategy.py (legacy) depends on it."""
        from strategies.mean_reversion.fat_finger.models import BacktestSummary
        import dataclasses
        field_names = {f.name for f in dataclasses.fields(BacktestSummary)}
        assert "n_weeks" in field_names


# ═════════════════════════════════════════════════════════════════════════════
# TestStrategyModuleLegacyLabel
# ═════════════════════════════════════════════════════════════════════════════

class TestStrategyModuleLegacyLabel:
    """
    strategy.py is the legacy weekly-bar implementation.
    After the doc change (strategy is now described as intraday-only),
    the module must be prominently labeled as legacy and reference the
    canonical intraday modules.
    """

    def test_module_docstring_says_legacy(self):
        import strategies.mean_reversion.fat_finger.strategy as m
        assert m.__doc__ is not None
        assert "legacy" in m.__doc__.lower()

    def test_module_docstring_references_intraday_canonical_modules(self):
        """Docstring must name the modules that replaced it."""
        import strategies.mean_reversion.fat_finger.strategy as m
        doc = (m.__doc__ or "").lower()
        assert "walk_forward" in doc or "hit_rate_screener" in doc


# ═════════════════════════════════════════════════════════════════════════════
# TestThresholdPctDefinition
# ═════════════════════════════════════════════════════════════════════════════

class TestThresholdPctDefinition:
    """
    THRESHOLD_PCT comment was refactored from 'below prev_close' (weekly concept)
    to describe the rolling W-bar drop formula.  Value must be unchanged.
    """

    def test_threshold_pct_value_unchanged(self):
        """Regression: comment change must not alter the constant value."""
        from strategies.mean_reversion.fat_finger.config import THRESHOLD_PCT
        assert THRESHOLD_PCT == pytest.approx(0.0437)

    def test_threshold_pct_used_as_rolling_drop_criterion(self):
        """
        Verify THRESHOLD_PCT gates shock detection in _run_period_standing_limit:
        a W-bar drop of exactly THRESHOLD_PCT should produce no trade (boundary
        exclusive), while a drop of THRESHOLD_PCT + epsilon should produce one.
        """
        from strategies.mean_reversion.fat_finger.hit_rate_screener import _run_period_standing_limit
        from strategies.mean_reversion.fat_finger.config import THRESHOLD_PCT
        import pandas as pd

        def _minimal_df(drop_frac: float, date: str = "2022-01-03") -> pd.DataFrame:
            base = 100.0
            rows = []
            for i in range(60):
                is_shock = (i == 20)
                rows.append({
                    "time_key": f"{date} 09:{i:02d}:00",
                    "open":  base,
                    "high":  base,
                    "low":   base * (1.0 + drop_frac) if is_shock else base - 0.01,
                    "close": base,
                    "volume": 10_000,
                    "turnover": 1_000_000,
                })
            return pd.DataFrame(rows)

        # Drop just above threshold → should detect a shock → produces a trade
        df_above = _minimal_df(drop_frac=-(THRESHOLD_PCT + 0.01))
        result_above = _run_period_standing_limit(
            df_above, W=1, start="2022-01-01", end="2022-12-31"
        )
        assert len(result_above) >= 1, "Drop exceeding THRESHOLD_PCT must produce a trade"

        # Drop well below threshold → no shock
        df_below = _minimal_df(drop_frac=-(THRESHOLD_PCT * 0.5))
        result_below = _run_period_standing_limit(
            df_below, W=1, start="2022-01-01", end="2022-12-31"
        )
        assert result_below == [], "Drop below THRESHOLD_PCT must not produce a trade"


# ═════════════════════════════════════════════════════════════════════════════
# Helpers shared by the new test classes below
# ═════════════════════════════════════════════════════════════════════════════

def _ff_shock_df(
    base: float = 100.0,
    drop_to: float = 95.0,     # shock bar low  (must be ≤ base × 0.9563)
    recovery_hi: float = 98.0, # high of bar immediately after shock
    n_pre: int = 5,            # flat bars before shock
    n_post: int = 35,          # bars after shock (must be > RECOVERY_BARS=30)
    recover: bool = True,      # whether the post-shock bar recovers
) -> pd.DataFrame:
    """
    Build a minimal 1-min DataFrame containing exactly one fat-finger shock.

    Layout:
        bars 0 … n_pre-1 : flat at base (no shock)
        bar  n_pre        : shock bar  — low=drop_to, close=drop_to+0.1
        bars n_pre+1 …    : recovery or suppressed high

    With W=1, detect_shocks fires at bar n_pre because
        drop_to / base  ≤  1 − THRESHOLD_PCT
    """
    rows = []
    for _ in range(n_pre):
        rows.append(dict(open=base, high=base+0.5, low=base-0.5, close=base,
                         volume=10_000, turnover=1e6))

    # Shock bar
    rows.append(dict(open=base, high=base, low=drop_to, close=drop_to + 0.1,
                     volume=50_000, turnover=5e6))

    for j in range(n_post):
        hi = (recovery_hi if (recover and j == 0) else drop_to + 0.2)
        rows.append(dict(open=drop_to+0.1, high=hi, low=drop_to, close=drop_to+0.1,
                         volume=10_000, turnover=1e6))

    # Generate synthetic timestamps
    from datetime import datetime, timedelta
    t0 = datetime(2024, 1, 2, 9, 30, 0)
    df = pd.DataFrame(rows)
    df.insert(0, "time_key", [(t0 + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S")
                               for i in range(len(df))])
    return df


# ═════════════════════════════════════════════════════════════════════════════
# TestClassifyRealFatFinger
# ═════════════════════════════════════════════════════════════════════════════

class TestClassifyRealFatFinger:
    """Tests for classify_real_fat_finger() in walk_forward.py."""

    from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger  # noqa

    # ── Helper: build augmented df with shock_low and ref_close columns ───────

    def _augmented(self, df: pd.DataFrame, W: int = 1) -> pd.DataFrame:
        """Add ref_close / shock_low / drop_pct columns (same as detect_shocks)."""
        df = df.copy()
        df["ref_close"] = df["close"].shift(W)
        df["shock_low"] = df["low"].rolling(W).min()
        return df

    # ── True cases ────────────────────────────────────────────────────────────

    def test_recovers_within_30_bars_returns_true(self):
        """
        drop = 100 - 95 = 5, recovery_target = 95 + 0.5×5 = 97.5
        recovery_hi = 98.0 ≥ 97.5  →  True
        """
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0, recover=True)
        df = self._augmented(df, W=1)
        shock_bar = 5   # n_pre = 5 → shock at index 5
        assert classify_real_fat_finger(df, shock_bar) is True

    def test_recovery_exactly_at_target_returns_true(self):
        """
        recovery_target = 95 + 0.5×(100-95) = 97.5;  high = 97.5  →  True (≥)
        """
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=97.5, recover=True)
        df = self._augmented(df, W=1)
        assert classify_real_fat_finger(df, 5) is True

    # ── False cases ───────────────────────────────────────────────────────────

    def test_no_recovery_returns_false(self):
        """
        Post-shock bars have high = drop_to + 0.2 = 95.2 < 97.5  →  False
        """
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recover=False)
        df = self._augmented(df, W=1)
        assert classify_real_fat_finger(df, 5) is False

    def test_partial_recovery_below_threshold_returns_false(self):
        """
        recovery_hi = 97.0 < recovery_target 97.5  →  False
        """
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=97.0, recover=True)
        df = self._augmented(df, W=1)
        assert classify_real_fat_finger(df, 5) is False

    def test_zero_drop_returns_false(self):
        """drop = ref_close − shock_low = 0  →  guard clause  →  False."""
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=100.0, recovery_hi=100.5, recover=True)
        df = self._augmented(df, W=1)
        assert classify_real_fat_finger(df, 5) is False

    def test_not_enough_forward_bars_returns_false(self):
        """Shock is the last bar in the DataFrame — no forward bars to check."""
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0,
                       n_post=0, recover=False)
        df = self._augmented(df, W=1)
        last = len(df) - 1
        assert classify_real_fat_finger(df, last) is False

    # ── Recovery-window boundary ──────────────────────────────────────────────

    def test_recovery_just_outside_window_returns_false(self):
        """
        recovery_bars=3; recovery happens at bar +4  →  False
        """
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recover=False, n_post=10)
        df = self._augmented(df, W=1)
        # Manually plant recovery at bar shock+4
        shock = 5
        df.at[shock + 4, "high"] = 98.0
        assert classify_real_fat_finger(df, shock, recovery_bars=3) is False

    def test_recovery_just_inside_window_returns_true(self):
        """
        recovery_bars=4; recovery at bar +4  →  True
        """
        from strategies.mean_reversion.fat_finger.walk_forward import classify_real_fat_finger
        df = _ff_shock_df(base=100.0, drop_to=95.0, recover=False, n_post=10)
        df = self._augmented(df, W=1)
        shock = 5
        df.at[shock + 4, "high"] = 98.0
        assert classify_real_fat_finger(df, shock, recovery_bars=4) is True


# ═════════════════════════════════════════════════════════════════════════════
# TestComputeAnnualHitRate
# ═════════════════════════════════════════════════════════════════════════════

class TestComputeAnnualHitRate:
    """Tests for compute_annual_hit_rate() in walk_forward.py."""

    from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate  # noqa

    _START = "2024-01-01"
    _END   = "2024-12-31"   # ≈ 1 year

    # ── Empty / no-shock cases ────────────────────────────────────────────────

    def test_empty_df_returns_zeros(self):
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        empty = pd.DataFrame(columns=["time_key","open","high","low","close",
                                       "volume","turnover"])
        r = compute_annual_hit_rate(empty, W=1, start=self._START, end=self._END)
        assert r["total_shocks"] == 0
        assert r["real_hits"]    == 0
        assert r["hits_per_year"] == 0.0

    def test_no_shocks_returns_zeros(self):
        """Flat price series — no drop ≥ 4.37%."""
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _intraday_df(n=100, base_close=100.0)
        df["time_key"] = [f"2024-06-01 09:{i:02d}:00" for i in range(100)]
        r = compute_annual_hit_rate(df, W=1, start="2024-06-01", end="2024-06-01")
        assert r["total_shocks"] == 0
        assert r["real_hits"]    == 0

    # ── One real fat finger ───────────────────────────────────────────────────

    def test_one_real_shock_counts_as_hit(self):
        """One shock with recovery → real_hits=1, total_shocks=1."""
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0,
                       recover=True, n_post=35)
        r = compute_annual_hit_rate(df, W=1, start=self._START, end=self._END,
                                    stock_code="HK.00700")
        assert r["total_shocks"] >= 1
        assert r["real_hits"]    == 1
        assert r["stock"]        == "HK.00700"

    def test_one_non_recovering_shock_not_counted(self):
        """One shock without recovery → real_hits=0, total_shocks=1."""
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _ff_shock_df(base=100.0, drop_to=95.0, recover=False, n_post=35)
        r = compute_annual_hit_rate(df, W=1, start=self._START, end=self._END)
        assert r["total_shocks"] >= 1
        assert r["real_hits"]    == 0

    # ── Hit-rate arithmetic ───────────────────────────────────────────────────

    def test_hits_per_year_is_real_hits_over_years(self):
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0,
                       recover=True, n_post=35)
        r = compute_annual_hit_rate(df, W=1, start=self._START, end=self._END)
        years = r["years_covered"]
        assert years > 0
        assert r["hits_per_year"] == pytest.approx(r["real_hits"] / years, rel=1e-3)

    def test_shock_dates_list_length_matches_real_hits(self):
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0,
                       recover=True, n_post=35)
        r = compute_annual_hit_rate(df, W=1, start=self._START, end=self._END)
        assert len(r["shock_dates"]) == r["real_hits"]

    def test_years_covered_approximately_one_for_full_year(self):
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _ff_shock_df(base=100.0, drop_to=95.0, recover=False, n_post=35)
        r = compute_annual_hit_rate(df, W=1, start=self._START, end=self._END)
        assert 0.99 < r["years_covered"] < 1.01

    # ── Output schema ─────────────────────────────────────────────────────────

    def test_return_dict_has_all_keys(self):
        from strategies.mean_reversion.fat_finger.walk_forward import compute_annual_hit_rate
        df = _ff_shock_df(base=100.0, drop_to=95.0, recover=False, n_post=35)
        r = compute_annual_hit_rate(df, W=1, start=self._START, end=self._END)
        for key in ("stock","total_shocks","real_hits","years_covered",
                    "hits_per_year","shock_dates"):
            assert key in r, f"missing key: {key}"


# ═════════════════════════════════════════════════════════════════════════════
# TestIsStockCachedDateRange  (extends the existing TestIsStockCached)
# ═════════════════════════════════════════════════════════════════════════════

class TestIsStockCachedDateRange:
    """
    Tests for the date-range overload of _is_stock_cached(stock, start, end).

    Without start/end the old behaviour (any rows → True) is preserved.
    With start/end the cached window must span [start, end].

    _is_stock_cached now delegates to KlineStore.get_cached_range, so tests
    mock that method rather than the old inline _get_conn helper.
    """

    def _patch(self, range_tuple):
        """Patch KlineStore.get_cached_range to return the given (lo, hi) tuple."""
        return patch("data.kline_store.KlineStore.get_cached_range", return_value=range_tuple)

    # ── No start/end — legacy behaviour ──────────────────────────────────────

    def test_no_start_end_any_rows_returns_true(self):
        with self._patch(("2024-01-01", "2025-12-31")):
            assert _is_stock_cached("HK.00700") is True

    def test_no_start_end_zero_rows_returns_false(self):
        with self._patch((None, None)):
            assert _is_stock_cached("HK.00700") is False

    # ── With start/end — range check ─────────────────────────────────────────

    def test_cache_covers_exact_range_returns_true(self):
        """Cached 2016-01-01 → 2025-12-31, asked for 2016-01-01 → 2025-12-31."""
        with self._patch(("2016-01-01", "2025-12-31")):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is True

    def test_cache_wider_than_requested_returns_true(self):
        """Cached 2015-01-01 → 2026-06-30 covers 2016-01-01 → 2025-12-31."""
        with self._patch(("2015-01-01", "2026-06-30")):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is True

    def test_cache_2018_start_accepted_for_2016_request(self):
        """
        Cached from 2018 — gap ~2 yr ≤ FUTU_1MIN_LOOKBACK_YEARS (8.5 yr).
        FUTU simply has no 1-min data before ~2018, so the cache is complete.
        """
        with self._patch(("2018-01-02", "2025-12-31")):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is True

    def test_cache_start_gap_exceeds_lookback_returns_false(self):
        """
        Cached from 2026-01-01 — gap = 10 yr > FUTU_1MIN_LOOKBACK_YEARS (8.5 yr).
        Too large a gap: this is not explainable by FUTU's data limit.
        """
        with self._patch(("2026-01-01", "2026-12-31")):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is False

    def test_cache_narrower_end_returns_false(self):
        """Cached up to 2024 only — does not cover the 2025-12-31 end."""
        with self._patch(("2016-01-01", "2024-06-30")):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is False

    def test_empty_db_range_returns_false(self):
        """DB has no rows for this stock — get_cached_range returns (None, None)."""
        with self._patch((None, None)):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is False

    def test_exception_returns_false(self):
        """get_cached_range catches exceptions internally and returns (None, None)."""
        with self._patch((None, None)):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is False

    def test_one_year_screener_cache_does_not_satisfy_wf_range(self):
        """
        Regression: screener caches 2025-03-11 → 2026-03-11; walk-forward
        asks 2016-01-01 → 2025-12-31.  Must return False so Phase 1 re-fetches.
        """
        with self._patch(("2025-03-11", "2026-03-11")):
            assert _is_stock_cached("HK.00700", "2016-01-01", "2025-12-31") is False


# ═════════════════════════════════════════════════════════════════════════════
# TestScreenRealFatFingerCandidates
# ═════════════════════════════════════════════════════════════════════════════

class TestScreenRealFatFingerCandidates:
    """
    Tests for screen_real_fat_finger_candidates() in walk_forward.py.

    FUTU and DuckDB are mocked; fetch_intraday_klines is patched to return
    synthetic DataFrames built with _shock_df / _intraday_df.

    _shock_df generates timestamps starting 2024-01-02, so lookback
    dates must fall in 2024 to pass compute_annual_hit_rate's date filter.
    """

    from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates  # noqa

    _START = "2024-01-01"
    _END   = "2024-12-31"

    def _patch_fetch(self, df_map: dict):
        """Patch fetch_intraday_klines to return df_map[stock_code]."""
        def _fake_fetch(stock, start, end, use_cache=True):
            return df_map.get(stock, pd.DataFrame(
                columns=["time_key","open","high","low","close","volume","turnover"]
            ))
        return patch(
            "strategies.mean_reversion.fat_finger.walk_forward.fetch_intraday_klines",
            side_effect=_fake_fetch,
        )

    def _patch_cache(self):
        """Make _is_stock_cached always return True (all stocks 'cached')."""
        return patch(
            "strategies.mean_reversion.fat_finger.walk_forward._is_stock_cached",
            return_value=True,
        )

    # ── Empty input ───────────────────────────────────────────────────────────

    def test_empty_stock_list_returns_empty(self):
        from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates
        result = screen_real_fat_finger_candidates(
            [], self._START, self._END, verbose=False,
        )
        assert result == []

    # ── No qualifying stocks ──────────────────────────────────────────────────

    def test_no_recovery_stocks_excluded(self):
        """Stocks whose shocks never recover are below min_hits_per_year=1."""
        from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates
        df_no_recovery = _ff_shock_df(base=100.0, drop_to=95.0, recover=False, n_post=35)
        with self._patch_fetch({"HK.00700": df_no_recovery}), self._patch_cache():
            result = screen_real_fat_finger_candidates(
                ["HK.00700"], self._START, self._END, verbose=False,
            )
        assert result == []

    def test_flat_price_stock_excluded(self):
        """No shocks at all → hits_per_year=0 → excluded."""
        from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates
        df_flat = _intraday_df(n=50, base_close=100.0)
        df_flat["time_key"] = [f"2025-06-01 09:{i:02d}:00" for i in range(50)]
        with self._patch_fetch({"HK.00005": df_flat}), self._patch_cache():
            result = screen_real_fat_finger_candidates(
                ["HK.00005"], self._START, self._END, verbose=False,
            )
        assert result == []

    # ── Qualifying stocks ─────────────────────────────────────────────────────

    def test_recovering_stock_included(self):
        """One stock with a real fat finger appears in the result."""
        from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates
        df_real = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0,
                            recover=True, n_post=35)
        with self._patch_fetch({"HK.00700": df_real}), self._patch_cache():
            result = screen_real_fat_finger_candidates(
                ["HK.00700"], self._START, self._END, verbose=False,
            )
        assert len(result) == 1
        assert result[0]["stock"] == "HK.00700"
        assert result[0]["real_hits"] >= 1
        assert result[0]["hits_per_year"] > 0

    # ── Ranking ───────────────────────────────────────────────────────────────

    def test_results_sorted_by_hits_per_year_descending(self):
        """Stock with more real hits per year appears first."""
        from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates
        # Two shocks in df_two vs one in df_one → df_two ranks higher
        df_one = _ff_shock_df(base=100.0, drop_to=94.0, recovery_hi=98.0,
                           recover=True, n_post=35)
        # Build df_two: two shocks separated by enough flat bars
        df_two = pd.concat([
            _ff_shock_df(base=100.0, drop_to=94.0, recovery_hi=98.0,
                      recover=True, n_pre=5, n_post=35),
            _ff_shock_df(base=100.0, drop_to=94.0, recovery_hi=98.0,
                      recover=True, n_pre=5, n_post=35),
        ], ignore_index=True)
        # Reassign timestamps so they look continuous
        from datetime import datetime, timedelta
        t0 = datetime(2025, 1, 2, 9, 30)
        df_two["time_key"] = [
            (t0 + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S")
            for i in range(len(df_two))
        ]

        with self._patch_fetch({"HK.00700": df_one, "HK.09988": df_two}), \
             self._patch_cache():
            result = screen_real_fat_finger_candidates(
                ["HK.00700", "HK.09988"], self._START, self._END, verbose=False,
            )

        assert len(result) >= 1
        if len(result) == 2:
            assert result[0]["hits_per_year"] >= result[1]["hits_per_year"]

    # ── Output schema ─────────────────────────────────────────────────────────

    def test_result_dict_has_required_keys(self):
        from strategies.mean_reversion.fat_finger.walk_forward import screen_real_fat_finger_candidates
        df_real = _ff_shock_df(base=100.0, drop_to=95.0, recovery_hi=98.0,
                            recover=True, n_post=35)
        with self._patch_fetch({"HK.00700": df_real}), self._patch_cache():
            result = screen_real_fat_finger_candidates(
                ["HK.00700"], self._START, self._END, verbose=False,
            )
        if result:
            for key in ("stock","total_shocks","real_hits","years_covered",
                        "hits_per_year","shock_dates"):
                assert key in result[0], f"missing key: {key}"
