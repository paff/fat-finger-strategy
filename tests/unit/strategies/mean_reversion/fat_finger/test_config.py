"""
Unit Tests — strategies/mean_reversion/fat_finger/config.py
============================================================
Covers:
    KLINE_CACHE_DB path — must point to data/kline_cache/klines.duckdb
                          (moved from strategies/.../ on 2026-03-17)
    ROUND_TRIP_COST     — must reflect real FUTU commission + slippage at 100k HKD
                          (updated 2026-04-02 from empirical FUTU deal data)
    SLIPPAGE_ONE_WAY    — must be present as a named constant (0.05%)

Run:
    pytest tests/unit/strategies/mean_reversion/fat_finger/test_config.py -v
"""
from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..")))

from strategies.mean_reversion.fat_finger.config import (
    KLINE_CACHE_DB,
    ROUND_TRIP_COST,
    SLIPPAGE_ONE_WAY,
)

_REPO_ROOT = pathlib.Path(__file__).parents[5]


class TestKlineCacheDbPath:
    def test_under_data_directory(self):
        """KLINE_CACHE_DB must live under data/, not inside strategies/."""
        p = pathlib.PurePosixPath(KLINE_CACHE_DB)
        assert p.parts[0] == "data", (
            f"KLINE_CACHE_DB should start with 'data/' but got: {KLINE_CACHE_DB}"
        )

    def test_exact_path(self):
        """Canonical path is data/kline_cache/klines.duckdb."""
        assert KLINE_CACHE_DB == "data/kline_cache/klines.duckdb", (
            f"Expected 'data/kline_cache/klines.duckdb', got: {KLINE_CACHE_DB}"
        )

    def test_not_inside_strategies(self):
        """Must not reference the old location inside strategies/."""
        assert "strategies" not in KLINE_CACHE_DB, (
            f"KLINE_CACHE_DB still points inside strategies/: {KLINE_CACHE_DB}"
        )

    def test_parent_dir_exists(self):
        """data/kline_cache/ directory must exist in the repo."""
        cache_dir = _REPO_ROOT / "data" / "kline_cache"
        assert cache_dir.is_dir(), (
            f"data/kline_cache/ directory not found at {cache_dir}"
        )


class TestRoundTripCost:
    """
    ROUND_TRIP_COST must reflect real FUTU commission (fitted from 34 deals)
    + slippage, evaluated at a 100k HKD reference trade.
    """

    def test_slippage_one_way_is_half_a_percent(self):
        assert SLIPPAGE_ONE_WAY == 0.0005, (
            f"SLIPPAGE_ONE_WAY should be 0.0005 (0.05%), got {SLIPPAGE_ONE_WAY}"
        )

    def test_round_trip_cost_above_old_stale_value(self):
        """Old value was 0.0037 based on incorrect 0.10% stamp duty.
        HK stamp raised to 0.13% in Aug 2021; new value must exceed 0.0037."""
        assert ROUND_TRIP_COST > 0.0037, (
            f"ROUND_TRIP_COST={ROUND_TRIP_COST} must exceed old stale 0.0037"
        )

    def test_round_trip_cost_plausible_upper_bound(self):
        """Should not exceed 0.60% (that would be absurdly high for HK liquid stocks)."""
        assert ROUND_TRIP_COST < 0.006, (
            f"ROUND_TRIP_COST={ROUND_TRIP_COST} looks too high (>0.6%)"
        )

    def test_round_trip_cost_consistent_with_commission_model(self):
        """ROUND_TRIP_COST must be close to futu_hk_round_trip_cost_pct(100_000)."""
        from strategies.commissions import futu_hk_round_trip_cost_pct
        expected = futu_hk_round_trip_cost_pct(100_000, slippage_pct=SLIPPAGE_ONE_WAY)
        assert abs(ROUND_TRIP_COST - expected) < 0.0003, (
            f"ROUND_TRIP_COST={ROUND_TRIP_COST:.5f} deviates >0.03pp from "
            f"model at 100k HKD ({expected:.5f})"
        )

    def test_slippage_embedded_in_round_trip(self):
        """ROUND_TRIP_COST includes 2× slippage; it must exceed pure commission RT."""
        from strategies.commissions import futu_hk_round_trip_cost_pct
        commission_only_rt = futu_hk_round_trip_cost_pct(100_000, slippage_pct=0.0)
        assert ROUND_TRIP_COST > commission_only_rt, (
            "ROUND_TRIP_COST must be larger than commission-only round-trip "
            "(slippage should be included)"
        )
