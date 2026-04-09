"""
Unit Tests — FatFingerStrategy blacklist (BLACKLISTED_CODES)

Verifies that HK.00135, HK.02145, HK.01112 are excluded from the trading
watchlist and cannot generate signals.

Run:
    pytest tests/unit/paper_trading/test_fat_finger_blacklist.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import textwrap

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from paper_trading.strategies.fat_finger import FatFingerStrategy, BLACKLISTED_CODES


def _make_watchlist_csv(codes: list, tmp_dir: str) -> str:
    """Write a minimal hit_rate_screener_results.csv with given codes."""
    path = os.path.join(tmp_dir, "watchlist.csv")
    rows = ["stock_code,best_W_min,win_rate,ev_pct"]
    for code in codes:
        rows.append(f"{code},5,0.85,1.20")
    with open(path, "w") as f:
        f.write("\n".join(rows))
    return path


def _make_subscription_csv(codes: list, tmp_dir: str) -> str:
    path = os.path.join(tmp_dir, "subscription.csv")
    rows = ["stock_code"] + codes
    with open(path, "w") as f:
        f.write("\n".join(rows))
    return path


class TestBlacklistedCodesConstant:
    def test_all_three_codes_present(self):
        assert "HK.00135" in BLACKLISTED_CODES
        assert "HK.02145" in BLACKLISTED_CODES
        assert "HK.01112" in BLACKLISTED_CODES

    def test_is_frozenset(self):
        assert isinstance(BLACKLISTED_CODES, frozenset)


class TestFatFingerBlacklistExclusion:
    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        # Include one legitimate stock and all 3 blacklisted ones
        all_codes = ["HK.09992", "HK.00135", "HK.02145", "HK.01112"]
        self.wl_path  = _make_watchlist_csv(all_codes, self.tmp)
        self.sub_path = _make_subscription_csv(all_codes, self.tmp)

    def _strategy(self) -> FatFingerStrategy:
        return FatFingerStrategy(
            subscription_csv=self.sub_path,
            trading_csv=self.wl_path,
        )

    def test_blacklisted_codes_absent_from_trading_watchlist(self):
        strat = self._strategy()
        strat._ensure_loaded()
        for code in BLACKLISTED_CODES:
            assert code not in strat._trading_wl, (
                f"{code} should be excluded from _trading_wl but is present"
            )

    def test_legitimate_code_still_present(self):
        strat = self._strategy()
        strat._ensure_loaded()
        assert "HK.09992" in strat._trading_wl

    def test_blacklisted_code_not_in_quote_subscription(self):
        strat = self._strategy()
        strat._ensure_loaded()
        for code in BLACKLISTED_CODES:
            assert code not in strat.quote_codes, (
                f"{code} should not appear in quote_codes after blacklist"
            )

    def test_on_bar_returns_none_for_blacklisted_code(self):
        import pandas as pd
        strat = self._strategy()
        # Provide a minimal window_df — on_bar must return None before even
        # inspecting it because the code is not in _trading_wl.
        dummy_df = pd.DataFrame({"open": [10.0], "high": [10.5], "low": [9.5], "close": [10.0], "volume": [1000]})
        for code in BLACKLISTED_CODES:
            result = strat.on_bar(code, {"time_key": "2026-04-02 09:30:00"}, dummy_df)
            assert result is None, (
                f"on_bar should return None for blacklisted {code}"
            )
