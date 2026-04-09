"""
守株待兔 Fat Finger Strategy — Live FUTU Market Screener
=========================================================
Part 1: Watchlist builder and real-time scanner.

  build_fat_finger_watchlist()  — Screen HK market for fat finger candidates
  scan_live_fat_fingers()       — Real-time intraday drop detector

Requires FUTU OpenD running locally.
"""

from __future__ import annotations

import random
import time
from typing import List, Optional

import pandas as pd

from .config import (
    FUTU_HOST, FUTU_PORT,
    THRESHOLD_PCT, WIN_TARGET_PCT, STOP_LOSS_PCT,
    MIN_WEEKLY_AMPLITUDE_PCT, MIN_WEEKLY_TURNOVER_HKD, MIN_MARKET_CAP_HKD,
)

# ── FUTU import with graceful fallback ────────────────────────────────────────
try:
    from futu import (
        OpenQuoteContext,
        Market, KLType, AuType,
        SimpleFilter, AccumulateFilter,
        StockField, SortDir,
        RET_OK,
    )
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False


def build_fat_finger_watchlist(
    plate_code: Optional[str] = None,
    max_stocks: int = 200,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Screen HK market for fat finger candidates using get_stock_filter.

    Filters applied:
      1. SimpleFilter    — CUR_PRICE:    per-lot price ≥ HKD 2 (avoids penny stocks)
      2. SimpleFilter    — FLOAT_MKT_VAL: market cap ≥ HKD 5bn
      3. AccumulateFilter— AMPLITUDE:    weekly amplitude ≥ 6%  (5 trading days)
      4. AccumulateFilter— TURNOVER:     avg daily turnover ≥ HKD 50M over 5 days
    """
    if not FUTU_AVAILABLE:
        print("Demo mode: returning empty watchlist (FUTU not available).")
        return pd.DataFrame()

    quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)

    try:
        price_filter = SimpleFilter()
        price_filter.stock_field = StockField.CUR_PRICE
        price_filter.filter_min  = 2.0
        price_filter.filter_max  = 3000.0
        price_filter.is_no_filter = False

        mktcap_filter = SimpleFilter()
        mktcap_filter.stock_field  = StockField.FLOAT_MARKET_VAL
        mktcap_filter.filter_min   = MIN_MARKET_CAP_HKD
        mktcap_filter.is_no_filter = False

        amplitude_filter = AccumulateFilter()
        amplitude_filter.stock_field  = StockField.AMPLITUDE
        amplitude_filter.filter_min   = MIN_WEEKLY_AMPLITUDE_PCT
        amplitude_filter.is_no_filter = False
        amplitude_filter.days         = 5
        amplitude_filter.sort         = SortDir.DESCEND

        turnover_filter = AccumulateFilter()
        turnover_filter.stock_field  = StockField.TURNOVER
        turnover_filter.filter_min   = MIN_WEEKLY_TURNOVER_HKD
        turnover_filter.is_no_filter = False
        turnover_filter.days         = 5

        filter_list = [price_filter, mktcap_filter, amplitude_filter, turnover_filter]

        if verbose:
            print("=" * 60)
            print("  守株待兔 Watchlist Builder — HK Market Screen")
            print("=" * 60)
            print(f"  Weekly amplitude ≥ {MIN_WEEKLY_AMPLITUDE_PCT:.0f}%")
            print(f"  Avg daily turnover ≥ HKD {MIN_WEEKLY_TURNOVER_HKD/1e6:.0f}M (5-day)")
            print(f"  Float market cap ≥ HKD {MIN_MARKET_CAP_HKD/1e9:.0f}bn")
            print(f"  Plate: {'All HK' if plate_code is None else plate_code}")
            print("-" * 60)

        all_stocks = []
        n_begin    = 0
        last_page  = False

        while not last_page and len(all_stocks) < max_stocks:
            ret, result = quote_ctx.get_stock_filter(
                market      = Market.HK,
                filter_list = filter_list,
                plate_code  = plate_code,
                begin       = n_begin,
                num         = min(200, max_stocks - len(all_stocks)),
            )
            if ret != RET_OK:
                print(f"  Error: {result}")
                break

            last_page, all_count, stock_list = result

            if n_begin == 0 and verbose:
                print(f"  Total matching stocks: {all_count}")
                print()

            for item in stock_list:
                all_stocks.append({
                    "stock_code"         : item.stock_code,
                    "stock_name"         : item.stock_name,
                    "cur_price"          : item[price_filter],
                    "float_mkt_val_HKD"  : item[mktcap_filter],
                    "weekly_amp_%"       : round(item[amplitude_filter], 2),
                    "avg_daily_turn_HKD" : round(item[turnover_filter], 0),
                })

            n_begin += len(stock_list)
            if not last_page:
                time.sleep(3)

        df = pd.DataFrame(all_stocks)

        if df.empty:
            print("  No stocks matched the filter criteria.")
            return df

        df = df.sort_values("weekly_amp_%", ascending=False).reset_index(drop=True)

        if verbose:
            print(f"  {len(df)} stocks passed all filters\n")
            cols = ["stock_code", "stock_name", "cur_price",
                    "weekly_amp_%", "avg_daily_turn_HKD", "float_mkt_val_HKD"]
            print(df[cols].to_string(index=False, max_rows=30))
            print()

        return df

    finally:
        quote_ctx.close()


def scan_live_fat_fingers(threshold_pct: float = 4.37) -> pd.DataFrame:
    """
    Real-time scanner: find HK stocks with a 5-minute drop ≥ threshold_pct.
    Run this intraday during market hours to spot potential fat finger events.
    """
    if not FUTU_AVAILABLE:
        print("Demo mode: FUTU not available.")
        return pd.DataFrame()

    quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
    try:
        drop_filter = SimpleFilter()
        drop_filter.stock_field  = StockField.CHANGE_RATE_5MIN
        drop_filter.filter_max   = -threshold_pct
        drop_filter.is_no_filter = False
        drop_filter.sort         = SortDir.ASCEND

        vol_filter = SimpleFilter()
        vol_filter.stock_field  = StockField.VOLUME_RATIO
        vol_filter.filter_min   = 1.5
        vol_filter.is_no_filter = False

        price_reader = SimpleFilter()
        price_reader.stock_field  = StockField.CUR_PRICE
        price_reader.is_no_filter = True

        ret, result = quote_ctx.get_stock_filter(
            market      = Market.HK,
            filter_list = [drop_filter, vol_filter, price_reader],
            num         = 200,
        )

        if ret != RET_OK:
            print(f"Error: {result}")
            return pd.DataFrame()

        _, _, stock_list = result
        rows = []
        for item in stock_list:
            cur_price   = item[price_reader]
            limit_price = round(cur_price * (1 - THRESHOLD_PCT), 3)
            rows.append({
                "stock_code"      : item.stock_code,
                "stock_name"      : item.stock_name,
                "cur_price"       : cur_price,
                "drop_5min_%"     : item[drop_filter],
                "volume_ratio"    : item[vol_filter],
                "limit_order_at"  : limit_price,
                "win_target"      : round(limit_price * (1 + WIN_TARGET_PCT), 3),
                "stop_loss_at"    : round(limit_price * (1 - STOP_LOSS_PCT), 3),
            })

        df = pd.DataFrame(rows)
        if not df.empty:
            print(f"\n  Live Fat Finger Alerts — {len(df)} stocks with "
                  f"5-min drop > {threshold_pct}%")
            print(df.to_string(index=False))
        return df

    finally:
        quote_ctx.close()


def sample_walkforward_universe(
    n: int = 10,
    seed: Optional[int] = None,
    fallback: Optional[List[str]] = None,
    verbose: bool = True,
) -> List[str]:
    """
    Return *n* randomly sampled HK stock codes that pass the fat-finger
    filter conditions (price ≥ 2, mkt-cap ≥ 5bn, weekly amplitude ≥ 6%,
    avg daily turnover ≥ 50M HKD).

    Falls back to *fallback* list (e.g. BACKTEST_STOCKS) when FUTU is
    unavailable or the screener returns fewer stocks than requested.

    Args:
        n:        How many stocks to sample (default 10).
        seed:     Random seed for reproducibility (None = non-deterministic).
        fallback: Stock list to use when screener fails (default: empty list).
        verbose:  Print progress messages.

    Returns:
        List of FUTU stock codes, e.g. ["HK.00700", "HK.03690", ...]
    """
    fallback = fallback or []

    df = build_fat_finger_watchlist(max_stocks=600, verbose=False)

    if df.empty or "stock_code" not in df.columns:
        if verbose:
            print(f"  [sample_walkforward_universe] Screener returned no results "
                  f"— using fallback ({len(fallback)} stocks).")
        return list(fallback)

    codes = df["stock_code"].tolist()
    rng   = random.Random(seed)

    if len(codes) <= n:
        sample = codes
        if verbose:
            print(f"  [sample_walkforward_universe] Only {len(codes)} stocks passed "
                  f"filters — using all.")
    else:
        sample = rng.sample(codes, n)
        if verbose:
            print(f"  [sample_walkforward_universe] {len(codes)} stocks passed "
                  f"filters → sampled {n}: {sample}")

    return sample
