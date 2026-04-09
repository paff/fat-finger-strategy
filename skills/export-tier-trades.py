"""
Export individual trade records for Tier A and Tier B stocks.

Tier A: CAGR >= 1000%
Tier B: CAGR >= 100% and < 1000%

Reads DuckDB kline cache (no FUTU connection required).
Replays _run_period_standing_limit for each stock at its best W,
then writes one row per trade to:
  data/historical/csv/processed/hit_rate_screener_results.csv

Usage:
  source .venv/bin/activate
  python skills/export-tier-trades.py
"""

from __future__ import annotations

import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from data.kline_store import KlineStore
from strategies.mean_reversion.fat_finger.hit_rate_screener import _run_period_standing_limit
from strategies.mean_reversion.fat_finger.config import (
    KLINE_CACHE_DB,
    WF_TRAIN_START as SCREEN_START,
    WF_TEST_END   as SCREEN_END,
)

SUMMARY_CSV = "data/historical/csv/processed/hit_rate_screener_results.csv"
OUTPUT_CSV  = "data/historical/csv/processed/hit_rate_screener_results.csv"

TIER_A_MIN_CAGR = 1000.0
TIER_B_MIN_CAGR = 100.0


def classify_tier(cagr: float) -> str:
    if cagr >= TIER_A_MIN_CAGR:
        return "A"
    elif cagr >= TIER_B_MIN_CAGR:
        return "B"
    elif cagr >= 0:
        return "C"
    else:
        return "D"


def main() -> None:
    print(f"Loading summary: {SUMMARY_CSV}")
    df_summary = pd.read_csv(SUMMARY_CSV)
    df_summary["tier"] = df_summary["cagr_pct"].apply(classify_tier)

    tier_ab = df_summary[df_summary["tier"].isin(["A", "B"])].copy()
    print(f"  Tier A: {(df_summary['tier']=='A').sum()} stocks  (CAGR >= {TIER_A_MIN_CAGR:.0f}%)")
    print(f"  Tier B: {(df_summary['tier']=='B').sum()} stocks  (CAGR {TIER_B_MIN_CAGR:.0f}% – {TIER_A_MIN_CAGR:.0f}%)")
    print(f"  Total tier A+B: {len(tier_ab)} stocks")

    store = KlineStore(KLINE_CACHE_DB)

    trade_rows: list[dict] = []

    for _, row in tier_ab.iterrows():
        code  = row["stock_code"]
        W     = int(row["best_W_min"])
        tier  = row["tier"]
        cagr  = row["cagr_pct"]

        print(f"  Processing {code}  W={W}min  CAGR={cagr:.1f}%  Tier={tier} ...", end="", flush=True)

        df_kline = store.read(code, SCREEN_START, SCREEN_END)
        if df_kline.empty:
            print("  SKIP (no kline cache)")
            continue

        raw_trades = _run_period_standing_limit(
            df_kline, W, SCREEN_START, SCREEN_END, stock_code=code
        )
        print(f"  {len(raw_trades)} trades")

        for net_ret, exit_reason, entry_time in raw_trades:
            trade_rows.append({
                "stock_code"  : code,
                "tier"        : tier,
                "cagr_pct"    : cagr,
                "best_W_min"  : W,
                "entry_time"  : entry_time,
                "net_ret_pct" : net_ret,
                "win"         : 1 if net_ret > 0 else 0,
                "exit_reason" : exit_reason,
            })

    if not trade_rows:
        print("No trades found — check DuckDB cache.")
        return

    df_out = pd.DataFrame(trade_rows, columns=[
        "stock_code", "tier", "cagr_pct", "best_W_min",
        "entry_time", "net_ret_pct", "win", "exit_reason",
    ])

    df_out.sort_values(["tier", "cagr_pct", "entry_time"], ascending=[True, False, True], inplace=True)

    df_out.to_csv(OUTPUT_CSV, index=False)

    total   = len(df_out)
    n_win   = df_out["win"].sum()
    wr      = n_win / total if total else 0
    print()
    print(f"Written {total:,} trade records → {OUTPUT_CSV}")
    print(f"  Overall win rate: {wr:.2%}  ({n_win:,} wins / {total:,} trades)")
    print()
    for tier_label, grp in df_out.groupby("tier"):
        t_total = len(grp)
        t_win   = grp["win"].sum()
        t_wr    = t_win / t_total if t_total else 0
        print(f"  Tier {tier_label}: {t_total:,} trades  WR={t_wr:.2%}  "
              f"avg_ret={grp['net_ret_pct'].mean():.3f}%")
    print()
    for code, grp in df_out.groupby("stock_code"):
        t_total = len(grp)
        t_win   = grp["win"].sum()
        t_wr    = t_win / t_total if t_total else 0
        tier_l  = grp["tier"].iloc[0]
        cagr_l  = grp["cagr_pct"].iloc[0]
        print(f"  [{tier_l}] {code}  {t_total:>5} trades  WR={t_wr:.2%}  CAGR={cagr_l:.0f}%")


if __name__ == "__main__":
    main()
