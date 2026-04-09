"""
守株待兔 Fat Finger Strategy — Configuration Constants
"""

import os

from strategies.commissions import futu_hk_round_trip_cost_pct  # noqa: F401 (re-exported for callers)

# ── FUTU OpenD connection (quote/data only — NO trading context here) ─────────
# This module uses OpenQuoteContext for market data fetching ONLY.
# Order execution (OpenTradeContext, place_order, TrdEnv) is FORBIDDEN in
# strategies/.  See CLAUDE.md and tests/unit/strategies/test_no_real_trading.py.
FUTU_HOST     = os.getenv("FUTU_HOST", "127.0.0.1")
FUTU_PORT     = int(os.getenv("FUTU_PORT", "12321"))
FUTU_RSA_FILE = os.getenv("FUTU_RSA_KEY_FILE", "")

# Strategy parameters
THRESHOLD_PCT  = 0.0437  # shock detection: W-bar rolling drop ≥ 4.37% (shock_low / close[t-W] − 1 ≤ −THRESHOLD_PCT)
STOP_LOSS_PCT  = 0.01    # stop loss 1% below entry         (= entry × 0.99)
WIN_TARGET_PCT = 0.047   # take profit at 4.7% above entry

# HK round-trip cost — empirically fitted from 34 actual FUTU deals.
# Formula: commission = 15.86 + 0.1401% × notional  (see strategies/commissions.py)
# Reference notional: HKD 100,000 per trade.
#   Per-side commission: (15.86 + 140.1) / 100,000 = 0.1560%
#   Round-trip commission: 0.3120%
#   Slippage (0.05% per side × 2):  0.1000%
#   Total round-trip: 0.4120%
# For trades with a known notional, use futu_hk_round_trip_cost_pct(notional_hkd).
ROUND_TRIP_COST   = 0.0041
SLIPPAGE_ONE_WAY  = 0.0005   # 0.05% per side (separate from commission)

# Watchlist filter thresholds
MIN_WEEKLY_AMPLITUDE_PCT = 6.0     # weekly (H-L)/prev_close ≥ 6%
MIN_WEEKLY_TURNOVER_HKD  = 5e7    # avg daily turnover ≥ HKD 50M over 5 days
MIN_MARKET_CAP_HKD       = 5e9    # float market cap ≥ HKD 5bn

# Historical backtest period (10 years)
HIST_START = "2016-01-01"
HIST_END   = "2026-04-03"

# Universe filter thresholds for broad historical screening (relaxed vs live watchlist)
UNIVERSE_MIN_PRICE   = 1.0    # HKD 1+ (lower bar)
UNIVERSE_MIN_MKT_CAP = 1e9    # HKD 1bn (relaxed from 5bn)
UNIVERSE_MAX_STOCKS  = 600    # cap on universe size (FUTU rate-limit protection)
UNIVERSE_MIN_HITS    = 10     # minimum historical fills for win rate to be meaningful

# Walk-forward pre-filter: skip stock if no W produced this many training trades.
# Stocks below this threshold have too few intraday events to yield a reliable edge.
MIN_WF_TRAIN_HITS  = 5   # rare-event calibration: ~1 fat-finger/year × 6 train years
MIN_WF_TEST_TRADES = 5   # minimum test-period fills for pass/fail verdict

# Real fat-finger classification (recovery-based filter)
# A genuine fat finger recovers quickly; a real fundamental move does not.
RECOVERY_BARS          = 30    # 1-min bars after shock to check for price recovery
RECOVERY_PCT           = 0.50  # fraction of drop that must be recovered within RECOVERY_BARS
MIN_REAL_HITS_PER_YEAR = 1.0   # minimum annual real fat-finger rate to pass candidate screen

# ── Walk-forward / intraday grid search ───────────────────────────────────────
# Rolling window candidates (minutes) — grid-searched via walk-forward
W_CANDIDATES     = [1, 3, 5, 10]

# Intraday entry / exit parameters
ENTRY_ALPHA      = 0.003   # bid above shock low: entry = shock_low × (1 + α)
TTL_BARS         = 3       # cancel limit if not filled within TTL 1-min bars
TIME_STOP_BARS   = 240     # forced exit after 240 min (≈ 1 trading session)
STOP_BUFFER_PCT  = 0.002   # structure stop: shock_low × (1 − 0.2%)
TP_R_MULTIPLE    = 4.0     # take-profit = entry + 4 × (entry − stop)

# Walk-forward data splits (ISO dates, inclusive)
WF_TRAIN_START    = "2016-01-01"
WF_TRAIN_END      = "2021-12-31"
WF_VALIDATE_START = "2022-01-01"
WF_VALIDATE_END   = "2023-12-31"
WF_TEST_START     = "2024-01-01"
WF_TEST_END       = "2026-04-03"

# Block bootstrap
BOOTSTRAP_N     = 2000   # number of resamples
BOOTSTRAP_BLOCK = 1      # block=1 (standard bootstrap): rare events aren't autocorrelated

# DSR: number of independent W trials searched
DSR_N_TRIALS = len(W_CANDIDATES)

# ── Time-of-day entry filter (shared with risk/time_filter.py) ───────────────
# These constants are the single source of truth for both the backtest screener
# (applied inline in _simulate_standing_limit) and the live risk pipeline
# (consumed by TimeOfDayFilter via build_default_pipeline).
BLOCKED_HOURS         = frozenset({10})      # 10:xx HKT window has negative EV (−0.344%)
BLOCKED_MINUTE_RANGES = [(570, 580)]         # 09:30–09:40 HKT opening-auction noise
#   570 = 9*60+30 (09:30 inclusive), 580 = 9*60+40 (09:40 exclusive)

# ── Minimum EV gate for stock selection (screener output filter) ──────────────
# Stocks whose per-trade EV (net of round-trip costs) is ≤ this threshold are
# excluded from the final watchlist.  Applied after simulation, before CSV save.
MIN_EV_PER_TRADE_PCT  = 0.0   # exclude EV ≤ 0 stocks from ranking output

# Disk cache for intraday K-line data (avoids re-fetching)
KLINE_CACHE_DB  = "data/kline_cache/klines.duckdb"

# FUTU only retains 1-min K-line history for ~8.5 years regardless of the
# requested start date.  When checking cache completeness, if the requested
# start predates FUTU's actual data horizon, the cache is accepted as long as
# it reaches that horizon (not the requested start).
FUTU_1MIN_LOOKBACK_YEARS = 8.5

# ── Historical backtest defaults (used when historical screener has no live data) ─
BACKTEST_STOCKS = [
    "HK.00700",   # Tencent
    "HK.09988",   # Alibaba HK
    "HK.00005",   # HSBC
    "HK.00388",   # HKEX
    "HK.02318",   # Ping An
    "HK.01299",   # AIA
    "HK.00941",   # China Mobile
    "HK.03690",   # Meituan
]
BACKTEST_START = "2020-01-01"
BACKTEST_END   = "2026-04-03"
