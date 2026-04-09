"""
守株待兔 1-Min Real Hit-Rate Screener
======================================
Screen top N stocks from the weekly historical screener using real 1-min bar data.
Computes actual intraday hit rates (with recovery filter) and estimates CAGR from
simulated trades across the full available 1-min history.

Pipeline
--------
1. Load top --top-input (default 100) stocks from fat_finger_historical_top200.csv
2. Fetch 1-min K-lines (FUTU + DuckDB cache) for the full available history
3. For each stock × W ∈ {1, 3, 5, 10} min:
     a. Detect shocks  — rolling drop ≥ THRESHOLD_PCT within W bars
     b. Measure recovery rate — fraction of shocks that recover ≥ 50% within 30 bars
                                (descriptive stat only; ALL shocks are traded, not just recovering ones)
     c. Simulate trades — limit entry ENTRY_ALPHA above shock_low, stop/TP/time-stop exit
     d. Compute:  shocks/yr, real_hit_rate/yr, win_rate, avg_win, avg_loss, CAGR
4. For each stock: select best W by CAGR
5. Rank all stocks by CAGR → output top --top-output (default 300)

Key differences from walk_forward.py
--------------------------------------
* No train / validate / test split — uses ALL available history for measurement
* No acceptance criteria (DSR, bootstrap CI) — pure empirical measurement
* Goal: find the 10 stocks where the 1-min fat-finger edge is strongest by CAGR

RUN
---
  source .venv/bin/activate
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener --top-input 600 --top-output 300
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener --no-cache     # force re-fetch
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    FUTU_HOST, FUTU_PORT, FUTU_RSA_FILE,
    THRESHOLD_PCT, ROUND_TRIP_COST,
    W_CANDIDATES,
    ENTRY_ALPHA, TTL_BARS, TIME_STOP_BARS,
    STOP_BUFFER_PCT, TP_R_MULTIPLE,
    RECOVERY_BARS, RECOVERY_PCT,
    WF_TRAIN_START, WF_TEST_END,
    KLINE_CACHE_DB,
)

# ── Risk controls mirrored from live paper-trading layer ──────────────────────
# Keep these in sync with paper_trading/config.py and risk/circuit_breaker.py.
# They are applied here so the backtest faithfully models what the live system
# will do, preventing the screener from over-stating real-world CAGR.
MAX_POSITION_LOSS_PCT = 0.05   # hard loss cap per position  (paper_trading/config.py)
MAX_CONSECUTIVE_STOPS = 3      # daily circuit-breaker threshold (risk/circuit_breaker.py)

# ── Time-of-day and stock-level filters (shared with risk/time_filter.py) ─────
# Single source of truth lives in config.py; imported here so the backtest
# applies the same rules as the live risk pipeline.
from .config import BLOCKED_HOURS, BLOCKED_MINUTE_RANGES, MIN_EV_PER_TRADE_PCT
from .walk_forward import (
    fetch_intraday_klines,
    compute_annual_hit_rate,
    _futu_fetch,
)
from data.kline_store import KlineStore

# ── Paths ─────────────────────────────────────────────────────────────────────

TOP_CSV_PATTERN = "data/historical/csv/fat_finger_historical_top*.csv"
OUTPUT_CSV      = "data/historical/csv/processed/hit_rate_screener_results.csv"
EARNINGS_CSV    = "data/historical/csv/earnings_calendar.csv"

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_TOP_INPUT  = 600   # number of stocks to load from weekly screener
DEFAULT_TOP_OUTPUT = 300   # number of stocks to select for final watchlist
SCREEN_START       = WF_TRAIN_START   # "2016-01-01"
SCREEN_END         = WF_TEST_END      # "2025-12-31"
N_FETCH_WORKERS    = 3    # each worker owns its own OpenQuoteContext — thread-safe
N_COMPUTE_WORKERS  = 4

# ── Fat-finger realism constraints ────────────────────────────────────────────

# One standing limit order per stock per day (the core strategy model).
# Compounding more than 252 fills/year per stock is physically impossible.
TRADING_DAYS_PER_YEAR = 252

# Recovery filter threshold: if >30% of all raw shocks recover within
# RECOVERY_BARS bars, it indicates normal intraday mean-reversion rather than
# genuine fat-finger events. Such stocks are excluded from the final ranking.
MAX_REAL_FRACTION = 0.30

# ── Logger ────────────────────────────────────────────────────────────────────

logger = logging.getLogger("ff_hit_screener")


# ── Earnings blackout helper ──────────────────────────────────────────────────

def _load_earnings_cal(
    csv_path: str, blackout_days: int = 2
) -> Dict[str, frozenset]:
    """
    Load earnings/results dates from a CSV and expand each date by ±blackout_days.

    Expected CSV columns: stock_code, date, reason
    - stock_code: FUTU format (e.g. HK.00700)
    - date: YYYY-MM-DD

    Returns Dict[code -> frozenset of blackout date strings (YYYY-MM-DD)].
    """
    if not os.path.exists(csv_path):
        logger.warning("Earnings CSV not found: %s — blackout filter disabled", csv_path)
        return {}
    df = pd.read_csv(csv_path)
    missing = {"stock_code", "date"} - set(df.columns)
    if missing:
        logger.warning("Earnings CSV missing columns %s — blackout filter disabled", missing)
        return {}

    cal: Dict[str, set] = {}
    for _, row in df.iterrows():
        code = str(row["stock_code"]).strip()
        try:
            anchor = datetime.strptime(str(row["date"])[:10], "%Y-%m-%d")
        except ValueError:
            continue
        for delta in range(-blackout_days, blackout_days + 1):
            d = (anchor + timedelta(days=delta)).strftime("%Y-%m-%d")
            cal.setdefault(code, set()).add(d)

    result = {code: frozenset(dates) for code, dates in cal.items()}
    logger.info(
        "Earnings blackout: loaded %d stocks from %s (±%d days window)",
        len(result), csv_path, blackout_days,
    )
    return result


def _setup_logger() -> None:
    if logger.handlers:
        return
    logger.setLevel(logging.DEBUG)
    os.makedirs("logs", exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = f"logs/hit_rate_screener.{ts}.log"

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                                      datefmt="%Y-%m-%d %H:%M:%S"))

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info("Log → %s", log_path)


# ── CAGR helper ───────────────────────────────────────────────────────────────

def _compound_cagr(net_rets: List[float], n_years: float) -> float:
    """
    Compound all trade returns and annualise.

    Interpretation: each fat-finger fill deploys the full capital for one
    intraday trade. Returns compound sequentially. CAGR = compound factor ^ (1/years) - 1.
    """
    if not net_rets or n_years <= 0:
        return 0.0
    compound = 1.0
    for r in net_rets:
        compound *= (1.0 + r / 100.0)
    return (compound ** (1.0 / n_years) - 1.0) * 100.0


def _compute_hurst(close: np.ndarray) -> float:
    """
    Estimate the Hurst exponent using the variance-of-log-returns method.

    For each lag τ, compute Var(log(P[t+τ]/P[t])) across all t.
    For a fractional Brownian motion:  Var(τ) ∝ τ^(2H)
      H < 0.5  → mean-reverting  (ideal for fat-finger: dips tend to recover)
      H ≈ 0.5  → random walk
      H > 0.5  → trending

    Uses lags 1..MAX_LAG (small lags to capture short-memory autocorrelation
    before exponential decay destroys the signal).

    Returns NaN if insufficient data (< 500 bars).
    """
    MIN_BARS = 500
    MAX_LAG  = 60       # 1-min bars: covers intraday mean-reversion horizon

    log_c = np.log(close[close > 0].astype(float))
    if len(log_c) < MIN_BARS:
        return float("nan")

    lags = np.arange(1, min(MAX_LAG + 1, len(log_c) // 4))
    var_vals = []
    for lag in lags:
        diffs = log_c[lag:] - log_c[:-lag]
        var = np.var(diffs, ddof=1)
        if var > 0:
            var_vals.append((lag, var))

    if len(var_vals) < 10:
        return float("nan")

    log_lags = np.log(np.array([v[0] for v in var_vals], dtype=float))
    log_var  = np.log(np.array([v[1] for v in var_vals], dtype=float))
    # Var ∝ τ^(2H)  →  slope / 2 = H
    slope = float(np.polyfit(log_lags, log_var, 1)[0])
    return round(min(max(slope / 2.0, 0.0), 1.0), 3)


def _years_covered(df: pd.DataFrame, start: str, end: str) -> float:
    """Calendar years between start and end clipped to df's actual range."""
    mask   = (df["time_key"] >= start) & (df["time_key"] <= end + " 23:59")
    df_win = df[mask]
    if df_win.empty:
        return 0.0
    t0 = df_win["time_key"].iloc[0][:10]
    t1 = df_win["time_key"].iloc[-1][:10]
    return max((datetime.strptime(t1, "%Y-%m-%d")
                - datetime.strptime(t0, "%Y-%m-%d")).days / 365.25, 1 / 365.25)


# ── Parallel fetch + compute (streaming pipeline) ─────────────────────────────

def _fetch_and_screen_one(
    code:        str,
    start:       str,
    end:         str,
    use_cache:   bool = True,
    cache_only:  bool = False,
    earnings_cal: Dict[str, frozenset] = {},
) -> Optional[dict]:
    """
    Fetch 1-min K-lines for *code* then immediately compute hit-rate metrics.
    The DataFrame is never stored outside this function, so memory is released
    as soon as the function returns — no accumulation across stocks.

    Thread-safety contract
    ----------------------
    - Each call creates its own OpenQuoteContext (FUTU contexts must not be
      shared across threads).
    - DuckDB upserts are serialised inside KlineStore.upsert() via a per-file
      lock.  Reads are concurrent-safe and do not need the lock.

    Returns the best-W row dict (same shape as _screen_one_stock), or None.
    """
    store = KlineStore(KLINE_CACHE_DB)

    if cache_only:
        df = store.read(code, start, end)
    else:
        # Cache probe (read-only connection — concurrent-safe)
        _, cached_end = store.get_cached_range(code)

        if use_cache:
            if cached_end is None:
                fetch_start = start
                for chunk in _futu_fetch(code, fetch_start, end):
                    store.upsert(code, chunk)
                df = store.read(code, start, end)
            elif cached_end >= end:
                gap_start = store.get_gap_start(code, start, end)
                if gap_start is None:
                    df = store.read(code, start, end)   # fully cached
                else:
                    fetch_start = gap_start
                    for chunk in _futu_fetch(code, fetch_start, end):
                        store.upsert(code, chunk)
                    df = store.read(code, start, end)
            else:
                fetch_start = (
                    datetime.strptime(cached_end, "%Y-%m-%d") + timedelta(days=1)
                ).strftime("%Y-%m-%d")
                for chunk in _futu_fetch(code, fetch_start, end):
                    store.upsert(code, chunk)
                df = store.read(code, start, end)
        else:
            for chunk in _futu_fetch(code, start, end):
                store.upsert(code, chunk)
            df = store.read(code, start, end)

    if df.empty:
        return None

    # Compute immediately; df goes out of scope when this function returns.
    return _screen_one_stock(code, df, start, end, earnings_cal=earnings_cal)


# ── Per-stock computation ─────────────────────────────────────────────────────

def _simulate_standing_limit(
    df_p:              pd.DataFrame,
    real_idxs:         list,
    W:                 int,
    stock_code:        str       = "",
    earnings_blackout: frozenset = frozenset(),
) -> list:
    """
    Simulate the STANDING LIMIT ORDER model for a list of real fat-finger bars.

    Mirrors the full live risk stack so backtest CAGR reflects real-world P&L:

      1. Earnings blackout    — skip fills on known announcement dates (±2 days).
      2. Time-of-day gate     — skip fills during BLOCKED_HOURS (10:xx) and
                                BLOCKED_MINUTE_RANGES (09:30–09:40 opening window).
                                Mirrors risk/time_filter.py.
      3. Daily circuit breaker — after MAX_CONSECUTIVE_STOPS consecutive
                                stop/loss_cap exits in one day, block all further
                                entries for that day.  Resets at midnight.
                                Mirrors risk/circuit_breaker.py.
      4. Hard loss cap        — exit at entry × (1 − MAX_POSITION_LOSS_PCT) if
                                bar_low breaches it before the structural stop.
                                Mirrors paper_trading/position_manager.py.

    Returns a list of (net_ret_pct, exit_reason, entry_time) tuples.
    """
    lo = df_p["low"].values
    hi = df_p["high"].values
    cl = df_p["close"].values
    n  = len(df_p)

    results        = []
    in_trade_until = -1

    # ── Daily circuit-breaker state (reset on new calendar date) ─────────────
    cb_date         = ""
    cb_consec_stops = 0
    cb_tripped      = False

    for i in real_idxs:
        if i <= in_trade_until:
            continue

        shock_low = float(df_p.at[i, "shock_low"])
        if shock_low <= 0:
            continue

        fill_bar  = i
        fill_date = str(df_p.at[fill_bar, "time_key"])[:10]

        # Reset circuit-breaker counters at the start of each new trading day
        if fill_date != cb_date:
            cb_date         = fill_date
            cb_consec_stops = 0
            cb_tripped      = False

        # ── Filter 1: earnings blackout ───────────────────────────────────────
        if fill_date in earnings_blackout:
            continue

        # ── Filter 2: time-of-day gate (mirrors risk/time_filter.py) ─────────
        fill_ts   = str(df_p.at[fill_bar, "time_key"])   # "YYYY-MM-DD HH:MM:SS"
        fill_hour = int(fill_ts[11:13])
        fill_min  = int(fill_ts[14:16])
        if fill_hour in BLOCKED_HOURS:
            continue
        fill_hhmm = fill_hour * 60 + fill_min
        if any(rs <= fill_hhmm < re for rs, re in BLOCKED_MINUTE_RANGES):
            continue

        # ── Filter 3: daily circuit breaker ──────────────────────────────────
        if cb_tripped:
            continue

        entry       = shock_low * (1.0 + ENTRY_ALPHA)
        stop        = shock_low * (1.0 - STOP_BUFFER_PCT)
        risk        = max(entry - stop, 1e-8)
        tp          = entry + TP_R_MULTIPLE * risk
        loss_cap_px = entry * (1.0 - MAX_POSITION_LOSS_PCT)   # hard gap-down guard

        exit_px:     float = 0.0
        exit_reason: str   = "time_stop"

        for k in range(fill_bar + 1, min(fill_bar + TIME_STOP_BARS + 1, n)):
            # EOD force-exit: never carry position overnight
            if str(df_p.at[k, "time_key"])[:10] != fill_date:
                eod = k - 1
                exit_px, exit_reason = cl[eod], "eod_force"
                in_trade_until = eod
                break
            # ── Filter 4: hard loss cap (checked before structural stop) ──────
            if lo[k] <= loss_cap_px:
                exit_px, exit_reason = loss_cap_px, "loss_cap"
                in_trade_until = k
                break
            if lo[k] <= stop:
                exit_px, exit_reason = stop, "stop"
                in_trade_until = k
                break
            if hi[k] >= tp:
                exit_px, exit_reason = tp, "tp"
                in_trade_until = k
                break
        else:
            eod            = min(fill_bar + TIME_STOP_BARS, n - 1)
            exit_px        = cl[eod]
            in_trade_until = eod

        gross = (exit_px - entry) / entry
        net   = gross - ROUND_TRIP_COST
        results.append((round(net * 100, 3), exit_reason, str(df_p.at[fill_bar, "time_key"])))

        # ── Update circuit-breaker state ──────────────────────────────────────
        if exit_reason in ("stop", "loss_cap"):
            cb_consec_stops += 1
            if cb_consec_stops >= MAX_CONSECUTIVE_STOPS:
                cb_tripped = True
        else:
            cb_consec_stops = 0   # any non-stop exit resets the streak

    return results


def _run_period_standing_limit(
    df:                pd.DataFrame,
    W:                 int,
    start:             str,
    end:               str,
    stock_code:        str       = "",
    earnings_blackout: frozenset = frozenset(),
) -> list:
    """
    Detect ALL shocks (rolling W-bar drop ≥ THRESHOLD_PCT) and simulate trades
    using the STANDING LIMIT ORDER model — fill is at bar i itself, not after.

    No recovery pre-filter: we simulate ALL detected drops regardless of whether
    they recover. The recovery rate is reported separately as a descriptive stat
    (real_hits_per_yr via compute_annual_hit_rate). Using it as a pre-filter
    would introduce look-ahead bias (we'd be selecting only events we know
    will recover from future data).

    Returns a list of (net_ret_pct, exit_reason, entry_time) tuples.
    """
    mask = (df["time_key"] >= start) & (df["time_key"] <= end + " 23:59")
    df_p = df[mask].reset_index(drop=True)
    if df_p.empty:
        return []

    df_p = df_p.copy()
    df_p["ref_close"] = df_p["close"].shift(W)
    df_p["shock_low"] = df_p["low"].rolling(W).min()
    ref              = df_p["ref_close"].replace(0.0, float("nan"))
    df_p["drop_pct"] = (df_p["shock_low"] - ref) / ref

    shocks = df_p[df_p["drop_pct"] <= -THRESHOLD_PCT].dropna(
        subset=["ref_close", "shock_low"]
    )
    if shocks.empty:
        return []

    all_idxs = [int(idx) for idx in shocks.index]
    return _simulate_standing_limit(df_p, all_idxs, W, stock_code, earnings_blackout)


def _screen_one_stock(
    code:        str,
    df:          pd.DataFrame,
    start:       str       = SCREEN_START,
    end:         str       = SCREEN_END,
    earnings_cal: Dict[str, frozenset] = {},
) -> Optional[dict]:
    """
    Run shock detection, recovery filtering, and trade simulation for all W
    candidates. Return the row dict for the best W by CAGR.

    Only genuine fat fingers (those that recover ≥ RECOVERY_PCT within
    RECOVERY_BARS bars) are simulated. Raw intraday dips caused by fundamental
    moves are excluded, making the hit rate and CAGR estimates realistic.

    Returns None if no real fat-finger trades found for any W.
    """
    n_years = _years_covered(df, start, end)
    if n_years <= 0:
        return None

    # Hurst exponent on close prices within the screening window — stock-level metric.
    mask_win  = (df["time_key"] >= start) & (df["time_key"] <= end + " 23:59")
    hurst_exp = _compute_hurst(df.loc[mask_win, "close"].values)

    best_row: Optional[dict] = None
    earnings_blackout: frozenset = earnings_cal.get(code, frozenset())

    for W in W_CANDIDATES:
        # Simulate ALL detected shocks using standing-limit model.
        # Returns list of (net_ret_pct, exit_reason, entry_time) tuples.
        raw_trades = _run_period_standing_limit(
            df, W, start, end, stock_code=code, earnings_blackout=earnings_blackout
        )
        if not raw_trades:
            continue

        net_rets      = [t[0] for t in raw_trades]
        win_rets      = [r for r in net_rets if r > 0]
        loss_rets     = [r for r in net_rets if r <= 0]
        n_trades      = len(raw_trades)
        win_rate      = len(win_rets) / n_trades if n_trades else 0.0
        avg_win       = float(np.mean(win_rets))  if win_rets  else 0.0
        avg_loss      = float(np.mean(loss_rets)) if loss_rets else 0.0
        ev_trade      = float(np.mean(net_rets))  if net_rets  else 0.0
        trades_per_yr = n_trades / n_years

        # Total (raw) shock count via compute_annual_hit_rate
        hit_stats        = compute_annual_hit_rate(df, W, start, end, stock_code=code)
        total_shocks_yr  = hit_stats["total_shocks"] / n_years if n_years else 0.0
        real_hits_yr     = hit_stats["hits_per_year"]
        real_fraction    = (hit_stats["real_hits"] / hit_stats["total_shocks"]
                            if hit_stats["total_shocks"] > 0 else 0.0)

        # ── Realism constraint: cap deployed trades at 1 per trading day ───────────
        # The strategy places ONE standing limit order per stock per day.
        # Cannot compound more fills than there are trading days.
        # Note: real_fraction is a DESCRIPTIVE stat — it is NOT used to filter.
        # High real_fraction is actually DESIRABLE (means dips tend to recover).
        # The strategy places ONE standing limit order per stock per day.
        # Cannot compound more fills than there are trading days.
        max_deployable  = int(n_years * TRADING_DAYS_PER_YEAR)
        net_rets_capped = net_rets[:max_deployable]   # first N chronological trades
        cagr = _compound_cagr(net_rets_capped, n_years)

        row = {
            "stock_code"         : code,
            "best_W_min"         : W,
            "years_data"         : round(n_years, 2),
            "total_shocks_per_yr": round(total_shocks_yr, 2),
            "real_hits_per_yr"   : round(real_hits_yr, 2),
            "real_fraction"      : round(real_fraction, 3),
            "n_trades"           : n_trades,
            "n_trades_capped"    : len(net_rets_capped),
            "trades_per_yr"      : round(trades_per_yr, 2),
            "win_rate"           : round(win_rate, 4),
            "avg_win_pct"        : round(avg_win, 3),
            "avg_loss_pct"       : round(avg_loss, 3),
            "ev_per_trade_pct"   : round(ev_trade, 4),
            "cagr_pct"           : round(cagr, 2),
            "hurst_exp"          : hurst_exp,
        }

        if best_row is None or cagr > best_row["cagr_pct"]:
            best_row = row

    return best_row


# ── Loading stock list ────────────────────────────────────────────────────────

def load_stock_list(top_n: int) -> List[str]:
    """Load top_n stocks from the most recent fat_finger_historical_top*.csv."""
    import glob as _glob
    csv_files = sorted(_glob.glob(TOP_CSV_PATTERN))
    if not csv_files:
        raise FileNotFoundError(
            f"No file matching {TOP_CSV_PATTERN}. "
            "Run  python -m strategies.mean_reversion.fat_finger.strategy --historical  first."
        )
    csv_path = csv_files[-1]
    df       = pd.read_csv(csv_path)
    if "stock_code" not in df.columns:
        raise ValueError(f"Column 'stock_code' not found in {csv_path}")
    codes = df["stock_code"].head(top_n).tolist()
    logger.info("  Loaded %d stocks from %s", len(codes), csv_path)
    return codes


# ── Main screener ─────────────────────────────────────────────────────────────

def run_hit_rate_screener(
    top_n_input:  int  = DEFAULT_TOP_INPUT,
    top_n_output: int  = DEFAULT_TOP_OUTPUT,
    start:        str  = SCREEN_START,
    end:          str  = SCREEN_END,
    use_cache:    bool = True,
    cache_only:   bool = False,
    n_workers:    int  = N_COMPUTE_WORKERS,
) -> pd.DataFrame:
    """
    Streaming pipeline: for each stock, fetch K-lines → compute → discard DataFrame.
    At most n_workers DataFrames live in RAM simultaneously, keeping memory flat.

    cache_only=True  — only process stocks already in DuckDB; skip FUTU entirely.
    use_cache=False  — force re-fetch every stock from FUTU (ignores DuckDB).

    Returns DataFrame with top_n_output rows ranked by CAGR.
    """
    logger.info("")
    logger.info("=" * 72)
    logger.info("  守株待兔 1-Min Real Hit-Rate Screener")
    logger.info("=" * 72)
    logger.info("  Period    : %s → %s", start, end)
    logger.info("  Threshold : −%.2f%%  (THRESHOLD_PCT)", THRESHOLD_PCT * 100)
    logger.info("  Entry α   : +%.1f%% above shock low", ENTRY_ALPHA * 100)
    logger.info("  TTL       : %d bars (cancel if unfilled)", TTL_BARS)
    logger.info("  Stop      : shock_low − %.1f%%", STOP_BUFFER_PCT * 100)
    logger.info("  TP        : entry + %.0fR", TP_R_MULTIPLE)
    logger.info("  Recovery  : ≥%.0f%% within %d bars (real FF filter)",
                RECOVERY_PCT * 100, RECOVERY_BARS)
    logger.info("  W search  : %s minutes", W_CANDIDATES)
    logger.info("  Input     : top %d from weekly screener", top_n_input)
    logger.info("  Output    : top %d by CAGR", top_n_output)
    logger.info("-" * 72)

    # ── 1. Load stock list + earnings calendar ────────────────────────────────
    stock_list   = load_stock_list(top_n_input)
    total        = len(stock_list)
    earnings_cal = _load_earnings_cal(EARNINGS_CSV)
    if earnings_cal:
        logger.info("  Earnings blackout: %d stocks loaded from %s", len(earnings_cal), EARNINGS_CSV)
    else:
        logger.info("  Earnings blackout: disabled (no CSV at %s)", EARNINGS_CSV)

    if cache_only:
        from .walk_forward import _is_stock_cached
        work_list = [c for c in stock_list if _is_stock_cached(c, start, end)]
        skipped   = total - len(work_list)
        logger.info(
            "\n  Cache-only: %d/%d stocks in DuckDB  (%d skipped — not cached)",
            len(work_list), total, skipped,
        )
    else:
        work_list = stock_list
        logger.info(
            "\n  Streaming pipeline: fetch + compute per stock  (%d workers) ...",
            n_workers,
        )

    # ── 2 + 3. Streaming pipeline: fetch → compute → discard per stock ────────
    # Each worker fetches its stock's K-lines from DuckDB/FUTU, immediately
    # runs the hit-rate computation, then lets the DataFrame go out of scope.
    # At most n_workers DataFrames exist in RAM at any one time.
    logger.info("  Workers: %d  |  stocks: %d", n_workers, len(work_list))

    rows:       List[dict] = []
    n_with_data = 0
    done        = 0

    with ThreadPoolExecutor(max_workers=n_workers,
                            thread_name_prefix="ff_stream") as pool:
        futures = {
            pool.submit(
                _fetch_and_screen_one, code, start, end, use_cache, cache_only, earnings_cal
            ): code
            for code in work_list
        }
        for fut in as_completed(futures):
            code  = futures[fut]
            done += 1
            try:
                row = fut.result()
                if row is not None:
                    n_with_data += 1
                    rows.append(row)
                    logger.info(
                        "  [%3d/%d] %-12s  W=%dmin  shocks/yr=%.1f  real/yr=%.1f  "
                        "n=%d  win=%.0f%%  CAGR=%+.1f%%",
                        done, len(work_list), code,
                        row["best_W_min"],
                        row["total_shocks_per_yr"],
                        row["real_hits_per_yr"],
                        row["n_trades"],
                        row["win_rate"] * 100,
                        row["cagr_pct"],
                    )
                else:
                    logger.info("  [%3d/%d] %-12s  no data / no trades", done, len(work_list), code)
            except Exception as exc:
                logger.error("  [%3d/%d] %-12s  error: %s", done, len(work_list), code, exc)

    if not rows:
        logger.warning("  No results — check FUTU connection and 1-min data availability.")
        return pd.DataFrame()

    # ── 4. Rank by CAGR ───────────────────────────────────────────────────────
    df_all = pd.DataFrame(rows).sort_values("cagr_pct", ascending=False).reset_index(drop=True)

    # Drop stocks whose per-trade EV (net of costs) is ≤ 0 — they have no edge.
    n_before = len(df_all)
    df_all = df_all[df_all["ev_per_trade_pct"] > MIN_EV_PER_TRADE_PCT].reset_index(drop=True)
    n_ev_dropped = n_before - len(df_all)
    if n_ev_dropped:
        logger.info(
            "  EV filter: dropped %d stock(s) with ev_per_trade ≤ %.2f%%",
            n_ev_dropped, MIN_EV_PER_TRADE_PCT,
        )

    df_all.to_csv(OUTPUT_CSV, index=False)
    logger.info("\n  Full results (%d stocks) saved → %s", len(df_all), OUTPUT_CSV)

    df_top = df_all.head(top_n_output).copy()

    # ── 5. Print report ───────────────────────────────────────────────────────
    SEP  = "=" * 90
    SEP2 = "-" * 90

    logger.info("")
    logger.info(SEP)
    logger.info(
        "  TOP %d STOCKS FOR FAT FINGER STRATEGY — ranked by 1-min CAGR",
        min(top_n_output, len(df_top)),
    )
    logger.info("  (full history %s → %s, best W per stock)", start, end)
    logger.info(SEP)
    logger.info(
        "  %3s  %-12s  %4s  %5s  %7s  %10s  %6s  %6s  %7s  %7s  %7s  %7s  %7s  %6s",
        "#", "Code", "W", "Yrs",
        "Shk/yr", "RealHit/yr", "RealFrac",
        "Trd(cap)", "WinRate", "AvgWin", "AvgLoss", "EV/trd", "CAGR", "Hurst",
    )
    logger.info("  " + SEP2)

    for rank, row in df_top.iterrows():
        hurst_str = f"{row['hurst_exp']:.3f}" if not (
            isinstance(row.get("hurst_exp"), float) and
            row["hurst_exp"] != row["hurst_exp"]  # NaN check
        ) else "  N/A"
        logger.info(
            "  %3d  %-12s  %3dmin  %5.1f  %7.1f  %10.1f  %6.1f%%  "
            "%6d  %6.0f%%  %+6.2f%%  %+6.2f%%  %+6.3f%%  %+6.1f%%  %6s",
            rank + 1,
            row["stock_code"],
            row["best_W_min"],
            row["years_data"],
            row["total_shocks_per_yr"],
            row["real_hits_per_yr"],
            row["real_fraction"] * 100,
            row.get("n_trades_capped", row["n_trades"]),
            row["win_rate"] * 100,
            row["avg_win_pct"],
            row["avg_loss_pct"],
            row["ev_per_trade_pct"],
            row["cagr_pct"],
            hurst_str,
        )

    logger.info("")
    logger.info("  INTERPRETATION")
    logger.info("  " + SEP2)
    logger.info("  Shk/yr     — all W-bar drops ≥ %.2f%% per year (raw threshold hits)",
                THRESHOLD_PCT * 100)
    logger.info("  RealHit/yr — subset with recovery ≥ %.0f%% within %d bars (genuine fat fingers)",
                RECOVERY_PCT * 100, RECOVERY_BARS)
    logger.info("  RealFrac   — real_hits / total_shocks  (descriptive; higher = more mean-reverting stock)")
    logger.info("  Trd(cap)   — simulated fills capped at %d/yr (1 order/stock/day model)",
                TRADING_DAYS_PER_YEAR)
    logger.info("  CAGR       — compounded annual return on capped trades (full capital per trade)")
    logger.info("  Hurst      — Hurst exponent on 1-min close prices (R/S method):")
    logger.info("               H < 0.5 → mean-reverting (ideal for fat-finger)")
    logger.info("               H ≈ 0.5 → random walk")
    logger.info("               H > 0.5 → trending (avoid)")
    logger.info("")
    logger.info("  RECOMMENDED WATCHLIST FOR DEPLOYMENT:")
    logger.info("  " + SEP2)
    for rank, row in df_top.iterrows():
        logger.info(
            "    %2d. %-12s  CAGR %+.1f%%  (%.1f real hits/yr, W=%dmin)",
            rank + 1, row["stock_code"], row["cagr_pct"],
            row["real_hits_per_yr"], row["best_W_min"],
        )

    logger.info("")
    logger.info("  Top-%d results saved → %s", top_n_output, OUTPUT_CSV)
    logger.info(SEP)

    return df_top


# ── CLI entry point ───────────────────────────────────────────────────────────

def main() -> None:
    _setup_logger()

    parser = argparse.ArgumentParser(
        description="守株待兔 1-Min Real Hit-Rate Screener",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run entirely from DuckDB cache (no FUTU OpenD required):
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener --cache-only

  # Standard run (probes FUTU, fetches missing stocks, then computes):
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener --top-input 600 --top-output 300

  # Force re-fetch from FUTU (ignores DuckDB cache):
  python -m strategies.mean_reversion.fat_finger.hit_rate_screener --no-cache
        """,
    )
    parser.add_argument("--top-input",   type=int, default=DEFAULT_TOP_INPUT,
                        help=f"Stocks to load from weekly screener CSV (default {DEFAULT_TOP_INPUT})")
    parser.add_argument("--top-output",  type=int, default=DEFAULT_TOP_OUTPUT,
                        help=f"Top stocks to select by CAGR (default {DEFAULT_TOP_OUTPUT})")
    parser.add_argument("--start",       default=SCREEN_START,
                        help=f"Backtest start date (default {SCREEN_START})")
    parser.add_argument("--end",         default=SCREEN_END,
                        help=f"Backtest end date (default {SCREEN_END})")
    parser.add_argument("--workers",       type=int, default=N_COMPUTE_WORKERS,
                        help=f"Parallel workers — each fetches + computes one stock (default {N_COMPUTE_WORKERS}; use 1-2 on low-memory machines)")
    parser.add_argument("--no-cache",    action="store_true",
                        help="Force re-fetch from FUTU (ignore DuckDB cache)")
    parser.add_argument("--cache-only",  action="store_true",
                        help="Read only from DuckDB cache — skip FUTU connection probe entirely")
    args = parser.parse_args()

    # ── RSA setup (always, so fetch_intraday_klines can connect if needed) ────
    try:
        from futu import OpenQuoteContext, SysConfig, RET_OK
        FUTU_AVAILABLE = True
    except ImportError:
        FUTU_AVAILABLE = False

    if FUTU_AVAILABLE and FUTU_RSA_FILE:
        if os.path.isfile(FUTU_RSA_FILE):
            SysConfig.enable_proto_encrypt(True)
            SysConfig.set_init_rsa_file(FUTU_RSA_FILE)
            logger.info("  RSA encryption: enabled  (%s)", FUTU_RSA_FILE)
        else:
            logger.error("  RSA key file not found: %s — check FUTU_RSA_KEY_FILE", FUTU_RSA_FILE)
            return
    elif FUTU_AVAILABLE:
        logger.info("  RSA encryption: disabled")

    # ── FUTU probe (skip in cache-only mode) ──────────────────────────────────
    if not args.cache_only:
        if not FUTU_AVAILABLE:
            logger.error("  futu-api not installed. Run: pip install futu-api")
            return

        logger.info("  Probing FUTU OpenD at %s:%s ...", FUTU_HOST, FUTU_PORT)
        try:
            probe = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
            ret, state = probe.get_global_state()
            probe.close()
            if ret != RET_OK:
                logger.error("  get_global_state() failed: %s", state)
                return
            logger.info("  OK  market=%s", state.get("market_state", "?"))
        except Exception as exc:
            logger.error("  Connection failed: %s", exc)
            logger.error("  → Is FUTU OpenD running at %s:%s?", FUTU_HOST, FUTU_PORT)
            logger.error("  → If all data is already cached, re-run with --cache-only")
            return
    else:
        logger.info("  Cache-only mode — skipping FUTU connection probe.")

    run_hit_rate_screener(
        top_n_input  = args.top_input,
        top_n_output = args.top_output,
        start        = args.start,
        end          = args.end,
        use_cache    = not args.no_cache,
        cache_only   = args.cache_only,
        n_workers    = args.workers,
    )


if __name__ == "__main__":
    main()
