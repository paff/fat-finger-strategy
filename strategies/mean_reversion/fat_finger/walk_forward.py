"""
守株待兔 Fat Finger Strategy — Intraday Walk-Forward Grid Search
================================================================
Implements Option 3 from the strategy spec:

    Train    2016–2021 → grid search W ∈ {1, 3, 5, 10} minutes
                         select best W by block-bootstrap CI lower bound
    Validate 2022–2023 → confirm locked W gives positive mean EV
    Test     2024–2025 → single locked run; report DSR + 95% bootstrap CI

Shock definition (Section 3 of spec):
    At 1-min bar t: min(low[t-W+1 : t+1]) / close[t-W] ≤ (1 − X%)
    where X = THRESHOLD_PCT (currently 4.37%)

Entry / exit (Sections 4–5 of spec):
    Entry limit  = shock_low × (1 + ENTRY_ALPHA)          [fills if low ≤ entry]
    TTL          = TTL_BARS bars to fill, else cancel
    Stop         = shock_low × (1 − STOP_BUFFER_PCT)      [checked before TP]
    TP           = entry + TP_R_MULTIPLE × (entry − stop)
    Time stop    = exit at close after TIME_STOP_BARS bars

Acceptance criteria (Section 9 of spec) — all four must pass:
    1. Bootstrap 95% CI lower bound > 0 on test set
    2. ≥ 50 test-period trades
    3. Validate-period mean EV > 0
    4. DSR ≥ 0.95 (penalises the 4-way W grid search)

K-line data is cached in a DuckDB database (KLINE_CACHE_DB) for fast columnar
reads.  Subsequent runs skip the FUTU API entirely and query the local DB,
giving ~10× faster load times vs gzip CSV at scale.
"""

from __future__ import annotations

import math
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    FUTU_HOST, FUTU_PORT,
    THRESHOLD_PCT, ROUND_TRIP_COST,
    W_CANDIDATES,
    ENTRY_ALPHA, TTL_BARS, TIME_STOP_BARS,
    STOP_BUFFER_PCT, TP_R_MULTIPLE,
    WF_TRAIN_START, WF_TRAIN_END,
    WF_VALIDATE_START, WF_VALIDATE_END,
    WF_TEST_START, WF_TEST_END,
    BOOTSTRAP_N, BOOTSTRAP_BLOCK, DSR_N_TRIALS,
    KLINE_CACHE_DB,
    MIN_WF_TRAIN_HITS, MIN_WF_TEST_TRADES,
    RECOVERY_BARS, RECOVERY_PCT, MIN_REAL_HITS_PER_YEAR,
    FUTU_1MIN_LOOKBACK_YEARS,
)
from .models import ShockTrade, BootstrapCI, WalkForwardResult

# ── Optional dependencies ─────────────────────────────────────────────────────
try:
    from futu import OpenQuoteContext, KLType, AuType, RET_OK
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

try:
    from scipy.stats import norm as _scipy_norm
    _SCIPY = True
except ImportError:
    _SCIPY = False

try:
    import duckdb
    _DUCKDB = True
except ImportError:
    _DUCKDB = False


# ─────────────────────────────────────────────────────────────────────────────
# Normal CDF / PPF helpers (with scipy fallback)
# ─────────────────────────────────────────────────────────────────────────────

def _norm_cdf(x: float) -> float:
    if _SCIPY:
        return float(_scipy_norm.cdf(x))
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    if _SCIPY:
        return float(_scipy_norm.ppf(p))
    # Abramowitz & Stegun §26.2.23 rational approximation
    p = max(1e-9, min(1.0 - 1e-9, p))
    if p < 0.5:
        return -_norm_ppf(1.0 - p)
    t = math.sqrt(-2.0 * math.log(1.0 - p))
    c0, c1, c2 = 2.515517, 0.802853, 0.010328
    d1, d2, d3 = 1.432788, 0.189269, 0.001308
    return t - (c0 + c1 * t + c2 * t ** 2) / (1.0 + d1 * t + d2 * t ** 2 + d3 * t ** 3)


# ─────────────────────────────────────────────────────────────────────────────
# K-line cache helpers  (backed by data.kline_store.KlineStore)
# ─────────────────────────────────────────────────────────────────────────────

from typing import Iterator
from data.kline_store import KlineStore, KLINE_COLS as _KLINE_COLS


def _futu_fetch(stock_code: str, start: str, end: str) -> Iterator[pd.DataFrame]:
    """
    Stream 1-min OHLCV bars from FUTU API for stock_code over [start, end].

    Yields one DataFrame per page from FUTU's paginated request_history_kline.
    Each yielded chunk is upserted by KlineStore immediately, making the overall
    fetch resumable: if the process dies mid-fetch, the next run resumes from
    the last page that was successfully upserted.

    Yields nothing (empty generator) if FUTU is unavailable or every page errors.
    """
    if not FUTU_AVAILABLE:
        return

    quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
    try:
        page_key = None
        while True:
            ret, data, page_key = quote_ctx.request_history_kline(
                code         = stock_code,
                start        = start,
                end          = end,
                ktype        = KLType.K_1M,
                autype       = AuType.QFQ,
                max_count    = 1000,
                page_req_key = page_key,
            )
            if ret != RET_OK:
                print(f"  [WF] fetch error {stock_code}: {data}")
                return
            yield data[_KLINE_COLS]
            if page_key is None:
                return
    finally:
        quote_ctx.close()


def _is_stock_cached(stock_code: str, start: str = "", end: str = "") -> bool:
    """
    Return True if the DuckDB cache has rows for stock_code covering [start, end].

    If start/end are omitted, returns True if ANY rows exist.

    FUTU only retains ~FUTU_1MIN_LOOKBACK_YEARS of 1-min history.  If the
    cache starts after the requested start but the gap is within that lookback
    (meaning FUTU simply has no older data), the cache is treated as complete.
    """
    store = KlineStore(KLINE_CACHE_DB)
    cached_start, cached_end = store.get_cached_range(stock_code)

    if not start or not end:
        return cached_end is not None

    if cached_end is None:
        return False

    if cached_end < end:
        return False

    if cached_start <= start:
        return True

    gap_years = (
        datetime.strptime(cached_start, "%Y-%m-%d")
        - datetime.strptime(start, "%Y-%m-%d")
    ).days / 365.25
    return gap_years <= FUTU_1MIN_LOOKBACK_YEARS


def fetch_intraday_klines(
    stock_code: str,
    start:      str,
    end:        str,
    use_cache:  bool = True,
) -> pd.DataFrame:
    """
    Fetch 1-minute OHLCV bars for stock_code over [start, end].

    Delegates to KlineStore for the cache-first strategy:
        1. Cache fully covers [start, end] → return from DuckDB (no FUTU call)
        2. No cache                         → fetch full range from FUTU, upsert
        3. Partial cache (end not covered)  → fetch missing days from FUTU, append
        4. use_cache=False                  → always fetch from FUTU, upsert

    Returns DataFrame with columns: time_key, open, high, low, close, volume, turnover
    """
    if not _DUCKDB:
        print("  [WF] duckdb not installed — run: pip install duckdb")
        return pd.DataFrame(columns=_KLINE_COLS)

    store = KlineStore(KLINE_CACHE_DB)
    return store.fetch(stock_code, start, end, _futu_fetch, use_cache=use_cache)


# ─────────────────────────────────────────────────────────────────────────────
# Shock detection — rolling W-bar drop ≥ X%
# ─────────────────────────────────────────────────────────────────────────────

def detect_shocks(
    df:    pd.DataFrame,
    W:     int,
    X_pct: float = THRESHOLD_PCT,
) -> pd.DataFrame:
    """
    Find bars where a W-minute rolling drop ≥ X_pct occurred.

    Shock condition at bar t:
        min(low[t-W+1 : t+1]) / close[t-W]  ≤  (1 − X_pct)

    Returns the subset of df at shock bars with extra columns:
        shock_low  — lowest low in the W-bar rolling window
        ref_close  — close W bars prior (the reference price)
        drop_pct   — realised drop (negative)
    """
    df = df.reset_index(drop=True).copy()
    df["ref_close"] = df["close"].shift(W)
    df["shock_low"] = df["low"].rolling(W).min()
    ref = df["ref_close"].replace(0.0, np.nan)
    df["drop_pct"]  = (df["shock_low"] - ref) / ref
    return df[df["drop_pct"] <= -X_pct].dropna(subset=["ref_close", "shock_low"])


# ─────────────────────────────────────────────────────────────────────────────
# Real fat-finger classifier — recovery-based filter
# ─────────────────────────────────────────────────────────────────────────────

def classify_real_fat_finger(
    df:            pd.DataFrame,
    i:             int,
    recovery_bars: int   = RECOVERY_BARS,
    recovery_pct:  float = RECOVERY_PCT,
) -> bool:
    """
    Return True if the shock at positional index i looks like a genuine fat finger.

    Criterion — Recovery:
        Within recovery_bars 1-min bars AFTER the shock bar, the high of at
        least one bar must reach:

            shock_low + recovery_pct × (ref_close − shock_low)

        A real fat finger reverts quickly (30 min ≈ 30 bars).  A real
        fundamental move stays down.

    df must already contain columns "shock_low" and "ref_close" (added by
    detect_shocks or compute_annual_hit_rate).
    """
    n          = len(df)
    ref_close  = float(df.iat[i, df.columns.get_loc("ref_close")])
    shock_low  = float(df.iat[i, df.columns.get_loc("shock_low")])
    drop       = ref_close - shock_low

    if drop <= 0 or ref_close <= 0:
        return False

    recovery_target = shock_low + recovery_pct * drop
    end             = min(i + recovery_bars + 1, n)

    if end <= i + 1:          # not enough forward bars to judge
        return False

    max_hi = float(df["high"].iloc[i + 1 : end].max())
    return max_hi >= recovery_target


# ─────────────────────────────────────────────────────────────────────────────
# Annual hit-rate computation — real fat fingers per year (1-min bars)
# ─────────────────────────────────────────────────────────────────────────────

def compute_annual_hit_rate(
    df_1min:       pd.DataFrame,
    W:             int,
    start:         str,
    end:           str,
    recovery_bars: int   = RECOVERY_BARS,
    recovery_pct:  float = RECOVERY_PCT,
    stock_code:    str   = "",
) -> dict:
    """
    Count raw and real fat-finger events in [start, end] using 1-min bars.

    A shock is "real" if classify_real_fat_finger() returns True (price
    recovers ≥ recovery_pct of the drop within recovery_bars bars).

    Returns a dict:
        stock          — stock code
        total_shocks   — all W-bar drops ≥ THRESHOLD_PCT detected
        real_hits      — subset classified as genuine fat fingers
        years_covered  — calendar years spanned by [start, end]
        hits_per_year  — real_hits / years_covered
        shock_dates    — ISO timestamps of real fat-finger bars
    """
    from datetime import datetime as _dt

    mask  = (df_1min["time_key"] >= start) & (df_1min["time_key"] <= end + " 23:59")
    df_p  = df_1min[mask].reset_index(drop=True)

    empty = {"stock": stock_code, "total_shocks": 0, "real_hits": 0,
             "years_covered": 0.0, "hits_per_year": 0.0, "shock_dates": []}
    if df_p.empty:
        return empty

    # Augment with rolling columns used by both detect_shocks and classify_real_fat_finger
    df_p = df_p.copy()
    df_p["ref_close"] = df_p["close"].shift(W)
    df_p["shock_low"] = df_p["low"].rolling(W).min()
    ref              = df_p["ref_close"].replace(0.0, np.nan)
    df_p["drop_pct"] = (df_p["shock_low"] - ref) / ref
    shocks           = df_p[df_p["drop_pct"] <= -THRESHOLD_PCT].dropna(
        subset=["ref_close", "shock_low"]
    )

    if shocks.empty:
        return empty

    real_dates: List[str] = []
    for idx in shocks.index:
        if classify_real_fat_finger(df_p, idx, recovery_bars, recovery_pct):
            real_dates.append(str(df_p.at[idx, "time_key"]))

    t0    = _dt.strptime(start, "%Y-%m-%d")
    t1    = _dt.strptime(end,   "%Y-%m-%d")
    years = max((t1 - t0).days / 365.25, 1.0 / 365.25)

    return {
        "stock":         stock_code,
        "total_shocks":  len(shocks),
        "real_hits":     len(real_dates),
        "years_covered": round(years, 2),
        "hits_per_year": round(len(real_dates) / years, 2),
        "shock_dates":   real_dates,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Trade simulation — limit order entry & structured exit
# ─────────────────────────────────────────────────────────────────────────────

def simulate_intraday_trades(
    df:              pd.DataFrame,
    shock_indices:   "pd.Index",
    W:               int               = 5,
    entry_alpha:     float             = ENTRY_ALPHA,
    ttl_bars:        int               = TTL_BARS,
    stop_buffer:     float             = STOP_BUFFER_PCT,
    tp_r:            float             = TP_R_MULTIPLE,
    time_stop_bars:  int               = TIME_STOP_BARS,
    round_trip_cost: float             = ROUND_TRIP_COST,
    stock_code:      str               = "",
) -> List[ShockTrade]:
    """
    Simulate limit-order entries and exits for each detected shock index.

    Fill model:
        entry = shock_low × (1 + entry_alpha)
        Scan bars [i+1, i+ttl_bars]: fill at entry if low[j] ≤ entry.
        If no fill → skip (avoids stale knife-catching).

    Exit priority (evaluated each bar after fill):
        1. Stop   = shock_low × (1 − stop_buffer)   [checked before TP]
        2. TP     = entry + tp_r × (entry − stop)
        3. Time   = close after time_stop_bars bars

    Overlapping trades are suppressed: new shocks are ignored while a
    trade is still open.
    """
    if df.empty or len(shock_indices) == 0:
        return []

    df = df.reset_index(drop=True)
    lo   = df["low"].values
    hi   = df["high"].values
    cl   = df["close"].values
    ts   = df["time_key"].values
    n    = len(df)

    trades: List[ShockTrade] = []
    in_trade_until = -1

    for shock_loc in shock_indices:
        i = int(shock_loc)
        if i <= in_trade_until:
            continue

        shock_low = float(df.at[i, "shock_low"])
        if shock_low <= 0:
            continue

        entry = shock_low * (1.0 + entry_alpha)
        stop  = shock_low * (1.0 - stop_buffer)
        risk  = max(entry - stop, 1e-8)
        tp    = entry + tp_r * risk

        # ── Seek fill ─────────────────────────────────────────────────────────
        fill_bar: Optional[int] = None
        for j in range(i + 1, min(i + ttl_bars + 1, n)):
            if lo[j] <= entry:
                fill_bar = j
                break
        if fill_bar is None:
            continue

        fill_date = str(ts[fill_bar])[:10]

        # ── Track to exit ─────────────────────────────────────────────────────
        exit_px     = None
        exit_reason = "time_stop"

        for k in range(fill_bar + 1, min(fill_bar + time_stop_bars + 1, n)):
            # EOD force-exit: never carry position overnight
            if str(ts[k])[:10] != fill_date:
                eod = k - 1
                exit_px, exit_reason = cl[eod], "eod_force"
                in_trade_until = eod
                break
            # Conservative: assume stop is tested before TP within same bar
            if lo[k] <= stop:
                exit_px, exit_reason = stop, "stop"
                in_trade_until = k
                break
            if hi[k] >= tp:
                exit_px, exit_reason = tp, "tp"
                in_trade_until = k
                break
        else:
            eod = min(fill_bar + time_stop_bars, n - 1)
            exit_px = cl[eod]
            in_trade_until = eod

        gross = (exit_px - entry) / entry
        net   = gross - round_trip_cost

        trades.append(ShockTrade(
            stock       = stock_code,
            entry_time  = str(ts[fill_bar]),
            bar_W       = W,
            entry       = round(entry, 4),
            exit_price  = round(exit_px, 4),
            exit_reason = exit_reason,
            gross_ret   = round(gross * 100, 3),
            net_ret     = round(net   * 100, 3),
        ))

    return trades


# ─────────────────────────────────────────────────────────────────────────────
# Block-bootstrap CI for mean EV
# ─────────────────────────────────────────────────────────────────────────────

def block_bootstrap_ev(
    net_rets:    List[float],
    n_bootstrap: int = BOOTSTRAP_N,
    block_size:  int = BOOTSTRAP_BLOCK,
) -> BootstrapCI:
    """
    Moving-block bootstrap (MBB) 95% CI for mean net return.

    Blocks of consecutive trades are resampled with replacement to preserve
    local autocorrelation (e.g. consecutive fat-finger events in the same
    market regime tend to have correlated outcomes).
    """
    arr = np.asarray(net_rets, dtype=float)
    n   = len(arr)
    ev  = float(np.mean(arr)) if n > 0 else 0.0

    if n < max(2, block_size):
        return BootstrapCI(ev_mean=ev, ci_low=ev, ci_high=ev, positive_ev=ev > 0)

    rng      = np.random.default_rng(seed=42)
    bs_means = np.empty(n_bootstrap)
    max_st   = max(1, n - block_size + 1)

    for b in range(n_bootstrap):
        idx = []
        while len(idx) < n:
            s = int(rng.integers(0, max_st))
            idx.extend(range(s, min(s + block_size, n)))
        bs_means[b] = float(np.mean(arr[np.asarray(idx[:n])]))

    lo = float(np.percentile(bs_means, 2.5))
    hi = float(np.percentile(bs_means, 97.5))
    return BootstrapCI(ev_mean=ev, ci_low=lo, ci_high=hi, positive_ev=lo > 0)


# ─────────────────────────────────────────────────────────────────────────────
# Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
# ─────────────────────────────────────────────────────────────────────────────

def compute_dsr(
    sharpe:   float,
    n_trials: int,
    n_obs:    int,
    skew:     float = 0.0,
    kurt:     float = 3.0,
) -> float:
    """
    DSR = Prob(true SR > 0) after penalising for n_trials independent tests.

    Adjusts the observed Sharpe Ratio downward by the expected maximum SR
    achievable by chance across n_trials trials, then returns the normal CDF
    probability that the deflated SR exceeds zero.

    Returns a value in [0, 1]; DSR ≥ 0.95 is the acceptance threshold.
    """
    if n_obs < 4:
        return 0.0

    gamma_em = 0.5772156649  # Euler-Mascheroni constant

    # Expected maximum SR across n_trials independent trials (BLP 2014, eq. 11).
    # The formula produces e_max in t-statistic units (order statistics of N(0,1)).
    # Divide by sqrt(n_obs) to convert to per-trade SR units so the subtraction
    # (sharpe - e_max) is dimensionally consistent.
    e_max_tstat = (
        (1.0 - gamma_em) * _norm_ppf(1.0 - 1.0 / max(n_trials, 2))
        + gamma_em        * _norm_ppf(1.0 - 1.0 / (max(n_trials, 2) * math.e))
    ) if n_trials > 1 else 0.0
    e_max = e_max_tstat / math.sqrt(n_obs)  # scale to per-trade SR units

    # SR standard error adjusted for non-normality
    var_sr = (1.0 - skew * sharpe + ((kurt - 1.0) / 4.0) * sharpe ** 2) / (n_obs - 1)
    sr_std = math.sqrt(max(var_sr, 1e-12))

    return float(_norm_cdf((sharpe - e_max) / sr_std))


# ─────────────────────────────────────────────────────────────────────────────
# Period runner — run one W on a date slice
# ─────────────────────────────────────────────────────────────────────────────

def run_period(
    df_1min:    pd.DataFrame,
    W:          int,
    start:      str,
    end:        str,
    stock_code: str = "",
) -> List[ShockTrade]:
    """Detect shocks and simulate trades for a fixed W on [start, end]."""
    mask = (
        (df_1min["time_key"] >= start) &
        (df_1min["time_key"] <= end + " 23:59")
    )
    df_p = df_1min[mask].reset_index(drop=True)
    if df_p.empty:
        return []

    shocks = detect_shocks(df_p, W)
    if shocks.empty:
        return []

    # detect_shocks adds shock_low to its own copy; augment df_p so that
    # simulate_intraday_trades can read df.at[i, "shock_low"] correctly.
    df_p = df_p.copy()
    df_p["shock_low"] = df_p["low"].rolling(W).min()
    return simulate_intraday_trades(df_p, shocks.index, W=W, stock_code=stock_code)


def _mean_ev(trades: List[ShockTrade]) -> float:
    return float(np.mean([t.net_ret for t in trades])) if trades else 0.0


def _sharpe(trades: List[ShockTrade]) -> float:
    if len(trades) < 2:
        return 0.0
    rets = np.array([t.net_ret for t in trades])
    std  = float(np.std(rets, ddof=1))
    return float(np.mean(rets) / std) if std > 1e-10 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Grid search — find best W on training period
# ─────────────────────────────────────────────────────────────────────────────

def grid_search_W(
    df_1min:      pd.DataFrame,
    W_candidates: List[int] = W_CANDIDATES,
    train_start:  str       = WF_TRAIN_START,
    train_end:    str       = WF_TRAIN_END,
    stock_code:   str       = "",
    verbose:      bool      = True,
) -> Tuple[int, Dict[int, float], Dict[int, int]]:
    """
    Evaluate each candidate W on the training period.

    Selection criterion: highest block-bootstrap 95% CI lower bound
    (conservative — maximises worst-case EV, not point estimate).

    Returns (best_W, {W: ci_low}, {W: n_trades}).
    """
    w_scores:  Dict[int, float] = {}
    w_counts:  Dict[int, int]   = {}

    for W in W_candidates:
        trades   = run_period(df_1min, W, train_start, train_end, stock_code)
        net_rets = [t.net_ret for t in trades]
        w_counts[W] = len(trades)

        if len(net_rets) < 5:
            w_scores[W] = -999.0
            if verbose:
                print(f"    W={W:>2}min  {len(trades):>3} trades  ci_low=   N/A (too few)")
            continue

        boot        = block_bootstrap_ev(net_rets)
        w_scores[W] = boot.ci_low

        if verbose:
            print(
                f"    W={W:>2}min  {len(trades):>4} trades  "
                f"ev={boot.ev_mean:>+6.3f}%  "
                f"95% CI=[{boot.ci_low:>+6.3f}%, {boot.ci_high:>+5.3f}%]"
            )

    valid = {w: v for w, v in w_scores.items() if v != -999.0}
    if not valid:
        best_W = W_candidates[min(2, len(W_candidates) - 1)]  # default 5-min
    else:
        best_W = max(valid, key=lambda w: valid[w])

    return best_W, w_scores, w_counts


# ─────────────────────────────────────────────────────────────────────────────
# Full walk-forward for a single stock
# ─────────────────────────────────────────────────────────────────────────────

def walk_forward_one_stock(
    stock:        str,
    W_candidates: List[int] = W_CANDIDATES,
    verbose:      bool      = True,
) -> Optional[WalkForwardResult]:
    """
    Full walk-forward pipeline:
        1. Fetch 1-min bars (FUTU + disk cache)
        2. Grid search W on train period → best_W  (CI-lower-bound criterion)
        3. Validate with locked best_W on 2022–2023
        4. Single test run with locked best_W on 2024–2025
        5. Block-bootstrap CI + DSR on test trades
        6. Apply all 4 acceptance criteria
    """
    if verbose:
        print(f"\n  ── {stock} ──────────────────────────────────────────────")

    # ── 1. Fetch ──────────────────────────────────────────────────────────────
    df = fetch_intraday_klines(stock, WF_TRAIN_START, WF_TEST_END)
    if df.empty:
        if verbose:
            print("    No intraday data (check FUTU connection / K-line quota).")
        return None

    if verbose:
        print(
            f"    Bars: {len(df):,}  "
            f"[{df['time_key'].iloc[0][:10]} → {df['time_key'].iloc[-1][:10]}]"
        )

    # ── 2. Grid search on training period ────────────────────────────────────
    if verbose:
        print(f"    [Train {WF_TRAIN_START} – {WF_TRAIN_END}]  Grid search W:")

    best_W, train_scores, train_counts = grid_search_W(
        df, W_candidates, WF_TRAIN_START, WF_TRAIN_END, stock, verbose=verbose,
    )
    train_ev = train_scores.get(best_W, 0.0)
    max_train_hits = max(train_counts.values(), default=0)

    if verbose:
        print(f"    → best_W = {best_W} min  (ci_low = {train_ev:+.3f}%)")

    # ── Early-exit gate: skip if training event frequency is too low ──────────
    if max_train_hits < MIN_WF_TRAIN_HITS:
        if verbose:
            print(
                f"    Skip ✗  max training trades = {max_train_hits} "
                f"< {MIN_WF_TRAIN_HITS} (MIN_WF_TRAIN_HITS) — "
                f"not enough fat-finger events to estimate edge reliably."
            )
        return None

    # ── 3. Validate with locked W ─────────────────────────────────────────────
    val_trades = run_period(df, best_W, WF_VALIDATE_START, WF_VALIDATE_END, stock)
    val_ev     = _mean_ev(val_trades)

    if verbose:
        print(
            f"    [Validate {WF_VALIDATE_START} – {WF_VALIDATE_END}]  "
            f"W={best_W}min  {len(val_trades)} trades  ev={val_ev:+.3f}%"
        )

    # ── 4. Test with locked W (single run — no re-fitting) ───────────────────
    test_trades = run_period(df, best_W, WF_TEST_START, WF_TEST_END, stock)
    test_net    = [t.net_ret for t in test_trades]
    test_ev     = _mean_ev(test_trades)
    test_sh     = _sharpe(test_trades)
    n_test      = len(test_trades)

    if verbose:
        print(
            f"    [Test {WF_TEST_START} – {WF_TEST_END}]  "
            f"W={best_W}min  {n_test} trades  "
            f"ev={test_ev:+.3f}%  sharpe={test_sh:.3f}"
        )

    # ── 5. Bootstrap CI ───────────────────────────────────────────────────────
    bootstrap = block_bootstrap_ev(test_net if test_net else [0.0])

    # ── 6. DSR ────────────────────────────────────────────────────────────────
    if n_test >= 4:
        arr  = np.array(test_net)
        skew = float(pd.Series(arr).skew())
        kurt = float(pd.Series(arr).kurtosis()) + 3.0  # pandas returns excess kurtosis
    else:
        skew, kurt = 0.0, 3.0

    dsr = compute_dsr(test_sh, len(W_candidates), max(n_test, 4), skew, kurt)

    if verbose:
        print(
            f"    DSR={dsr:.3f}  "
            f"bootstrap 95% CI=[{bootstrap.ci_low:+.3f}%, {bootstrap.ci_high:+.3f}%]"
        )

    # ── 7. Real fat-finger hit rate on test period ────────────────────────────
    hit_stats = compute_annual_hit_rate(
        df, best_W, WF_TEST_START, WF_TEST_END, stock_code=stock
    )
    real_hits_per_year = hit_stats["hits_per_year"]
    real_hit_fraction  = (
        hit_stats["real_hits"] / hit_stats["total_shocks"]
        if hit_stats["total_shocks"] > 0 else 0.0
    )

    if verbose:
        print(
            f"    Real fat-finger rate: {hit_stats['real_hits']} real / "
            f"{hit_stats['total_shocks']} shocks  "
            f"→ {real_hits_per_year:.1f}/yr  "
            f"(recovery ≥{RECOVERY_PCT*100:.0f}% within {RECOVERY_BARS} bars)"
        )

    # ── 8. Acceptance criteria ────────────────────────────────────────────────
    c1 = bootstrap.positive_ev    # CI lower bound > 0
    c2 = n_test >= MIN_WF_TEST_TRADES   # minimum test trades (rare-event calibrated)
    c3 = val_ev > 0               # positive on validate period
    c4 = dsr >= 0.95              # DSR ≥ 95%
    passed = c1 and c2 and c3 and c4

    if verbose:
        verdict = "PASS ✓" if passed else "FAIL ✗"
        print(
            f"    {verdict}  "
            f"(CI_low>0={int(c1)}, n≥{MIN_WF_TEST_TRADES}={int(c2)}, "
            f"val_ev>0={int(c3)}, DSR≥0.95={int(c4)})"
        )

    return WalkForwardResult(
        stock              = stock,
        best_W             = best_W,
        train_ev           = train_ev,
        validate_ev        = val_ev,
        test_ev            = test_ev,
        test_sharpe        = test_sh,
        dsr                = dsr,
        n_test_trades      = n_test,
        bootstrap          = bootstrap,
        passed             = passed,
        real_hits_per_year = real_hits_per_year,
        real_hit_fraction  = real_hit_fraction,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Parallel orchestration over a stock list
# ─────────────────────────────────────────────────────────────────────────────

def run_walk_forward(
    stock_list: List[str],
    n_workers:  int  = 1,
    verbose:    bool = True,
) -> List[WalkForwardResult]:
    """
    Run walk_forward_one_stock for each stock in stock_list.

    Two-phase execution to cut wall-clock time from ~40 min to <10 min:

    Phase 1 — Fetch (sequential, FUTU-safe):
        FUTU OpenD is not thread-safe.  Stocks missing from the DuckDB cache
        are fetched one-at-a-time here.  Already-cached stocks are skipped.

    Phase 2 — Compute (parallel, n_workers threads):
        Once all K-line data is on disk, walk_forward_one_stock reads only
        from DuckDB (pure Python/pandas, no FUTU calls) and is safely
        parallelisable.  n_workers > 1 applies only in this phase.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    if verbose:
        print("=" * 70)
        print("  守株待兔 — Walk-Forward Grid Search (Option 3)")
        print("=" * 70)
        print(f"  W grid         : {W_CANDIDATES} minutes")
        print(f"  Shock trigger  : −{THRESHOLD_PCT*100:.2f}% rolling drop in W bars")
        print(f"  Entry alpha    : +{ENTRY_ALPHA*100:.1f}% above shock low")
        print(f"  TTL            : {TTL_BARS} bars (cancel if unfilled)")
        print(f"  Stop           : shock_low − {STOP_BUFFER_PCT*100:.1f}%  [before TP]")
        print(f"  TP             : entry + {TP_R_MULTIPLE:.0f}R")
        print(f"  Time stop      : {TIME_STOP_BARS} bars (≈ 1 session)")
        print(f"  Train          : {WF_TRAIN_START} – {WF_TRAIN_END}")
        print(f"  Validate       : {WF_VALIDATE_START} – {WF_VALIDATE_END}")
        print(f"  Test           : {WF_TEST_START} – {WF_TEST_END}")
        print(f"  Bootstrap      : {BOOTSTRAP_N} resamples, block={BOOTSTRAP_BLOCK} trades")
        print(f"  DSR trials     : {DSR_N_TRIALS}  (4-way W search penalty)")
        print(f"  Compute workers: {n_workers}")
        print("-" * 70)

    # ── Phase 1: sequential fetch for any stock not yet in DuckDB cache ───────
    uncached = [s for s in stock_list
                if not _is_stock_cached(s, WF_TRAIN_START, WF_TEST_END)]
    if uncached:
        if verbose:
            print(f"\n  [Phase 1/2] Fetching {len(uncached)} uncached stock(s) from FUTU "
                  f"(sequential — API not thread-safe)…")
        for i, stock in enumerate(uncached, 1):
            if verbose:
                print(f"    [{i}/{len(uncached)}] {stock} …", end="", flush=True)
            t0 = time.time()
            fetch_intraday_klines(stock, WF_TRAIN_START, WF_TEST_END)
            if verbose:
                print(f"  done ({time.time()-t0:.0f}s)")
    elif verbose:
        print(f"\n  [Phase 1/2] All {len(stock_list)} stock(s) found in DuckDB cache — "
              f"skipping FUTU fetch.")

    # ── Phase 2: parallel compute (all data now in DuckDB) ───────────────────
    if verbose:
        print(f"\n  [Phase 2/2] Running walk-forward compute "
              f"({n_workers} worker{'s' if n_workers > 1 else ''}) …")

    results: List[WalkForwardResult] = []
    print_lock = threading.Lock()

    def _run_one(stock: str) -> Optional[WalkForwardResult]:
        t0 = time.time()
        # suppress per-bar verbose inside worker; print one summary line below
        result = walk_forward_one_stock(stock, W_CANDIDATES, verbose=False)
        elapsed = time.time() - t0
        verdict = "PASS" if (result is not None and result.passed) else "fail"
        with print_lock:
            if result is not None:
                print(f"    {stock:12}  W={result.best_W:>2}m  "
                      f"test_ev={result.test_ev:+.3f}%  "
                      f"DSR={result.dsr:.3f}  [{verdict}]  ({elapsed:.0f}s)")
            else:
                print(f"    {stock:12}  no trades  ({elapsed:.0f}s)")
        return result

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers,
                                thread_name_prefix="wf_compute") as pool:
            futs = {pool.submit(_run_one, s): s for s in stock_list}
            for fut in as_completed(futs):
                r = fut.result()
                if r is not None:
                    results.append(r)
    else:
        for stock in stock_list:
            r = _run_one(stock)
            if r is not None:
                results.append(r)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Results printer
# ─────────────────────────────────────────────────────────────────────────────

def print_walk_forward_results(results: List[WalkForwardResult]) -> None:
    SEP = "=" * 88
    n_pass = sum(1 for r in results if r.passed)

    print()
    print(SEP)
    print("  WALK-FORWARD RESULTS — Intraday Fat Finger (Option 3)")
    print(
        f"  Shock: −{THRESHOLD_PCT*100:.2f}%  |  "
        f"TP: {TP_R_MULTIPLE:.0f}R  |  "
        f"Stop: −{STOP_BUFFER_PCT*100:.1f}%  |  "
        f"W grid: {W_CANDIDATES} min"
    )
    print(SEP)

    header = (
        f"  {'Stock':12}  {'W':>3}  "
        f"{'Train CI↓':>10}  {'Val EV':>7}  {'Test EV':>8}  "
        f"{'Sharpe':>7}  {'DSR':>6}  {'N':>5}  "
        f"{'CI low':>7}  {'Real/yr':>7}  {'Real%':>6}  {'Result':>6}"
    )
    print(f"\n{header}")
    print("  " + "-" * 98)

    for r in sorted(results, key=lambda x: -x.test_ev):
        verdict = "PASS" if r.passed else "fail"
        print(
            f"  {r.stock:12}  {r.best_W:>3}m  "
            f"{r.train_ev:>+9.3f}%  {r.validate_ev:>+6.3f}%  "
            f"{r.test_ev:>+7.3f}%  {r.test_sharpe:>7.3f}  "
            f"{r.dsr:>6.3f}  {r.n_test_trades:>5}  "
            f"{r.bootstrap.ci_low:>+6.3f}%  "
            f"{r.real_hits_per_year:>6.1f}  "
            f"{r.real_hit_fraction*100:>5.0f}%  "
            f"{verdict:>6}"
        )

    print()
    print(f"  Stocks passing all 4 acceptance criteria: {n_pass} / {len(results)}")
    print()
    print("  Acceptance criteria (Section 9 of spec):")
    print(f"    1. Bootstrap 95% CI lower bound > 0 on test set ({WF_TEST_START[:4]}–{WF_TEST_END[:4]})")
    print(f"    2. ≥ {MIN_WF_TEST_TRADES} test-period trades")
    print(f"    3. Validate-period mean EV > 0  ({WF_VALIDATE_START[:4]}–{WF_VALIDATE_END[:4]})")
    print(f"    4. DSR ≥ 0.95  (penalises {DSR_N_TRIALS}-way W search)")
    print(f"  Real/yr  = genuine fat fingers per year on test period "
          f"(recovery ≥{RECOVERY_PCT*100:.0f}% within {RECOVERY_BARS} bars)")
    print(f"  Real%    = real_hits / total_shocks on test period")
    print()

    # Per-stock trade log (top 3 passing stocks)
    passing = [r for r in results if r.passed]
    if passing:
        print(f"  Best W selections for passing stocks:")
        for r in passing[:3]:
            print(
                f"    {r.stock}: W={r.best_W}min  test_ev={r.test_ev:+.3f}%  "
                f"DSR={r.dsr:.3f}  real_hits/yr={r.real_hits_per_year:.1f}"
            )
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Candidate screener — filter stocks with genuine fat-finger activity
# ─────────────────────────────────────────────────────────────────────────────

def screen_real_fat_finger_candidates(
    stock_list:        List[str],
    lookback_start:    str,
    lookback_end:      str,
    W:                 int   = 5,
    min_hits_per_year: float = MIN_REAL_HITS_PER_YEAR,
    recovery_bars:     int   = RECOVERY_BARS,
    recovery_pct:      float = RECOVERY_PCT,
    n_workers:         int   = 1,
    verbose:           bool  = True,
) -> List[dict]:
    """
    Screen a candidate list and return only stocks with genuine fat-finger
    events (price recovers ≥ recovery_pct of the drop within recovery_bars
    1-min bars) at a rate ≥ min_hits_per_year.

    Two-phase execution (same pattern as run_walk_forward):
        Phase 1 — sequential FUTU fetch for uncached stocks.
        Phase 2 — parallel compute of annual hit rates.

    Returns list of qualifying dicts sorted by hits_per_year descending:
        stock, total_shocks, real_hits, years_covered, hits_per_year, shock_dates

    Stocks with hits_per_year < min_hits_per_year are excluded.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    if verbose:
        print("=" * 70)
        print("  守株待兔 — Real Fat-Finger Candidate Screen")
        print("=" * 70)
        print(f"  Lookback       : {lookback_start} → {lookback_end}")
        print(f"  Detection W    : {W} min  (shock ≥ −{THRESHOLD_PCT*100:.2f}%)")
        print(f"  Recovery filter: ≥{recovery_pct*100:.0f}% of drop within {recovery_bars} bars")
        print(f"  Min hits/yr    : {min_hits_per_year:.1f}")
        print(f"  Candidates     : {len(stock_list)}")
        print("-" * 70)

    # ── Phase 1: sequential fetch for any stock not yet in DuckDB cache ───────
    uncached = [s for s in stock_list
                if not _is_stock_cached(s, lookback_start, lookback_end)]
    if uncached:
        if verbose:
            print(f"\n  [Phase 1/2] Fetching {len(uncached)} uncached stock(s) from FUTU …")
        for idx, stock in enumerate(uncached, 1):
            if verbose:
                print(f"    [{idx}/{len(uncached)}] {stock} …", end="", flush=True)
            t0 = time.time()
            fetch_intraday_klines(stock, lookback_start, lookback_end)
            if verbose:
                print(f"  done ({time.time()-t0:.0f}s)")
    elif verbose:
        print(f"\n  [Phase 1/2] All {len(stock_list)} stock(s) in DuckDB cache.")

    # ── Phase 2: parallel compute ─────────────────────────────────────────────
    if verbose:
        print(f"\n  [Phase 2/2] Computing annual hit rates …")

    def _rate_one(stock: str) -> dict:
        df = fetch_intraday_klines(stock, lookback_start, lookback_end)
        return compute_annual_hit_rate(
            df, W, lookback_start, lookback_end,
            recovery_bars=recovery_bars,
            recovery_pct=recovery_pct,
            stock_code=stock,
        )

    import threading
    print_lock  = threading.Lock()
    all_results: List[dict] = []

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers,
                                thread_name_prefix="ff_screen") as pool:
            futs = {pool.submit(_rate_one, s): s for s in stock_list}
            for fut in as_completed(futs):
                r = fut.result()
                with print_lock:
                    if verbose:
                        marker = "✓" if r["hits_per_year"] >= min_hits_per_year else "✗"
                        print(
                            f"    {r['stock']:12}  shocks={r['total_shocks']:>4}  "
                            f"real={r['real_hits']:>3}  "
                            f"{r['hits_per_year']:>5.1f}/yr  {marker}"
                        )
                    all_results.append(r)
    else:
        for stock in stock_list:
            r = _rate_one(stock)
            if verbose:
                marker = "✓" if r["hits_per_year"] >= min_hits_per_year else "✗"
                print(
                    f"    {r['stock']:12}  shocks={r['total_shocks']:>4}  "
                    f"real={r['real_hits']:>3}  "
                    f"{r['hits_per_year']:>5.1f}/yr  {marker}"
                )
            all_results.append(r)

    # ── Filter and rank ───────────────────────────────────────────────────────
    qualified = [
        r for r in all_results if r["hits_per_year"] >= min_hits_per_year
    ]
    qualified.sort(key=lambda x: -x["hits_per_year"])

    if verbose:
        print()
        print(f"  Qualified stocks: {len(qualified)} / {len(stock_list)}")
        print()
        if qualified:
            hdr = f"  {'Stock':12}  {'Shocks':>7}  {'Real':>5}  {'Yrs':>5}  {'Real/yr':>7}"
            print(hdr)
            print("  " + "-" * 44)
            for r in qualified:
                print(
                    f"  {r['stock']:12}  {r['total_shocks']:>7}  {r['real_hits']:>5}  "
                    f"{r['years_covered']:>5.1f}  {r['hits_per_year']:>6.1f}/yr"
                )
        print()

    return qualified
