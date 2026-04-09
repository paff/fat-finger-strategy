"""
守株待兔策略 — Legacy Weekly Backtest (Part 2)
===============================================
** LEGACY MODULE — predates the current intraday design **

This module implements the original weekly K-line backtest: entry is triggered
when a week's low falls ≥ THRESHOLD_PCT below the previous week's close.
This is the design that the analysis spec (WAIT_BY_TREE_STUMP_A_RABBIT.md §3)
explicitly superseded with the intraday W-min rolling shock model.

It is retained for historical reference and universe pre-screening only.
The canonical strategy is now implemented in walk_forward.py and
hit_rate_screener.py using 1-min bars and W ∈ {1, 3, 5, 10} min windows.

Parallelism model (two-phase):
    Phase 1 — Fetch   : ThreadPoolExecutor (I/O bound, FUTU API calls)
                         Rate-limited to ≤8 requests/30 s to respect FUTU limits.
    Phase 2 — Compute : ThreadPoolExecutor (CPU bound, pure Python/pandas)
                         Up to cpu_count workers, no rate limit needed.

Part 1 (live watchlist builder) is in screener.py.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Optional

try:
    import duckdb
    _DUCKDB = True
except ImportError:
    _DUCKDB = False

import pandas as pd

from .config import (
    FUTU_HOST, FUTU_PORT, FUTU_RSA_FILE,
    THRESHOLD_PCT, STOP_LOSS_PCT, WIN_TARGET_PCT, ROUND_TRIP_COST,
    BACKTEST_STOCKS, BACKTEST_START, BACKTEST_END,
    HIST_START, HIST_END,
    UNIVERSE_MAX_STOCKS, UNIVERSE_MIN_HITS,
    UNIVERSE_MIN_PRICE, UNIVERSE_MIN_MKT_CAP,
    KLINE_CACHE_DB,
)
from .models import TradeResult, BacktestSummary
from .screener import sample_walkforward_universe
from .walk_forward import run_walk_forward, print_walk_forward_results

# ── FUTU import with graceful fallback ────────────────────────────────────────
try:
    from futu import (
        OpenQuoteContext,
        Market, KLType, AuType,
        SimpleFilter,
        StockField, SortDir,
        RET_OK, SysConfig,
    )
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Logger setup
# ─────────────────────────────────────────────────────────────────────────────

# Module-level logger (handlers attached lazily in _setup_logger / main)
logger = logging.getLogger("fat_finger")


def _setup_logger() -> logging.Logger:
    """
    Attach a FileHandler + StreamHandler to the 'fat_finger' logger.

    Log file: logs/fat_fingers.<YYYYMMDD_HHMMSS>.log
    The logs/ directory is created if it does not exist.
    Safe to call multiple times — subsequent calls are no-ops.
    """
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(logging.DEBUG)

    os.makedirs("logs", exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = f"logs/fat_fingers.{ts}.log"

    file_fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(file_fmt)

    console_fmt = logging.Formatter("%(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(console_fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info("Log file: %s", log_path)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# DuckDB cache — weekly K-lines
# ─────────────────────────────────────────────────────────────────────────────

_WEEKLY_KLINES_DDL = """
CREATE TABLE IF NOT EXISTS weekly_klines (
    stock_code  VARCHAR NOT NULL,
    time_key    VARCHAR NOT NULL,
    open        DOUBLE,
    high        DOUBLE,
    low         DOUBLE,
    close       DOUBLE,
    last_close  DOUBLE,
    volume      DOUBLE,
    turnover    DOUBLE,
    change_rate DOUBLE,
    PRIMARY KEY (stock_code, time_key)
)
"""


def _weekly_conn(read_only: bool = False) -> "duckdb.DuckDBPyConnection":
    """Open (and initialise) the shared DuckDB file for weekly K-lines."""
    os.makedirs(os.path.dirname(KLINE_CACHE_DB), exist_ok=True)
    con = duckdb.connect(KLINE_CACHE_DB, read_only=read_only)
    if not read_only:
        con.execute(_WEEKLY_KLINES_DDL)
    return con


def _is_weekly_cached(stock_code: str) -> bool:
    """Return True if the DB already has weekly rows for this stock."""
    if not _DUCKDB or not os.path.exists(KLINE_CACHE_DB):
        return False
    try:
        con = _weekly_conn(read_only=True)
        n = con.execute(
            "SELECT COUNT(*) FROM weekly_klines WHERE stock_code = ?", [stock_code]
        ).fetchone()[0]
        con.close()
        return n > 0
    except Exception:
        return False


def _load_weekly_klines(stock_code: str) -> pd.DataFrame:
    """Load cached weekly K-lines for stock_code, ordered by time_key."""
    con = _weekly_conn(read_only=True)
    try:
        df = con.execute(
            "SELECT time_key, open, high, low, close, last_close, volume, turnover, change_rate "
            "FROM weekly_klines WHERE stock_code = ? ORDER BY time_key",
            [stock_code],
        ).df()
        return df
    finally:
        con.close()


def _save_weekly_klines(stock_code: str, df: pd.DataFrame) -> None:
    """Upsert a weekly K-line DataFrame into the cache (ignores duplicate keys)."""
    if df.empty:
        return
    df_cache = df.copy()
    df_cache.insert(0, "stock_code", stock_code)
    con = _weekly_conn()
    try:
        con.register("_wk_staging", df_cache)
        con.execute(
            "INSERT OR IGNORE INTO weekly_klines "
            "SELECT stock_code, time_key, open, high, low, close, "
            "       last_close, volume, turnover, change_rate "
            "FROM _wk_staging"
        )
        con.unregister("_wk_staging")
    finally:
        con.close()


# ─────────────────────────────────────────────────────────────────────────────
# Rate limiter — FUTU quote API: max ~10 req/30 s per context
# ─────────────────────────────────────────────────────────────────────────────

class _RateLimiter:
    """
    Thread-safe sliding-window rate limiter (token bucket variant).

    Allows at most `max_calls` calls within any `period`-second window.
    Sleeps the calling thread if the budget is exhausted; releases the lock
    before sleeping so other threads can check their status concurrently.
    """

    def __init__(self, max_calls: int, period: float) -> None:
        self._max_calls  = max_calls
        self._period     = period
        self._lock       = threading.Lock()
        self._timestamps: List[float] = []

    def acquire(self) -> None:
        """Block until a request token is available."""
        while True:
            with self._lock:
                now = time.monotonic()
                # Evict timestamps outside the current window
                self._timestamps = [
                    t for t in self._timestamps if now - t < self._period
                ]
                if len(self._timestamps) < self._max_calls:
                    self._timestamps.append(now)
                    return
                # Wait until the oldest token expires (+50 ms buffer)
                wait = self._period - (now - self._timestamps[0]) + 0.05
            time.sleep(max(0.05, wait))   # sleep *outside* the lock


# Module-level limiter: 8 calls / 30 s (leaves headroom vs FUTU's 10/30 s cap)
_futu_limiter = _RateLimiter(max_calls=8, period=30.0)


# ─────────────────────────────────────────────────────────────────────────────
# K-line fetch
# ─────────────────────────────────────────────────────────────────────────────

def fetch_weekly_klines(stock_code: str, start: str, end: str) -> pd.DataFrame:
    """
    Pull weekly K-line data for a single stock via FUTU.
    Returns DataFrame with columns: time_key, open, high, low, close,
    last_close, volume, turnover, change_rate.
    """
    if not FUTU_AVAILABLE:
        return pd.DataFrame()

    quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
    try:
        all_data = []
        page_key = None

        while True:
            ret, data, page_key = quote_ctx.request_history_kline(
                code         = stock_code,
                start        = start,
                end          = end,
                ktype        = KLType.K_WEEK,
                autype       = AuType.QFQ,
                max_count    = 1000,
                page_req_key = page_key,
            )
            if ret != RET_OK:
                logger.error("  Error fetching %s: %s", stock_code, data)
                break

            all_data.append(data)
            if page_key is None:
                break

        if not all_data:
            return pd.DataFrame()

        df = pd.concat(all_data, ignore_index=True)
        return df[["time_key", "open", "high", "low", "close",
                   "last_close", "volume", "turnover", "change_rate"]]

    finally:
        quote_ctx.close()


def _rate_limited_fetch(code: str, start: str, end: str) -> tuple[str, pd.DataFrame]:
    """Rate-limited wrapper around fetch_weekly_klines for use in thread pools."""
    _futu_limiter.acquire()
    return code, fetch_weekly_klines(code, start, end)


# ─────────────────────────────────────────────────────────────────────────────
# Single-stock backtest
# ─────────────────────────────────────────────────────────────────────────────

def backtest_one_stock(
    stock_code: str,
    df: pd.DataFrame,
    threshold: float = THRESHOLD_PCT,
    stop_loss: float = STOP_LOSS_PCT,
) -> BacktestSummary:
    """
    Simulate the weekly +4.37% / -1% fat finger strategy on historical weekly K-lines.

    Logic per week:
      - Entry condition: weekly low ≤ prev_close × (1 - threshold)
      - Win:  weekly close > entry price → exit at take_profit or close
      - Loss: weekly close ≤ entry price → exit at stop-loss
      - No fill: low never reached entry → no trade this week
    """
    if df.empty or len(df) < 2:
        return BacktestSummary(stock=stock_code, n_weeks=0, n_hits=0,
                               n_wins=0, n_losses=0, hit_rate=0, win_rate=0,
                               avg_win=0, avg_loss=0, expected_value=0,
                               cagr=0, max_drawdown=0, max_dd_duration_days=0)

    trades    : List[TradeResult] = []
    equity    = [1.0]
    eq_dates  = [df.iloc[0]["time_key"][:10]]   # date aligned with each equity value
    n_hits = n_wins = n_losses = 0

    for i in range(1, len(df)):
        row      = df.iloc[i]
        prev     = df.iloc[i - 1]
        week_str = row["time_key"][:10]

        prev_close   = prev["close"]
        entry_price  = prev_close * (1.0 - threshold)
        weekly_low   = row["low"]
        weekly_high  = row["high"]
        weekly_close = row["close"]

        if weekly_low > entry_price:
            equity.append(equity[-1])
            eq_dates.append(week_str)
            continue

        n_hits += 1
        take_profit = entry_price * (1.0 + WIN_TARGET_PCT)

        if weekly_close > entry_price:
            n_wins  += 1
            exit_px  = min(take_profit, weekly_close) if weekly_high >= take_profit \
                       else weekly_close
            gross    = (exit_px - entry_price) / entry_price
            outcome  = "win"
        else:
            n_losses += 1
            exit_px  = entry_price * (1.0 - stop_loss)
            gross    = (exit_px - entry_price) / entry_price
            outcome  = "loss"

        net = gross - ROUND_TRIP_COST
        equity.append(equity[-1] * (1.0 + net))
        eq_dates.append(week_str)

        trades.append(TradeResult(
            stock      = stock_code,
            week_start = week_str,
            entry      = round(entry_price, 4),
            exit_price = round(exit_px, 4),
            outcome    = outcome,
            gross_ret  = round(gross * 100, 3),
            net_ret    = round(net * 100, 3),
        ))

    n_weeks  = len(df) - 1
    hit_rate = n_hits / n_weeks if n_weeks > 0 else 0
    win_rate = n_wins / n_hits  if n_hits  > 0 else 0

    win_rets  = [t.net_ret for t in trades if t.outcome == "win"]
    loss_rets = [t.net_ret for t in trades if t.outcome == "loss"]
    avg_win   = sum(win_rets)  / len(win_rets)  if win_rets  else 0
    avg_loss  = sum(loss_rets) / len(loss_rets) if loss_rets else 0

    ev_per_trade = (win_rate * avg_win + (1 - win_rate) * avg_loss)
    ev_per_week  = hit_rate * ev_per_trade

    years        = n_weeks / 52.0
    final_equity = equity[-1]
    cagr         = (final_equity ** (1.0 / years) - 1.0) * 100 if years > 0 else 0

    peak        = equity[0]
    peak_date   = eq_dates[0]
    max_dd      = 0.0
    max_dd_days = 0
    for v, d in zip(equity, eq_dates):
        if v >= peak:
            peak      = v
            peak_date = d
        else:
            dd = (peak - v) / peak
            if dd > max_dd:
                max_dd = dd
            duration = (datetime.strptime(d, "%Y-%m-%d")
                        - datetime.strptime(peak_date, "%Y-%m-%d")).days
            if duration > max_dd_days:
                max_dd_days = duration

    return BacktestSummary(
        stock                = stock_code,
        n_weeks              = n_weeks,
        n_hits               = n_hits,
        n_wins               = n_wins,
        n_losses             = n_losses,
        hit_rate             = hit_rate,
        win_rate             = win_rate,
        avg_win              = avg_win,
        avg_loss             = avg_loss,
        expected_value       = ev_per_week,
        cagr                 = cagr,
        max_drawdown         = max_dd * 100,
        max_dd_duration_days = max_dd_days,
        trades               = trades,
    )


def _summary_to_row(s: BacktestSummary) -> dict:
    """Convert a BacktestSummary to a CSV-friendly dict."""
    return {
        "stock_code"            : s.stock,
        "n_weeks"               : s.n_weeks,
        "n_hits"                : s.n_hits,
        "n_wins"                : s.n_wins,
        "n_losses"              : s.n_losses,
        "hit_rate"              : round(s.hit_rate, 4),
        "win_rate"              : round(s.win_rate, 4),
        "avg_win_pct"           : round(s.avg_win, 3),
        "avg_loss_pct"          : round(s.avg_loss, 3),
        "ev_per_week_pct"       : round(s.expected_value, 4),
        "cagr_pct"              : round(s.cagr, 2),
        "max_drawdown_pct"      : round(s.max_drawdown, 2),
        "max_dd_duration_days"  : s.max_dd_duration_days,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Results printer
# ─────────────────────────────────────────────────────────────────────────────

def print_backtest_results(summaries: List[BacktestSummary]) -> None:
    SEP = "=" * 80
    logger.info("")
    logger.info(SEP)
    logger.info(
        "  BACKTEST RESULTS — Weekly Fat Finger Strategy  "
        "(threshold −%.2f%%  stop −%.0f%%)",
        THRESHOLD_PCT * 100, STOP_LOSS_PCT * 100,
    )
    logger.info("  Period: %s → %s", BACKTEST_START, BACKTEST_END)
    logger.info(
        "  Threshold: -%.2f%% below prev_close  |  Stop: -%.0f%%  |  "
        "Target: +%.0f%%  |  Round-trip: %.2f%%",
        THRESHOLD_PCT * 100, STOP_LOSS_PCT * 100,
        WIN_TARGET_PCT * 100, ROUND_TRIP_COST * 100,
    )
    logger.info(SEP)

    logger.info(
        "\n  %-12s  %6s  %5s  %5s  %8s  %8s  %8s  %8s  %8s  %8s  %8s",
        "Stock", "Weeks", "Hits", "Wins",
        "HitRate", "WinRate", "AvgWin", "AvgLoss", "EV/wk", "CAGR", "MaxDD",
    )
    logger.info("  " + "-" * 75)

    for s in summaries:
        logger.info(
            "  %-12s  %6d  %5d  %5d  %7.1f%%  %7.1f%%  %+7.2f%%  %+7.2f%%  "
            "%+7.3f%%  %+7.2f%%  %7.1f%%",
            s.stock, s.n_weeks, s.n_hits, s.n_wins,
            s.hit_rate * 100, s.win_rate * 100,
            s.avg_win, s.avg_loss,
            s.expected_value, s.cagr, s.max_drawdown,
        )

    logger.info("")
    logger.info("  STRATEGY VIABILITY CHECK")
    logger.info("  " + "-" * 45)
    logger.info(
        "  Break-even win rate ≈ 24%%  "
        "(accounting for +%.0f%% target, -%.0f%% stop, %.2f%% costs)",
        WIN_TARGET_PCT * 100, STOP_LOSS_PCT * 100, ROUND_TRIP_COST * 100,
    )
    logger.info("")

    for s in summaries:
        if s.n_hits == 0:
            verdict = "No fills — threshold too tight or period too short"
        elif s.win_rate > 0.50:
            verdict = "Strong edge — win rate well above break-even"
        elif s.win_rate > 0.24:
            verdict = "Viable — win rate above break-even"
        else:
            verdict = "Not viable — win rate below break-even"
        logger.info("  %s  WinRate=%.0f%%  %s", s.stock, s.win_rate * 100, verdict)

    logger.info("")

    if summaries and summaries[0].trades:
        s = summaries[0]
        logger.info("\n  TRADE LOG — %s (most recent 20 trades)", s.stock)
        logger.info(
            "  %-12s  %8s  %8s  %7s  %9s  %8s",
            "Week", "Entry", "Exit", "Outcome", "GrossRet", "NetRet",
        )
        logger.info("  " + "-" * 60)
        for t in s.trades[-20:]:
            logger.info(
                "  %-12s  %8.3f  %8.3f  %7s  %+8.2f%%  %+7.2f%%",
                t.week_start, t.entry, t.exit_price,
                t.outcome, t.gross_ret, t.net_ret,
            )
    logger.info("")


# ─────────────────────────────────────────────────────────────────────────────
# Broad HK universe builder
# ─────────────────────────────────────────────────────────────────────────────

def get_broad_hk_universe(
    max_stocks: int = UNIVERSE_MAX_STOCKS,
    verbose: bool = True,
) -> List[str]:
    """
    Return a broad list of HK Main Board stock codes for historical screening.
    Uses relaxed filters vs build_fat_finger_watchlist.
    """
    if not FUTU_AVAILABLE:
        logger.info("Demo mode: returning default backtest stocks.")
        return BACKTEST_STOCKS

    quote_ctx = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
    try:
        price_filter = SimpleFilter()
        price_filter.stock_field  = StockField.CUR_PRICE
        price_filter.filter_min   = UNIVERSE_MIN_PRICE
        price_filter.is_no_filter = False

        mktcap_filter = SimpleFilter()
        mktcap_filter.stock_field  = StockField.FLOAT_MARKET_VAL
        mktcap_filter.filter_min   = UNIVERSE_MIN_MKT_CAP
        mktcap_filter.is_no_filter = False
        mktcap_filter.sort         = SortDir.DESCEND

        filter_list = [price_filter, mktcap_filter]
        codes       = []
        n_begin     = 0
        last_page   = False

        if verbose:
            logger.info(
                "  Fetching HK Main Board universe "
                "(mktcap ≥ HKD %.0fbn, price ≥ HKD %.0f) ...",
                UNIVERSE_MIN_MKT_CAP / 1e9, UNIVERSE_MIN_PRICE,
            )

        while not last_page and len(codes) < max_stocks:
            ret, result = quote_ctx.get_stock_filter(
                market      = Market.HK,
                filter_list = filter_list,
                plate_code  = "HK.Motherboard",
                begin       = n_begin,
                num         = min(200, max_stocks - len(codes)),
            )
            if ret != RET_OK:
                logger.error("  Error fetching universe page: %s", result)
                break

            last_page, all_count, stock_list = result

            if n_begin == 0 and verbose:
                logger.info(
                    "  Exchange reports %d stocks; capping at %d for rate-limit safety.",
                    all_count, max_stocks,
                )

            for item in stock_list:
                codes.append(item.stock_code)

            n_begin += len(stock_list)
            if not last_page:
                time.sleep(3)

        if verbose:
            logger.info("  Universe size: %d stocks\n", len(codes))
        return codes

    finally:
        quote_ctx.close()


# ─────────────────────────────────────────────────────────────────────────────
# Parallel historical backtest
# ─────────────────────────────────────────────────────────────────────────────

def build_historical_watchlist(
    top_n: int             = 200,
    hist_start: str        = HIST_START,
    hist_end: str          = HIST_END,
    min_hits: int          = UNIVERSE_MIN_HITS,
    save_intermediate: bool = True,
    verbose: bool          = True,
    n_fetch_workers: int   = 3,
    n_compute_workers: Optional[int] = None,
) -> pd.DataFrame:
    """
    Screen the full HK market using 10 years of weekly K-line backtests.

    Incremental mode
    ----------------
    If ``fat_finger_historical_all.csv`` already exists, stocks already present
    in that file are skipped entirely — no K-line fetch, no backtest compute.
    Only stocks not yet in the CSV are processed.  Re-runs after a partial or
    interrupted execution complete in a fraction of the original time.

    Parallelism
    -----------
    Phase 1 — Fetch  : ``n_fetch_workers`` threads hit FUTU concurrently,
                       rate-limited to ≤8 req/30 s.  Default 3 workers gives
                       ~3× speedup over sequential (10 min → ~3 min for 600 stocks).
    Phase 2 — Compute: ``n_compute_workers`` threads run backtest_one_stock
                       in parallel.  Defaults to cpu_count − 1.

    Returns top_n candidates ranked by win_rate × CAGR.
    """
    if n_compute_workers is None:
        n_compute_workers = max(1, (os.cpu_count() or 4) - 1)

    if verbose:
        logger.info("=" * 70)
        logger.info("  守株待兔 Historical Watchlist — HK Market 10-Year Backtest")
        logger.info("=" * 70)
        logger.info("  Period   : %s → %s", hist_start, hist_end)
        logger.info("  Strategy : limit buy at -4.37%% | stop -1%% | target +4.7%%")
        logger.info("  Min fills: %d trades required for reliable win rate", min_hits)
        logger.info("  Universe : HK Main Board (mktcap ≥ HKD 1bn)")
        logger.info("  Output   : top %d candidates ranked by win rate", top_n)
        logger.info("  Workers  : %d fetch  |  %d compute", n_fetch_workers, n_compute_workers)
        logger.info("-" * 70)

    # ── Phase 0: Build universe ───────────────────────────────────────────────
    universe = get_broad_hk_universe(verbose=verbose)
    if not universe:
        logger.warning("  Empty universe — aborting.")
        return pd.DataFrame()

    total = len(universe)
    checkpoint_path = "data/historical/csv/fat_finger_historical_all.csv"

    # ── Load existing CSV results — skip already-computed stocks ──────────────
    existing_rows: List[dict] = []
    already_done: set = set()
    if os.path.exists(checkpoint_path):
        try:
            df_prev = pd.read_csv(checkpoint_path)
            if "stock_code" in df_prev.columns and not df_prev.empty:
                existing_rows = df_prev.to_dict("records")
                already_done  = set(df_prev["stock_code"].tolist())
        except Exception as exc:
            logger.warning("  Could not load checkpoint CSV (%s) — recomputing all.", exc)

    new_universe = [c for c in universe if c not in already_done]
    n_skip       = total - len(new_universe)
    if verbose and n_skip:
        logger.info(
            "  Incremental: %d/%d stocks already in CSV — skipping fetch + compute.",
            n_skip, total,
        )

    # ── Phase 1: Load from DuckDB cache or fetch from FUTU ───────────────────
    cached_codes   = [c for c in new_universe if _DUCKDB and _is_weekly_cached(c)]
    uncached_codes = [c for c in new_universe if c not in set(cached_codes)]
    n_cached       = len(cached_codes)

    if verbose:
        logger.info(
            "\n  [Phase 1/2] K-line data: %d cached in DuckDB, %d to fetch from FUTU "
            "(%d workers, rate-limited) ...",
            n_cached, len(uncached_codes), n_fetch_workers,
        )

    kline_cache: Dict[str, pd.DataFrame] = {}
    fetch_errors: List[str] = []

    # Load cached stocks directly from DuckDB (no FUTU calls, no quota used)
    for code in cached_codes:
        try:
            kline_cache[code] = _load_weekly_klines(code)
        except Exception as exc:
            logger.warning("  Cache load failed for %s: %s — will re-fetch", code, exc)
            uncached_codes.append(code)

    # Fetch uncached stocks from FUTU in parallel
    fetch_done = n_skip + n_cached   # progress counter includes already-skipped stocks
    if uncached_codes:
        with ThreadPoolExecutor(max_workers=n_fetch_workers,
                                thread_name_prefix="ff_fetch") as pool:
            futures = {
                pool.submit(_rate_limited_fetch, code, hist_start, hist_end): code
                for code in uncached_codes
            }
            for fut in as_completed(futures):
                code = futures[fut]
                fetch_done += 1
                try:
                    _, df = fut.result()
                    kline_cache[code] = df
                    if not df.empty and _DUCKDB:
                        _save_weekly_klines(code, df)
                    status = f"{len(df)}w (saved to DuckDB)" if not df.empty else "no data"
                except Exception as exc:
                    kline_cache[code] = pd.DataFrame()
                    fetch_errors.append(code)
                    status = f"error: {exc}"
                if verbose:
                    logger.info("  [%3d/%d] %s  %s", fetch_done, total, code, status)

    n_fetched = sum(1 for df in kline_cache.values() if not df.empty)
    if verbose:
        logger.info(
            "\n  Fetch complete: %d new stocks have data  (%d from DuckDB, %d errors)\n",
            n_fetched, n_cached, len(fetch_errors),
        )

    # ── Phase 2: Compute metrics in parallel ──────────────────────────────────
    compute_items = [(code, df) for code, df in kline_cache.items()
                     if not df.empty]
    n_compute = len(compute_items)

    if verbose:
        logger.info(
            "  [Phase 2/2] Computing strategy metrics for %d new stocks "
            "(%d workers) ...",
            n_compute, n_compute_workers,
        )

    rows: List[dict] = list(existing_rows)   # seed with previously-computed results
    compute_done = 0
    print_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=n_compute_workers,
                            thread_name_prefix="ff_compute") as pool:
        futures = {
            pool.submit(backtest_one_stock, code, df): code
            for code, df in compute_items
        }
        for fut in as_completed(futures):
            code = futures[fut]
            compute_done += 1
            try:
                s = fut.result()
                row = _summary_to_row(s)
                with print_lock:
                    rows.append(row)
                    if verbose:
                        logger.info(
                            "  [%3d/%d] %-12s  %dw  hits=%4d  win=%5.1f%%  CAGR=%+6.1f%%",
                            compute_done, n_compute, code,
                            s.n_weeks, s.n_hits, s.win_rate * 100, s.cagr,
                        )
                    # Checkpoint every 50 newly computed stocks
                    if save_intermediate and compute_done % 50 == 0:
                        pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
                        if verbose:
                            logger.info("  ── checkpoint saved (%d stocks total) ──", len(rows))
            except Exception as exc:
                if verbose:
                    logger.error("  [%3d/%d] %s  error: %s", compute_done, n_compute, code, exc)

    if not rows:
        logger.warning("  No backtest results — check FUTU connection.")
        return pd.DataFrame()

    # ── Phase 3: Filter and rank ──────────────────────────────────────────────
    df_all = pd.DataFrame(rows)
    df_all = df_all[df_all["n_hits"] >= min_hits].copy()
    df_all["score"] = df_all["win_rate"] * df_all["cagr_pct"]
    df_all = df_all.sort_values("score", ascending=False).reset_index(drop=True)

    if save_intermediate:
        df_all.to_csv(checkpoint_path, index=False)
        if verbose:
            logger.info("\n  Full results saved → %s", checkpoint_path)

    df_top   = df_all.head(top_n).copy()
    top_path = f"data/historical/csv/fat_finger_historical_top{top_n}.csv"
    if df_top.empty:
        logger.warning(
            "  [WARN] Top-%d result is empty — NOT overwriting %s to avoid data loss.",
            top_n, top_path,
        )
    else:
        df_top.to_csv(top_path, index=False)

    if verbose:
        logger.info("")
        logger.info("=" * 70)
        logger.info(
            "  TOP %d CANDIDATES — ranked by win_rate × CAGR",
            min(top_n, len(df_top)),
        )
        logger.info(
            "  (out of %d stocks with ≥ %d historical fills)",
            len(df_all), min_hits,
        )
        logger.info("=" * 70)
        logger.info(
            "  %3s  %-12s  %5s  %8s  %8s  %8s  %8s  %7s  %7s",
            "#", "Code", "Hits", "WinRate", "AvgWin", "AvgLoss", "EV/wk", "CAGR", "MaxDD",
        )
        logger.info("  " + "-" * 68)
        for rank, row in df_top.head(30).iterrows():
            logger.info(
                "  %3d  %-12s  %5d  %7.1f%%  %+7.2f%%  %+7.2f%%  %+7.3f%%  %+6.1f%%  %6.1f%%",
                rank + 1, row["stock_code"],
                row["n_hits"], row["win_rate"] * 100,
                row["avg_win_pct"], row["avg_loss_pct"],
                row["ev_per_week_pct"], row["cagr_pct"], row["max_drawdown_pct"],
            )
        if len(df_top) > 30:
            logger.info("  ... and %d more — see %s", len(df_top) - 30, top_path)
        logger.info("")
        logger.info("  Full top-%d list saved → %s", top_n, top_path)

    return df_top


# ─────────────────────────────────────────────────────────────────────────────
# Quick backtest (parallel fetch, sequential compute — for small lists)
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    stock_list: List[str]  = BACKTEST_STOCKS,
    n_fetch_workers: int   = 3,
) -> List[BacktestSummary]:
    """
    Fetch historical weekly data and run backtest for each stock.
    Fetching is parallelised; computation is sequential (small list).
    """
    logger.info(
        "\nFetching weekly K-lines for %d stocks (%d workers) ...",
        len(stock_list), n_fetch_workers,
    )
    logger.info("Period: %s → %s\n", BACKTEST_START, BACKTEST_END)

    # Parallel fetch
    kline_cache: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=n_fetch_workers,
                            thread_name_prefix="ff_fetch") as pool:
        futures = {
            pool.submit(_rate_limited_fetch, code, BACKTEST_START, BACKTEST_END): code
            for code in stock_list
        }
        for fut in as_completed(futures):
            code = futures[fut]
            try:
                _, df = fut.result()
                kline_cache[code] = df
                logger.info("  %s  fetched %d weeks", code, len(df))
            except Exception as exc:
                logger.error("  %s  fetch error: %s", code, exc)

    # Sequential compute (only 8 stocks by default)
    summaries = []
    for code in stock_list:
        df = kline_cache.get(code, pd.DataFrame())
        if df.empty:
            continue
        summary = backtest_one_stock(code, df)
        summaries.append(summary)
        logger.info(
            "  %s  %d weeks  |  %d hits  |  WinRate %.0f%%  |  CAGR %+.2f%%",
            code, summary.n_weeks, summary.n_hits,
            summary.win_rate * 100, summary.cagr,
        )

    return summaries


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    _setup_logger()

    logger.info("\n" + "=" * 60)
    logger.info("  守株待兔 Fat Finger Strategy — HK Market Tool")
    logger.info("=" * 60)
    logger.info("  FUTU OpenD target: %s:%s", FUTU_HOST, FUTU_PORT)
    logger.info("  (override via FUTU_HOST / FUTU_PORT env vars)\n")

    if not FUTU_AVAILABLE:
        logger.warning("  FUTU API not available. Install with: pip install futu-api")
        return

    if FUTU_RSA_FILE:
        if os.path.isfile(FUTU_RSA_FILE):
            SysConfig.enable_proto_encrypt(True)
            SysConfig.set_init_rsa_file(FUTU_RSA_FILE)
            logger.info("  RSA encryption: enabled  (%s)", FUTU_RSA_FILE)
        else:
            logger.error("  RSA key file not found: %s", FUTU_RSA_FILE)
            logger.error("    Check FUTU_RSA_KEY_FILE in .env.prod")
            return
    else:
        logger.info("  RSA encryption: disabled (FUTU_RSA_KEY_FILE not set)")

    logger.info("  Probing connection to FUTU OpenD...")
    try:
        probe = OpenQuoteContext(host=FUTU_HOST, port=FUTU_PORT)
        ret, state = probe.get_global_state()
        probe.close()
        if ret != RET_OK:
            logger.error("  Connected but get_global_state() failed: %s", state)
            return
        logger.info(
            "  OK  market=%s  server=%s",
            state.get("market_state", "?"), state.get("server_ver", "?"),
        )
    except Exception as e:
        logger.error("  Connection failed: %s", e)
        logger.error("  → Is FUTU OpenD running?  (expected at %s:%s)", FUTU_HOST, FUTU_PORT)
        return

    import argparse
    parser = argparse.ArgumentParser(
        description="守株待兔 Fat Finger Strategy — HK Market Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --historical   (default) Full 10-year backtest across HK market → top N by win rate
  --live         Current-week amplitude screen → top candidates right now
  --backtest     Quick backtest on 10 random HK stocks passing filter conditions (weekly bars)
  --walkforward  Intraday walk-forward: grid search W∈{1,3,5,10}min, DSR + bootstrap CI
        """,
    )
    parser.add_argument("--historical",       action="store_true", default=True)
    parser.add_argument("--live",             action="store_true")
    parser.add_argument("--backtest",         action="store_true")
    parser.add_argument("--walkforward",      action="store_true",
                        help="Intraday walk-forward grid search: "
                             "optimise W∈{1,3,5,10}min on train 2016-2021, "
                             "validate 2022-2023, test 2024-2025 with DSR")
    parser.add_argument("--from-top",         type=int, default=None, metavar="N",
                        help="Walk-forward universe: take top N stocks from the "
                             "historical screener CSV (fat_finger_historical_top*.csv). "
                             "Run --historical first to generate it. "
                             "Overrides the default random sampling.")
    parser.add_argument("--top",              type=int, default=200)
    parser.add_argument("--start",            default=HIST_START)
    parser.add_argument("--end",              default=HIST_END)
    parser.add_argument("--min-hits",         type=int, default=UNIVERSE_MIN_HITS)
    parser.add_argument("--fetch-workers",    type=int, default=3,
                        help="Parallel FUTU fetch threads (default: 3)")
    parser.add_argument("--compute-workers",  type=int, default=None,
                        help="Parallel compute threads (default: cpu_count-1)")
    args = parser.parse_args()

    if args.live or args.backtest or args.walkforward:
        args.historical = False

    if args.historical:
        logger.info("\n[Mode: Historical 10-year screen → top %d by win rate]", args.top)
        build_historical_watchlist(
            top_n            = args.top,
            hist_start       = args.start,
            hist_end         = args.end,
            min_hits         = args.min_hits,
            n_fetch_workers  = args.fetch_workers,
            n_compute_workers= args.compute_workers,
            verbose          = True,
        )

    elif args.live:
        from .screener import build_fat_finger_watchlist
        logger.info("\n[Mode: Live current-week screen]")
        watchlist_df = build_fat_finger_watchlist(
            plate_code = "HK.Motherboard",
            max_stocks = 200,
            verbose    = True,
        )
        if not watchlist_df.empty:
            out_path = "strategies/mean_reversion/fat_finger/fat_finger_watchlist.csv"
            watchlist_df.to_csv(out_path, index=False)
            logger.info("  Watchlist saved → %s", out_path)

    elif args.walkforward:
        logger.info("\n[Mode: Walk-Forward Grid Search — intraday W optimisation]")

        if args.from_top is not None:
            # ── Pipeline mode: load pre-screened candidates from hit-rate screener ─
            _csv_path = "data/historical/csv/processed/hit_rate_screener_results.csv"
            import os as _os
            if _os.path.exists(_csv_path):
                _df_top  = pd.read_csv(_csv_path)
                stock_list = _df_top["stock_code"].head(args.from_top).tolist()
                logger.info("  Universe : top %d from %s", len(stock_list), _csv_path)
                logger.info("  (ranked by CAGR from 1-min hit rate screener)")
            else:
                logger.warning(
                    "  [WARN] --from-top requested but hit_rate_screener_results.csv not found.\n"
                    "         Run  python -m strategies.mean_reversion.fat_finger.hit_rate_screener\n"
                    "         first, then re-run with --walkforward --from-top %d.\n"
                    "         Falling back to random sampling.",
                    args.from_top,
                )
                stock_list = sample_walkforward_universe(
                    n        = args.from_top,
                    fallback = BACKTEST_STOCKS,
                    verbose  = True,
                )
        else:
            stock_list = sample_walkforward_universe(
                n        = 10,
                fallback = BACKTEST_STOCKS,   # used when FUTU screener unavailable
                verbose  = True,
            )

        n_workers = (args.compute_workers
                     if args.compute_workers
                     else min(4, len(stock_list)))
        wf_results = run_walk_forward(
            stock_list = stock_list,
            n_workers  = n_workers,
            verbose    = True,
        )
        print_walk_forward_results(wf_results)

    else:
        logger.info("\n[Mode: Quick backtest on 10 random filtered HK stocks]")
        stock_list = sample_walkforward_universe(
            n        = 10,
            fallback = BACKTEST_STOCKS,   # used when FUTU screener unavailable
            verbose  = True,
        )
        summaries = run_backtest(stock_list, n_fetch_workers=args.fetch_workers)
        print_backtest_results(summaries)


if __name__ == "__main__":
    main()
