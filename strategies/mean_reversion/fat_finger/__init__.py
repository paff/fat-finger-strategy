"""
守株待兔 Fat Finger Strategy
============================
Modules:
    config        — Strategy constants and thresholds
    models        — TradeResult, BacktestSummary, ShockTrade, BootstrapCI, WalkForwardResult
    screener      — Live FUTU market screener (build_fat_finger_watchlist, scan_live_fat_fingers)
    strategy      — Weekly historical backtest + CLI
    walk_forward  — Intraday walk-forward W grid search (Option 3)
"""

from .config import (
    THRESHOLD_PCT, STOP_LOSS_PCT, WIN_TARGET_PCT, ROUND_TRIP_COST,
    BACKTEST_STOCKS, BACKTEST_START, BACKTEST_END,
    HIST_START, HIST_END,
    UNIVERSE_MIN_HITS, MIN_WF_TRAIN_HITS, MIN_WF_TEST_TRADES,
    RECOVERY_BARS, RECOVERY_PCT, MIN_REAL_HITS_PER_YEAR,
    W_CANDIDATES,
    WF_TRAIN_START, WF_TRAIN_END,
    WF_VALIDATE_START, WF_VALIDATE_END,
    WF_TEST_START, WF_TEST_END,
)
from .models import (
    TradeResult, BacktestSummary,
    ShockTrade, BootstrapCI, WalkForwardResult,
)
from .screener import sample_walkforward_universe
from .strategy import backtest_one_stock, print_backtest_results, run_backtest
from .walk_forward import (
    run_walk_forward, print_walk_forward_results,
    walk_forward_one_stock,
    fetch_intraday_klines, detect_shocks,
    classify_real_fat_finger, compute_annual_hit_rate,
    screen_real_fat_finger_candidates,
    block_bootstrap_ev, compute_dsr,
)

__all__ = [
    # Config
    "THRESHOLD_PCT", "STOP_LOSS_PCT", "WIN_TARGET_PCT", "ROUND_TRIP_COST",
    "MIN_WF_TRAIN_HITS", "MIN_WF_TEST_TRADES",
    "RECOVERY_BARS", "RECOVERY_PCT", "MIN_REAL_HITS_PER_YEAR",
    "BACKTEST_STOCKS", "BACKTEST_START", "BACKTEST_END",
    "W_CANDIDATES",
    "WF_TRAIN_START", "WF_TRAIN_END",
    "WF_VALIDATE_START", "WF_VALIDATE_END",
    "WF_TEST_START", "WF_TEST_END",
    # Models
    "TradeResult", "BacktestSummary",
    "ShockTrade", "BootstrapCI", "WalkForwardResult",
    # Weekly backtest (legacy)
    "backtest_one_stock", "print_backtest_results", "run_backtest",
    # Screener helpers
    "sample_walkforward_universe",
    # Walk-forward (Option 3)
    "run_walk_forward", "print_walk_forward_results",
    "walk_forward_one_stock",
    "KLINE_CACHE_DB",
    "fetch_intraday_klines", "detect_shocks",
    "classify_real_fat_finger", "compute_annual_hit_rate",
    "screen_real_fat_finger_candidates",
    "block_bootstrap_ev", "compute_dsr",
]
