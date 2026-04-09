"""
守株待兔 Fat Finger Strategy — Data Models
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class TradeResult:
    """Legacy weekly-bar trade record (used by strategy.py weekly backtest only)."""
    stock:      str
    week_start: str     # ISO date of the week bar (legacy weekly model)
    entry:      float   # prev_close × (1 − THRESHOLD_PCT), i.e. weekly trigger price
    exit_price: float
    outcome:    str     # 'win' | 'loss' | 'no_fill'
    gross_ret:  float
    net_ret:    float


@dataclass
class ShockTrade:
    """Single intraday fat-finger trade from the walk-forward backtest."""
    stock:       str
    entry_time:  str    # ISO timestamp of the fill bar
    bar_W:       int    # rolling window W (minutes) used for detection
    entry:       float
    exit_price:  float
    exit_reason: str    # 'tp' | 'stop' | 'time_stop'
    gross_ret:   float  # % return before costs
    net_ret:     float  # % return after round-trip costs


@dataclass
class BootstrapCI:
    """Block-bootstrap confidence interval for mean EV."""
    ev_mean:    float
    ci_low:     float   # 2.5th percentile
    ci_high:    float   # 97.5th percentile
    positive_ev: bool   # True if ci_low > 0


@dataclass
class WalkForwardResult:
    """Walk-forward result for one stock (train → validate → test)."""
    stock:              str
    best_W:             int    # minutes, chosen on training period
    train_ev:           float  # block-bootstrap CI lower bound on train
    validate_ev:        float  # mean net return on validate period
    test_ev:            float  # mean net return on test period (single run)
    test_sharpe:        float
    dsr:                float  # Deflated Sharpe Ratio (penalises 4-way W search)
    n_test_trades:      int
    bootstrap:          BootstrapCI   # bootstrap CI on test set
    passed:             bool   # True if all 4 acceptance criteria are met
    real_hits_per_year: float = 0.0   # genuine fat-finger rate on test period (1-min bars)
    real_hit_fraction:  float = 0.0   # real_hits / total_shocks on test period


@dataclass
class BacktestSummary:
    """Legacy weekly-bar backtest summary (used by strategy.py weekly backtest only)."""
    stock:                str
    n_weeks:              int    # number of weekly bars in the backtest period
    n_hits:               int    # times weekly low ≤ entry trigger
    n_wins:               int
    n_losses:             int
    hit_rate:             float
    win_rate:             float  # conditional: wins / hits
    avg_win:              float
    avg_loss:             float
    expected_value:       float  # hit_rate × conditional EV (legacy weekly model)
    cagr:                 float
    max_drawdown:         float
    max_dd_duration_days: int = 0   # calendar days from peak to recovery (or period end)
    trades:               List[TradeResult] = field(default_factory=list)
