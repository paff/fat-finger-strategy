"""
Paper Trading Framework — Generic Data Models
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class SignalEvent:
    """
    Emitted by BaseStrategy.on_bar() to request a new virtual position.

    The engine creates a PaperPosition from this event.
    entry_price / stop_price / tp_price are absolute price levels.
    metadata is passed through to PaperPosition for strategy-specific tracking.
    """
    entry_price: float
    stop_price:  float
    tp_price:    float
    bar_time:    str
    metadata:    Dict[str, Any] = field(default_factory=dict)

    @property
    def risk(self) -> float:
        return max(self.entry_price - self.stop_price, 1e-8)

    @property
    def reward(self) -> float:
        return self.tp_price - self.entry_price

    @property
    def r_multiple(self) -> float:
        return self.reward / self.risk


@dataclass
class PaperPosition:
    """An open virtual position, keyed on (strategy_name, stock_code)."""
    strategy_name:    str
    stock_code:       str
    entry_time:       str
    entry_price:      float
    stop_price:       float
    tp_price:         float
    bars_since_entry: int = 0
    metadata:         Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy_name":    self.strategy_name,
            "stock_code":       self.stock_code,
            "entry_time":       self.entry_time,
            "entry_price":      self.entry_price,
            "stop_price":       self.stop_price,
            "tp_price":         self.tp_price,
            "bars_since_entry": self.bars_since_entry,
            "metadata":         self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PaperPosition":
        return cls(
            strategy_name=d["strategy_name"],
            stock_code=d["stock_code"],
            entry_time=d["entry_time"],
            entry_price=d["entry_price"],
            stop_price=d["stop_price"],
            tp_price=d["tp_price"],
            bars_since_entry=d.get("bars_since_entry", 0),
            metadata=d.get("metadata", {}),
        )


@dataclass
class PaperTrade:
    """A closed virtual position — written to the trade log."""
    strategy_name:  str
    stock_code:     str
    entry_time:     str
    exit_time:      str
    entry_price:    float
    exit_price:     float
    stop_price:     float
    tp_price:       float
    exit_reason:    str    # "tp" | "stop" | "time_stop"
    gross_ret_pct:  float
    net_ret_pct:    float
    session_date:   str
    metadata:       Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy_name":  self.strategy_name,
            "stock_code":     self.stock_code,
            "entry_time":     self.entry_time,
            "exit_time":      self.exit_time,
            "entry_price":    round(self.entry_price, 4),
            "exit_price":     round(self.exit_price, 4),
            "stop_price":     round(self.stop_price, 4),
            "tp_price":       round(self.tp_price, 4),
            "exit_reason":    self.exit_reason,
            "gross_ret_pct":  round(self.gross_ret_pct, 4),
            "net_ret_pct":    round(self.net_ret_pct, 4),
            "session_date":   self.session_date,
        }


@dataclass
class SessionStats:
    """End-of-session summary for one strategy."""
    strategy_name:          str
    session_date:           str
    n_signals:              int
    n_trades:               int
    n_wins:                 int
    n_losses:               int
    n_time_stops:           int
    win_rate:               float
    avg_ev_pct:             float
    vs_baseline_win_rate:   float
    vs_baseline_ev_pct:     float

    def to_dict(self) -> dict:
        return {
            "strategy_name":          self.strategy_name,
            "session_date":           self.session_date,
            "n_signals":              self.n_signals,
            "n_trades":               self.n_trades,
            "n_wins":                 self.n_wins,
            "n_losses":               self.n_losses,
            "n_time_stops":           self.n_time_stops,
            "win_rate":               round(self.win_rate, 4),
            "avg_ev_pct":             round(self.avg_ev_pct, 4),
            "vs_baseline_win_rate":   round(self.vs_baseline_win_rate, 4),
            "vs_baseline_ev_pct":     round(self.vs_baseline_ev_pct, 4),
        }
