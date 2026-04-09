"""
Paper Trading Framework — Append-Only Trade Logger

Writes PaperTrade and SessionStats records to CSV files.
strategy_name is included in every row so multiple strategies share one file.
Thread-safe via a Lock.
"""

from __future__ import annotations

import csv
import logging
import os
import threading
from typing import List

from .config import CAPITAL_CSV, PERF_CSV, TRADES_CSV
from .models import PaperTrade, SessionStats

logger = logging.getLogger("pt.logger")

_TRADE_FIELDS = [
    "strategy_name", "stock_code", "entry_time", "exit_time",
    "entry_price", "exit_price", "stop_price", "tp_price",
    "exit_reason", "gross_ret_pct", "net_ret_pct", "session_date",
]

_PERF_FIELDS = [
    "strategy_name", "session_date",
    "n_signals", "n_trades", "n_wins", "n_losses", "n_time_stops",
    "win_rate", "avg_ev_pct", "vs_baseline_win_rate", "vs_baseline_ev_pct",
]

# One row per session: capital-level P&L reconciliation summary.
_CAPITAL_FIELDS = [
    "session_date",
    "pnl_paper",           # paper engine P&L (ideal fills, no slippage)
    "pnl_futu",            # P&L confirmed by FUTU order fill push events
    "pnl_futu_reconciled", # P&L re-derived from history_order_list_query (ground truth)
    "divergence",          # pnl_futu_reconciled − pnl_futu (positive = push under-counted)
]


class TradeLogger:
    def __init__(
        self,
        trades_csv:  str = TRADES_CSV,
        perf_csv:    str = PERF_CSV,
        capital_csv: str = CAPITAL_CSV,
    ) -> None:
        self._trades_csv  = trades_csv
        self._perf_csv    = perf_csv
        self._capital_csv = capital_csv
        self._lock        = threading.Lock()
        os.makedirs(os.path.dirname(trades_csv),  exist_ok=True)
        os.makedirs(os.path.dirname(perf_csv),    exist_ok=True)
        os.makedirs(os.path.dirname(capital_csv), exist_ok=True)
        self._ensure_headers(trades_csv,  _TRADE_FIELDS)
        self._ensure_headers(perf_csv,    _PERF_FIELDS)
        self._ensure_headers(capital_csv, _CAPITAL_FIELDS)

    @staticmethod
    def _ensure_headers(path: str, fieldnames: List[str]) -> None:
        """Create the CSV with a header row if it does not yet exist or is empty."""
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=fieldnames).writeheader()

    def log_trade(self, trade: PaperTrade) -> None:
        with self._lock:
            self._append(self._trades_csv, trade.to_dict(), _TRADE_FIELDS)

    def log_session_stats(self, stats: SessionStats) -> None:
        with self._lock:
            self._append(self._perf_csv, stats.to_dict(), _PERF_FIELDS)

    def log_session_capital(
        self,
        session_date:        str,
        pnl_paper:           float,
        pnl_futu:            float,
        pnl_futu_reconciled: float,
        divergence:          float,
    ) -> None:
        """Append one capital reconciliation row for this session."""
        row = {
            "session_date":        session_date,
            "pnl_paper":           round(pnl_paper,           2),
            "pnl_futu":            round(pnl_futu,            2),
            "pnl_futu_reconciled": round(pnl_futu_reconciled, 2),
            "divergence":          round(divergence,           2),
        }
        with self._lock:
            self._append(self._capital_csv, row, _CAPITAL_FIELDS)

    @staticmethod
    def _append(path: str, row: dict, fieldnames: List[str]) -> None:
        needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            if needs_header:
                w.writeheader()
            w.writerow(row)
