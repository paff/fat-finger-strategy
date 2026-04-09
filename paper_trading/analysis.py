"""
Paper Trading Framework — Trade Log Analyser

Reads the append-only trade/performance CSVs produced by TradeLogger and
surfaces bug flags plus optimisation hints without any side-effects.

Typical usage
-------------
    from paper_trading.analysis import TradeAnalyzer
    report = TradeAnalyzer().run(strategy="fat_finger", days=30)
    report.print()

CLI
---
    python -m paper_trading.analysis [--strategy NAME] [--days N]
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
import io
from datetime import datetime
from typing import Dict, List, Optional, Union

import pandas as pd

from .config import CAPITAL_CSV, PERF_CSV, TRADES_CSV

logger = logging.getLogger("pt.analysis")

# ── Column name constants (must match trade_logger._TRADE_FIELDS / _PERF_FIELDS) ──
_TRADE_COLS = [
    "strategy_name", "stock_code", "entry_time", "exit_time",
    "entry_price", "exit_price", "stop_price", "tp_price",
    "exit_reason", "gross_ret_pct", "net_ret_pct", "session_date",
]
_PERF_COLS = [
    "strategy_name", "session_date",
    "n_signals", "n_trades", "n_wins", "n_losses", "n_time_stops",
    "win_rate", "avg_ev_pct", "vs_baseline_win_rate", "vs_baseline_ev_pct",
]

_CAPITAL_COLS = [
    "session_date",
    "pnl_paper", "pnl_futu", "pnl_futu_reconciled", "divergence",
]

# ── Thresholds ────────────────────────────────────────────────────────────────
_FAST_EXIT_BARS       = 2      # holding fewer than N bars → "too fast"
_FAST_EXIT_FRAC       = 0.25   # flag if >25% of trades are fast exits
_FAST_EXIT_EV_FLOOR   = 0.0    # suppress FAST_EXIT when avg_ev > this (fast exits profitable = by design)
_NEGATIVE_R_THRESHOLD = -1.0   # net_ret_pct below this is deeply negative-R
_NEGATIVE_R_FRAC      = 0.20   # flag if >20% of trades are deeply negative-R
_TIME_STOP_FRAC       = 0.50   # flag if >50% exits are time_stops
_WIN_RATE_DRIFT_PP    = 0.10   # flag if latest-third win_rate < first-third win_rate - 10pp
_DUPLICATE_ENTRY_MIN  = 2      # flag stock_code entered ≥ N times on same session_date
_TP_SLIP_TOLERANCE    = 0.001  # flag if actual exit_price < tp_price × (1 - tolerance)
_TP_SLIP_FRAC         = 0.20   # flag if >20% of TP exits slipped
_MIN_TRADES_FOR_FLAGS = 10     # skip bug flags on tiny samples
_NEG_HOLD_FRAC        = 0.10   # flag if >10% of trades have exit_time < entry_time
_WORST_CODE_TOP_N     = 3      # bottom-N codes for REMOVE_WORST_CODES hint
_HOUR_EDGE_MIN_TRADES = 5      # minimum trades in an hour bucket to compare
_SESSION_TREND_SESSIONS = 5    # need ≥ N sessions to detect decline
_TP_NEVER_HIT_MAX_PCT  = 0.05  # flag if TP win rate < 5% (effectively never hit)


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class BugFlag:
    """A detected anomaly that is likely caused by a code or config bug."""
    code:    str    # SHORT_IDENTIFIER
    message: str

    def __str__(self) -> str:
        return f"[BUG:{self.code}] {self.message}"


@dataclass
class OptimizationHint:
    """A data-driven suggestion for improving strategy parameters."""
    code:    str
    message: str

    def __str__(self) -> str:
        return f"[HINT:{self.code}] {self.message}"


@dataclass
class StrategyMetrics:
    """Aggregate metrics computed from the trade log for one strategy."""
    strategy_name:      str
    n_trades:           int
    win_rate:           float
    avg_ev_pct:         float
    avg_gross_pct:      float
    avg_win_pct:        float        # avg net return on winning trades
    avg_loss_pct:       float        # avg net return on losing trades (negative)
    rr_ratio:           float        # avg_win / |avg_loss|
    breakeven_wr:       float        # min win rate to be +EV given current R:R
    kelly_f:            float        # Kelly fraction f* (use as sizing upper bound)
    avg_cost_drag_pct:  float        # avg (gross - net) per trade
    time_stop_rate:     float
    tp_rate:            float
    stop_rate:          float
    best_code:          str
    worst_code:         str
    best_hour:          int          # hour of day (HKT) with highest avg_ev
    worst_hour:         int
    sessions_seen:      int


@dataclass
class AnalysisReport:
    """Full analysis result for one or all strategies."""
    strategies:       List[str]
    metrics:          Dict[str, StrategyMetrics]
    bugs:             List[BugFlag]          = field(default_factory=list)
    hints:            List[OptimizationHint] = field(default_factory=list)
    capital_sessions: List[Dict]             = field(default_factory=list)
    """One dict per session from capital.csv:
       session_date, pnl_paper, pnl_futu, pnl_futu_reconciled, divergence."""

    # ── rendering helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _fmt_pnl(v) -> str:
        try:
            return f"{float(v):+.0f}"
        except (TypeError, ValueError):
            return "N/A"

    def _render_lines(self) -> List[str]:
        """Build the report as a list of plain-text lines (shared by text + HTML)."""
        sep = "=" * 70
        lines: List[str] = []
        lines.append(sep)
        lines.append("  Paper Trading Analysis Report")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        lines.append(f"  Strategies: {', '.join(self.strategies) or '(none)'}")
        lines.append(sep)

        for name, m in self.metrics.items():
            edge_ok  = m.win_rate > m.breakeven_wr if m.breakeven_wr > 0 else False
            edge_str = f"  ({'EDGE OK' if edge_ok else 'NO EDGE'})" if m.rr_ratio > 0 else ""
            lines.append(f"\n  [{name}]")
            lines.append(f"    Trades        : {m.n_trades}   Sessions: {m.sessions_seen}")
            lines.append(f"    Win rate      : {m.win_rate:.1%}{edge_str}")
            lines.append(f"    Breakeven WR  : {m.breakeven_wr:.1%}  (R:R = {m.rr_ratio:.2f})")
            lines.append(f"    Avg win       : {m.avg_win_pct:+.3f}%   Avg loss: {m.avg_loss_pct:+.3f}%")
            lines.append(f"    Avg EV (net)  : {m.avg_ev_pct:+.3f}%   Gross: {m.avg_gross_pct:+.3f}%   Cost drag: {m.avg_cost_drag_pct:.3f}%/trade")
            lines.append(f"    Kelly f*      : {m.kelly_f:.1%}  (suggested max risk per trade)")
            lines.append(f"    TP / Stop / Time-stop : {m.tp_rate:.1%} / {m.stop_rate:.1%} / {m.time_stop_rate:.1%}")
            lines.append(f"    Best code     : {m.best_code}   Worst code: {m.worst_code}")
            lines.append(f"    Best hour     : {m.best_hour:02d}:xx   Worst hour: {m.worst_hour:02d}:xx")

        if self.capital_sessions:
            lines.append(f"\n  Capital P&L reconciliation ({len(self.capital_sessions)} session(s))")
            lines.append(f"    {'Date':<12}  {'Paper':>10}  {'FUTU':>10}  {'Reconciled':>12}  {'Divergence':>12}")
            lines.append(f"    {'-'*12}  {'-'*10}  {'-'*10}  {'-'*12}  {'-'*12}")
            for s in self.capital_sessions:
                lines.append(
                    f"    {str(s.get('session_date', '')):<12}  "
                    f"{self._fmt_pnl(s.get('pnl_paper')):>10}  "
                    f"{self._fmt_pnl(s.get('pnl_futu')):>10}  "
                    f"{self._fmt_pnl(s.get('pnl_futu_reconciled')):>12}  "
                    f"{self._fmt_pnl(s.get('divergence')):>12}"
                )
        else:
            lines.append("\n  No capital reconciliation data.")

        if self.bugs:
            lines.append(f"\n  Bug flags ({len(self.bugs)})")
            for b in self.bugs:
                lines.append(f"    {b}")
        else:
            lines.append("\n  No bug flags detected.")

        if self.hints:
            lines.append(f"\n  Optimisation hints ({len(self.hints)})")
            for h in self.hints:
                lines.append(f"    {h}")
        else:
            lines.append("\n  No optimisation hints.")

        lines.append(sep)
        return lines

    # ── public output methods ─────────────────────────────────────────────────

    def print(self) -> None:
        """Print the report to stdout."""
        import builtins as _b
        for line in self._render_lines():
            _b.print(line)

    def to_text(self) -> str:
        """Return the report as a plain-text string."""
        return "\n".join(self._render_lines())

    def to_html(self) -> str:
        """Return the report as a self-contained HTML page."""
        text = self.to_text()
        # Colour EDGE OK / NO EDGE and bug/hint labels
        import re
        escaped = (
            text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        escaped = re.sub(r"(EDGE OK)",   r'<span class="ok">\1</span>',   escaped)
        escaped = re.sub(r"(NO EDGE)",   r'<span class="warn">\1</span>',  escaped)
        escaped = re.sub(r"(\[BUG:[^\]]+\])",  r'<span class="bug">\1</span>',  escaped)
        escaped = re.sub(r"(\[HINT:[^\]]+\])", r'<span class="hint">\1</span>', escaped)

        strategies_title = ", ".join(self.strategies) or "none"
        generated = datetime.now().strftime("%Y-%m-%d %H:%M")
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Analysis Report — {strategies_title} — {generated}</title>
<style>
  body  {{ font-family: monospace; background: #0d1117; color: #c9d1d9;
           padding: 2rem; line-height: 1.6; white-space: pre; }}
  .ok   {{ color: #3fb950; font-weight: bold; }}
  .warn {{ color: #d29922; font-weight: bold; }}
  .bug  {{ color: #f85149; font-weight: bold; }}
  .hint {{ color: #58a6ff; font-weight: bold; }}
</style>
</head>
<body>{escaped}</body>
</html>"""

    def save(self, path: str) -> None:
        """
        Save the report to a file.

        The format is inferred from the file extension:
          .html / .htm  →  HTML
          anything else →  plain text
        """
        if path.lower().endswith((".html", ".htm")):
            content = self.to_html()
        else:
            content = self.to_text()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        import builtins as _b
        _b.print(f"Report saved → {path}")


# ── Main analyser ─────────────────────────────────────────────────────────────

class TradeAnalyzer:
    """
    Loads CSVs produced by TradeLogger and produces an AnalysisReport.

    The public ``run()`` method is a thin wrapper around ``_analyze()`` which
    operates on plain DataFrames — enabling direct unit testing without I/O.
    """

    def __init__(
        self,
        trades_csv:  str = TRADES_CSV,
        perf_csv:    str = PERF_CSV,
        capital_csv: str = CAPITAL_CSV,
    ) -> None:
        self._trades_csv  = trades_csv
        self._perf_csv    = perf_csv
        self._capital_csv = capital_csv

    # ── Public ────────────────────────────────────────────────────────────────

    def run(
        self,
        strategy: Optional[str] = None,
        days:     Optional[int] = None,
    ) -> AnalysisReport:
        """Load CSVs, optionally filter, and return an AnalysisReport."""
        trades_df  = self._load_trades(strategy=strategy, days=days)
        perf_df    = self._load_perf(strategy=strategy, days=days)
        capital_df = self._load_capital(days=days)
        return self._analyze(trades_df, perf_df, capital_df)

    # ── Loaders ───────────────────────────────────────────────────────────────

    def _load_trades(
        self,
        strategy: Optional[str] = None,
        days:     Optional[int] = None,
    ) -> pd.DataFrame:
        try:
            df = pd.read_csv(self._trades_csv, dtype=str)
        except FileNotFoundError:
            return pd.DataFrame(columns=_TRADE_COLS)

        # Guard: keep only rows whose columns align with expected schema
        for col in _TRADE_COLS:
            if col not in df.columns:
                df[col] = ""

        df = df[_TRADE_COLS].copy()

        # Drop rows that are duplicate CSV headers (append-then-header quirk)
        df = df[df["strategy_name"] != "strategy_name"].reset_index(drop=True)

        # Coerce numeric columns
        for col in ("entry_price", "exit_price", "stop_price", "tp_price",
                    "gross_ret_pct", "net_ret_pct"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Parse timestamps; sort chronologically for drift analysis
        df["entry_time"] = pd.to_datetime(df["entry_time"], errors="coerce")
        df["exit_time"]  = pd.to_datetime(df["exit_time"],  errors="coerce")
        df = df.sort_values("entry_time").reset_index(drop=True)

        if strategy:
            df = df[df["strategy_name"] == strategy]

        if days:
            cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(days=days)
            df = df[df["entry_time"] >= cutoff]

        return df.reset_index(drop=True)

    def _load_perf(
        self,
        strategy: Optional[str] = None,
        days:     Optional[int] = None,
    ) -> pd.DataFrame:
        try:
            df = pd.read_csv(self._perf_csv, dtype=str)
        except FileNotFoundError:
            return pd.DataFrame(columns=_PERF_COLS)

        for col in _PERF_COLS:
            if col not in df.columns:
                df[col] = ""

        df = df[_PERF_COLS].copy()
        df = df[df["strategy_name"] != "strategy_name"].reset_index(drop=True)

        for col in ("n_signals", "n_trades", "n_wins", "n_losses", "n_time_stops"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ("win_rate", "avg_ev_pct", "vs_baseline_win_rate", "vs_baseline_ev_pct"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["session_date"] = pd.to_datetime(df["session_date"], errors="coerce")
        df = df.sort_values("session_date").reset_index(drop=True)

        if strategy:
            df = df[df["strategy_name"] == strategy]

        if days:
            cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(days=days)
            df = df[df["session_date"] >= cutoff]

        return df.reset_index(drop=True)

    def _load_capital(
        self,
        days: Optional[int] = None,
    ) -> pd.DataFrame:
        try:
            df = pd.read_csv(self._capital_csv, dtype=str)
        except FileNotFoundError:
            return pd.DataFrame(columns=_CAPITAL_COLS)

        for col in _CAPITAL_COLS:
            if col not in df.columns:
                df[col] = ""

        df = df[_CAPITAL_COLS].copy()
        df = df[df["session_date"] != "session_date"].reset_index(drop=True)

        for col in ("pnl_paper", "pnl_futu", "pnl_futu_reconciled", "divergence"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["session_date"] = pd.to_datetime(df["session_date"], errors="coerce")
        df = df.sort_values("session_date").reset_index(drop=True)

        if days:
            cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(days=days)
            df = df[df["session_date"] >= cutoff]

        # Convert session_date back to string for display
        df["session_date"] = df["session_date"].dt.strftime("%Y-%m-%d")
        return df.reset_index(drop=True)

    # ── Core analysis (testable without file I/O) ─────────────────────────────

    def _analyze(
        self,
        trades_df:  pd.DataFrame,
        perf_df:    pd.DataFrame,
        capital_df: Optional[pd.DataFrame] = None,
    ) -> AnalysisReport:
        strategies = sorted(trades_df["strategy_name"].dropna().unique().tolist())
        metrics: Dict[str, StrategyMetrics] = {}
        bugs:  List[BugFlag]         = []
        hints: List[OptimizationHint] = []

        if not trades_df.empty:
            for name in strategies:
                t = trades_df[trades_df["strategy_name"] == name].copy()
                p = perf_df[perf_df["strategy_name"] == name].copy() if not perf_df.empty else pd.DataFrame()

                m = self._compute_metrics(name, t, p)
                metrics[name] = m

                if len(t) >= _MIN_TRADES_FOR_FLAGS:
                    bugs.extend(self._detect_bugs(name, t))
                    hints.extend(self._generate_hints(name, t, p))

        capital_sessions: List[Dict] = []
        if capital_df is not None and not capital_df.empty:
            capital_sessions = capital_df.to_dict("records")

        return AnalysisReport(
            strategies=strategies,
            metrics=metrics,
            bugs=bugs,
            hints=hints,
            capital_sessions=capital_sessions,
        )

    # ── Metrics ───────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_metrics(
        name: str,
        t:    pd.DataFrame,
        p:    pd.DataFrame,
    ) -> StrategyMetrics:
        n = len(t)
        _zero = StrategyMetrics(
            strategy_name=name, n_trades=0,
            win_rate=0.0, avg_ev_pct=0.0, avg_gross_pct=0.0,
            avg_win_pct=0.0, avg_loss_pct=0.0, rr_ratio=0.0,
            breakeven_wr=0.0, kelly_f=0.0, avg_cost_drag_pct=0.0,
            time_stop_rate=0.0, tp_rate=0.0, stop_rate=0.0,
            best_code="", worst_code="", best_hour=-1, worst_hour=-1, sessions_seen=0,
        )
        if n == 0:
            return _zero

        wins   = t[t["net_ret_pct"] > 0]["net_ret_pct"]
        losses = t[t["net_ret_pct"] <= 0]["net_ret_pct"]

        win_rate      = float(len(wins)) / n
        avg_ev_pct    = float(t["net_ret_pct"].mean())
        avg_gross_pct = float(t["gross_ret_pct"].mean())
        avg_win_pct   = float(wins.mean())  if len(wins)   > 0 else 0.0
        avg_loss_pct  = float(losses.mean()) if len(losses) > 0 else 0.0

        # R:R — reward-to-risk ratio; 0 if no losses yet (treat conservatively)
        rr_ratio = (avg_win_pct / abs(avg_loss_pct)) if avg_loss_pct < 0 else 0.0

        # Breakeven win rate: the minimum WR to be +EV at this R:R
        breakeven_wr = (1.0 / (1.0 + rr_ratio)) if rr_ratio > 0 else 1.0

        # Kelly fraction f* = (b*p - q) / b  where b=R:R, p=WR, q=1-WR
        # Clamped to [0, 1] — negative Kelly means the edge is negative
        if rr_ratio > 0:
            kelly_f = max(0.0, min(1.0, (rr_ratio * win_rate - (1 - win_rate)) / rr_ratio))
        else:
            kelly_f = 0.0

        avg_cost_drag_pct = float((t["gross_ret_pct"] - t["net_ret_pct"]).mean())

        tp_rate   = float((t["exit_reason"] == "tp").sum())       / n
        stop_rate = float((t["exit_reason"] == "stop").sum())     / n
        ts_rate   = float((t["exit_reason"] == "time_stop").sum()) / n

        code_ev = t.groupby("stock_code")["net_ret_pct"].mean()
        best_code  = str(code_ev.idxmax()) if not code_ev.empty else ""
        worst_code = str(code_ev.idxmin()) if not code_ev.empty else ""

        t = t.copy()
        t["_hour"] = t["entry_time"].dt.hour
        hour_ev = t.groupby("_hour")["net_ret_pct"].mean()
        best_hour  = int(hour_ev.idxmax()) if not hour_ev.empty else -1
        worst_hour = int(hour_ev.idxmin()) if not hour_ev.empty else -1

        sessions_seen = int(t["session_date"].nunique())

        return StrategyMetrics(
            strategy_name=name,
            n_trades=n,
            win_rate=win_rate,
            avg_ev_pct=avg_ev_pct,
            avg_gross_pct=avg_gross_pct,
            avg_win_pct=avg_win_pct,
            avg_loss_pct=avg_loss_pct,
            rr_ratio=rr_ratio,
            breakeven_wr=breakeven_wr,
            kelly_f=kelly_f,
            avg_cost_drag_pct=avg_cost_drag_pct,
            time_stop_rate=ts_rate,
            tp_rate=tp_rate,
            stop_rate=stop_rate,
            best_code=best_code,
            worst_code=worst_code,
            best_hour=best_hour,
            worst_hour=worst_hour,
            sessions_seen=sessions_seen,
        )

    # ── Bug detectors ─────────────────────────────────────────────────────────

    @staticmethod
    def _detect_bugs(name: str, t: pd.DataFrame) -> List[BugFlag]:
        bugs: List[BugFlag] = []
        n = len(t)

        # NEG_HOLD — exit_time before entry_time indicates a timestamp recording bug
        duration = (t["exit_time"] - t["entry_time"]).dt.total_seconds() / 60
        neg_hold = int((duration < 0).sum())
        if neg_hold / n > _NEG_HOLD_FRAC:
            bugs.append(BugFlag(
                "NEG_HOLD_TIME",
                f"[{name}] {neg_hold}/{n} trades ({neg_hold/n:.0%}) have exit_time < "
                "entry_time — check that TradeLogger records entry_time at signal bar "
                "open and exit_time at close bar open (not bar close or next bar).",
            ))

        # FAST_EXIT — exit within < 2 bars of entry.
        # Suppressed when avg_ev > 0: fast profitable exits are intended behaviour
        # (e.g. fat-finger / mean-reversion strategies that recover within 1 bar).
        avg_ev = float(t["net_ret_pct"].mean())
        fast_exits = int((duration.abs() < _FAST_EXIT_BARS).sum())
        if fast_exits / n > _FAST_EXIT_FRAC and avg_ev <= _FAST_EXIT_EV_FLOOR:
            bugs.append(BugFlag(
                "FAST_EXIT",
                f"[{name}] {fast_exits}/{n} trades ({fast_exits/n:.0%}) exit within "
                f"{_FAST_EXIT_BARS} bars of entry and avg EV ≤ 0 — possible "
                "stop_price > entry_price or bar boundary misalignment.",
            ))

        # NEGATIVE_R — exit below 1× risk (deeply negative net_ret_pct)
        neg_r = int((t["net_ret_pct"] < _NEGATIVE_R_THRESHOLD).sum())
        if neg_r / n > _NEGATIVE_R_FRAC:
            bugs.append(BugFlag(
                "NEGATIVE_R",
                f"[{name}] {neg_r}/{n} trades ({neg_r/n:.0%}) have net_ret_pct < "
                f"{_NEGATIVE_R_THRESHOLD}% — stop may not be honoured or lot sizing "
                "incorrect.",
            ))

        # TIME_STOP_DOMINANCE — time-stop is the primary exit mechanism
        ts_count = int((t["exit_reason"] == "time_stop").sum())
        if ts_count / n > _TIME_STOP_FRAC:
            bugs.append(BugFlag(
                "TIME_STOP_DOMINANCE",
                f"[{name}] {ts_count}/{n} exits ({ts_count/n:.0%}) are time_stop — "
                "price never reaches TP or stop. TIME_STOP_BARS may be too small, or "
                "TP/stop levels may be unreachable.",
            ))

        # WIN_RATE_DRIFT — win rate in the latest third is materially below first third
        third = max(1, n // 3)
        wr_early = float((t.head(third)["net_ret_pct"] > 0).mean())
        wr_late  = float((t.tail(third)["net_ret_pct"] > 0).mean())
        if wr_early - wr_late > _WIN_RATE_DRIFT_PP:
            bugs.append(BugFlag(
                "WIN_RATE_DRIFT",
                f"[{name}] Win rate declined from {wr_early:.1%} (first {third} trades) "
                f"to {wr_late:.1%} (last {third} trades) — regime change or parameter "
                "decay detected.",
            ))

        # DUPLICATE_ENTRY — same stock entered multiple times in one session_date
        dup = (
            t.groupby(["session_date", "stock_code"])
             .size()
             .reset_index(name="cnt")
        )
        dup_codes = dup[dup["cnt"] >= _DUPLICATE_ENTRY_MIN]
        if not dup_codes.empty:
            examples = dup_codes.head(3)[["session_date", "stock_code", "cnt"]].to_dict("records")
            examples_str = "; ".join(
                f"{r['stock_code']} ×{r['cnt']} on {r['session_date']}" for r in examples
            )
            bugs.append(BugFlag(
                "DUPLICATE_ENTRY",
                f"[{name}] Same stock entered ≥{_DUPLICATE_ENTRY_MIN}× in a single "
                f"session: {examples_str} — max_positions guard may not be preventing "
                "duplicate entries.",
            ))

        # TP_SLIPPAGE — TP exits where exit_price significantly below tp_price
        tp_trades = t[t["exit_reason"] == "tp"].copy()
        if len(tp_trades) >= _MIN_TRADES_FOR_FLAGS:
            slipped = int(
                (tp_trades["exit_price"] < tp_trades["tp_price"] * (1 - _TP_SLIP_TOLERANCE)).sum()
            )
            if slipped / len(tp_trades) > _TP_SLIP_FRAC:
                bugs.append(BugFlag(
                    "TP_SLIPPAGE",
                    f"[{name}] {slipped}/{len(tp_trades)} TP exits ({slipped/len(tp_trades):.0%}) "
                    "filled below tp_price — check bar close vs tick resolution or "
                    "order fill simulation.",
                ))

        # SIGNAL_BLOCKED — signal rate vs trade rate divergence
        # Detected if avg_ev is positive but n_signals >> n_trades (via perf log)
        # Note: this is surfaced as HINT, not BUG; nothing to add here for pure trades.

        return bugs

    # ── Optimisation hints ────────────────────────────────────────────────────

    @staticmethod
    def _generate_hints(
        name: str,
        t:    pd.DataFrame,
        p:    pd.DataFrame,
    ) -> List[OptimizationHint]:
        hints: List[OptimizationHint] = []
        n = len(t)

        # REMOVE_WORST_CODES — bottom-N codes by avg EV consistently negative
        code_ev = t.groupby("stock_code")["net_ret_pct"].mean().sort_values()
        worst_n = code_ev.head(_WORST_CODE_TOP_N)
        bad_codes = worst_n[worst_n < 0]
        if not bad_codes.empty:
            pairs = ", ".join(f"{c} ({v:.2f}%)" for c, v in bad_codes.items())
            hints.append(OptimizationHint(
                "REMOVE_WORST_CODES",
                f"[{name}] Negative-EV stock codes: {pairs} — consider removing from "
                "universe or raising the entry signal threshold for these.",
            ))

        # HOUR_OF_DAY_EDGE — if best hour EV >> worst hour EV by meaningful margin
        t2 = t.copy()
        t2["_hour"] = t2["entry_time"].dt.hour
        hour_ev = (
            t2.groupby("_hour")["net_ret_pct"]
              .agg(["mean", "count"])
              .rename(columns={"mean": "avg_ev", "count": "n"})
        )
        hour_ev = hour_ev[hour_ev["n"] >= _HOUR_EDGE_MIN_TRADES]
        if len(hour_ev) >= 2:
            best_h  = int(hour_ev["avg_ev"].idxmax())
            worst_h = int(hour_ev["avg_ev"].idxmin())
            spread  = float(hour_ev.loc[best_h, "avg_ev"] - hour_ev.loc[worst_h, "avg_ev"])
            if spread > 0.1:
                hints.append(OptimizationHint(
                    "HOUR_OF_DAY_EDGE",
                    f"[{name}] Hour {best_h:02d}:xx avg EV {hour_ev.loc[best_h,'avg_ev']:.3f}% "
                    f"vs hour {worst_h:02d}:xx {hour_ev.loc[worst_h,'avg_ev']:.3f}% — "
                    f"consider restricting entries to profitable hours only.",
                ))

        # TIME_STOP_EV_DRAG — time_stop exits have materially negative EV
        ts_trades = t[t["exit_reason"] == "time_stop"]
        if len(ts_trades) >= _HOUR_EDGE_MIN_TRADES:
            ts_ev = float(ts_trades["net_ret_pct"].mean())
            if ts_ev < -0.05:
                hints.append(OptimizationHint(
                    "TIME_STOP_EV_DRAG",
                    f"[{name}] Time-stop avg EV = {ts_ev:.3f}% — these exits are "
                    "dragging performance. Consider tightening the stop or reducing "
                    "TIME_STOP_BARS to exit sooner.",
                ))

        # TP_NEVER_HIT — TP win rate effectively zero
        tp_rate = float((t["exit_reason"] == "tp").sum()) / n
        if tp_rate < _TP_NEVER_HIT_MAX_PCT:
            hints.append(OptimizationHint(
                "TP_NEVER_HIT",
                f"[{name}] Only {tp_rate:.1%} of trades exit via TP — target is rarely "
                "reached. Consider reducing tp_price, using a trailing stop, or "
                "switching to a fixed exit bar.",
            ))

        # SESSION_TREND_DECLINE — EV declining across sessions
        if not p.empty and len(p) >= _SESSION_TREND_SESSIONS:
            sessions = p.sort_values("session_date")
            half = len(sessions) // 2
            ev_early = float(sessions.head(half)["avg_ev_pct"].mean())
            ev_late  = float(sessions.tail(half)["avg_ev_pct"].mean())
            if ev_early > 0 and ev_late < ev_early * 0.5:
                hints.append(OptimizationHint(
                    "SESSION_TREND_DECLINE",
                    f"[{name}] Session avg_ev_pct declined from {ev_early:.3f}% "
                    f"(first {half} sessions) to {ev_late:.3f}% (last {half} sessions) "
                    "— strategy edge may be decaying; review signal parameters.",
                ))

        return hints


# ── CLI entry point ───────────────────────────────────────────────────────────

def _main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    ap = argparse.ArgumentParser(
        description="Analyse paper trading logs for bugs and optimisation hints."
    )
    ap.add_argument("--strategy", default=None, metavar="NAME",
                    help="Filter by strategy name (default: all strategies).")
    ap.add_argument("--days",     type=int, default=None, metavar="N",
                    help="Limit analysis to the last N days (default: all history).")
    ap.add_argument("--trades-csv",  default=TRADES_CSV,  metavar="PATH",
                    help=f"Path to trades CSV (default: {TRADES_CSV}).")
    ap.add_argument("--perf-csv",    default=PERF_CSV,    metavar="PATH",
                    help=f"Path to performance CSV (default: {PERF_CSV}).")
    ap.add_argument("--capital-csv", default=CAPITAL_CSV, metavar="PATH",
                    help=f"Path to capital reconciliation CSV (default: {CAPITAL_CSV}).")
    ap.add_argument("--output", default=None, metavar="PATH",
                    help="Save the report to a file (.html or .txt).")
    args = ap.parse_args()

    report = TradeAnalyzer(
        trades_csv=args.trades_csv,
        perf_csv=args.perf_csv,
        capital_csv=args.capital_csv,
    ).run(strategy=args.strategy, days=args.days)
    report.print()
    if args.output:
        report.save(args.output)


if __name__ == "__main__":
    _main()
