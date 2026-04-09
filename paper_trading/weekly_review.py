"""
Paper Trading Framework — Weekly Review

Aggregates trade-level data into weekly summaries, tracks week-over-week
trends, and generates an HTML report with actionable insights.

Usage
-----
    from paper_trading.weekly_review import WeeklyReviewer
    report = WeeklyReviewer().run()
    report.save("paper_trading/logs/weekly_review_20260331.html")

CLI
---
    python -m paper_trading.weekly_review [--weeks N] [--output PATH]
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .config import CAPITAL_CSV, PERF_CSV, TRADES_CSV

logger = logging.getLogger("pt.weekly_review")


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class WeeklyMetrics:
    """Metrics for a single trading week (Monday–Friday)."""
    week_label: str          # e.g. "2026-W13 (Mar 24–28)"
    week_start: str          # Monday date
    week_end: str            # Friday date
    n_sessions: int
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate: float
    avg_ev_pct: float        # net EV per trade
    total_ev_pct: float      # sum of net returns
    avg_gross_pct: float
    avg_cost_drag_pct: float
    rr_ratio: float
    kelly_f: float
    tp_rate: float
    stop_rate: float
    loss_cap_rate: float
    time_stop_rate: float
    best_code: str
    best_code_ev: float
    worst_code: str
    worst_code_ev: float
    best_hour: int
    worst_hour: int
    top_codes: List[Tuple[str, int, float]]   # (code, n_trades, avg_ev)
    worst_codes: List[Tuple[str, int, float]]
    hourly_breakdown: List[Tuple[int, int, float]]  # (hour, n_trades, avg_ev)
    daily_breakdown: List[Tuple[str, int, float]]   # (date, n_trades, avg_ev)


@dataclass
class WeekOverWeekTrend:
    """Comparison between current and previous week."""
    win_rate_delta: float       # current - previous (pp)
    avg_ev_delta: float         # current - previous (%)
    trade_count_delta: int
    rr_ratio_delta: float
    improving: bool             # True if avg_ev improved


@dataclass
class WeeklyReviewReport:
    """Complete weekly review output."""
    generated_at: str
    weeks: List[WeeklyMetrics]
    trends: List[Optional[WeekOverWeekTrend]]  # None for first week
    overall_n_trades: int
    overall_win_rate: float
    overall_avg_ev: float
    overall_kelly_f: float
    capital_sessions: List[Dict]
    insights: List[str]        # actionable takeaways

    # ── Rendering ────────────────────────────────────────────────────────────

    def _render_text(self) -> str:
        sep = "=" * 76
        lines: List[str] = []
        lines.append(sep)
        lines.append("  WEEKLY TRADING REVIEW")
        lines.append(f"  Generated: {self.generated_at}")
        lines.append(sep)

        # Overall summary
        lines.append("")
        lines.append("  OVERALL SUMMARY")
        lines.append(f"    Total trades  : {self.overall_n_trades}")
        lines.append(f"    Win rate      : {self.overall_win_rate:.1%}")
        lines.append(f"    Avg EV (net)  : {self.overall_avg_ev:+.3f}%")
        lines.append(f"    Kelly f*      : {self.overall_kelly_f:.1%}")
        lines.append("")

        # Week-by-week
        for i, w in enumerate(self.weeks):
            trend = self.trends[i]
            lines.append(f"  {'─' * 72}")
            lines.append(f"  WEEK: {w.week_label}")
            lines.append(f"  {'─' * 72}")
            lines.append(f"    Sessions: {w.n_sessions}   Trades: {w.n_trades}   "
                         f"Wins: {w.n_wins}   Losses: {w.n_losses}")
            lines.append(f"    Win rate      : {w.win_rate:.1%}")
            lines.append(f"    Avg EV (net)  : {w.avg_ev_pct:+.3f}%   "
                         f"Gross: {w.avg_gross_pct:+.3f}%   "
                         f"Cost drag: {w.avg_cost_drag_pct:.3f}%")
            lines.append(f"    Total EV      : {w.total_ev_pct:+.3f}%")
            lines.append(f"    R:R ratio     : {w.rr_ratio:.2f}   "
                         f"Kelly f*: {w.kelly_f:.1%}")
            lines.append(f"    Exit mix      : TP {w.tp_rate:.0%} / "
                         f"Stop {w.stop_rate:.0%} / "
                         f"LossCap {w.loss_cap_rate:.0%} / "
                         f"TimeStop {w.time_stop_rate:.0%}")

            if trend:
                direction = "▲" if trend.improving else "▼"
                lines.append(f"    WoW trend     : {direction} "
                             f"EV {trend.avg_ev_delta:+.3f}%  "
                             f"WR {trend.win_rate_delta:+.1%}  "
                             f"Trades {trend.trade_count_delta:+d}")

            # Daily breakdown
            lines.append(f"    ┌{'─'*14}┬{'─'*10}┬{'─'*12}┐")
            lines.append(f"    │ {'Date':<12} │ {'Trades':>8} │ {'Avg EV':>10} │")
            lines.append(f"    ├{'─'*14}┼{'─'*10}┼{'─'*12}┤")
            for date, n, ev in w.daily_breakdown:
                lines.append(f"    │ {date:<12} │ {n:>8} │ {ev:>+9.3f}% │")
            lines.append(f"    └{'─'*14}┴{'─'*10}┴{'─'*12}┘")

            # Hourly breakdown
            if w.hourly_breakdown:
                lines.append(f"    ┌{'─'*8}┬{'─'*10}┬{'─'*12}┐")
                lines.append(f"    │ {'Hour':<6} │ {'Trades':>8} │ {'Avg EV':>10} │")
                lines.append(f"    ├{'─'*8}┼{'─'*10}┼{'─'*12}┤")
                for hour, n, ev in w.hourly_breakdown:
                    lines.append(f"    │ {hour:02d}:xx  │ {n:>8} │ {ev:>+9.3f}% │")
                lines.append(f"    └{'─'*8}┴{'─'*10}┴{'─'*12}┘")

            # Top / worst codes
            if w.top_codes:
                lines.append(f"    Best stocks   : " +
                             ", ".join(f"{c} ({n}t, {ev:+.3f}%)" for c, n, ev in w.top_codes[:3]))
            if w.worst_codes:
                lines.append(f"    Worst stocks  : " +
                             ", ".join(f"{c} ({n}t, {ev:+.3f}%)" for c, n, ev in w.worst_codes[:3]))

        # Capital reconciliation
        if self.capital_sessions:
            lines.append("")
            lines.append(f"  CAPITAL P&L RECONCILIATION ({len(self.capital_sessions)} session(s))")
            lines.append(f"    {'Date':<12}  {'Paper':>10}  {'FUTU':>10}  {'Reconciled':>12}  {'Divergence':>12}")
            lines.append(f"    {'-'*12}  {'-'*10}  {'-'*10}  {'-'*12}  {'-'*12}")
            for s in self.capital_sessions:
                lines.append(
                    f"    {str(s.get('session_date', '')):<12}  "
                    f"{_fmt_pnl(s.get('pnl_paper')):>10}  "
                    f"{_fmt_pnl(s.get('pnl_futu')):>10}  "
                    f"{_fmt_pnl(s.get('pnl_futu_reconciled')):>12}  "
                    f"{_fmt_pnl(s.get('divergence')):>12}"
                )

        # Insights
        if self.insights:
            lines.append("")
            lines.append(f"  INSIGHTS & ACTION ITEMS ({len(self.insights)})")
            for idx, insight in enumerate(self.insights, 1):
                lines.append(f"    {idx}. {insight}")

        lines.append("")
        lines.append(sep)
        return "\n".join(lines)

    def print(self) -> None:
        import builtins as _b
        _b.print(self._render_text())

    def to_html(self) -> str:
        import re
        text = self._render_text()
        escaped = (
            text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        # Highlight key patterns
        escaped = re.sub(r"(▲[^\n]+)", r'<span class="up">\1</span>', escaped)
        escaped = re.sub(r"(▼[^\n]+)", r'<span class="down">\1</span>', escaped)
        escaped = re.sub(r"(\+\d+\.\d+%)", r'<span class="pos">\1</span>', escaped)
        escaped = re.sub(r"(-\d+\.\d+%)", r'<span class="neg">\1</span>', escaped)
        escaped = re.sub(r"(INSIGHTS &amp; ACTION ITEMS[^\n]*)", r'<span class="section">\1</span>', escaped)
        escaped = re.sub(r"(OVERALL SUMMARY)", r'<span class="section">\1</span>', escaped)
        escaped = re.sub(r"(WEEK: [^\n]+)", r'<span class="week">\1</span>', escaped)
        escaped = re.sub(r"(CAPITAL P&amp;L RECONCILIATION[^\n]*)", r'<span class="section">\1</span>', escaped)

        generated = datetime.now().strftime("%Y-%m-%d %H:%M")
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Weekly Trading Review — {generated}</title>
<style>
  body     {{ font-family: 'SF Mono', 'Menlo', monospace; background: #0d1117;
              color: #c9d1d9; padding: 2rem; line-height: 1.6; white-space: pre; }}
  .up      {{ color: #3fb950; font-weight: bold; }}
  .down    {{ color: #f85149; font-weight: bold; }}
  .pos     {{ color: #3fb950; }}
  .neg     {{ color: #f85149; }}
  .section {{ color: #58a6ff; font-weight: bold; }}
  .week    {{ color: #d2a8ff; font-weight: bold; }}
</style>
</head>
<body>{escaped}</body>
</html>"""

    def save(self, path: str) -> None:
        if path.lower().endswith((".html", ".htm")):
            content = self.to_html()
        else:
            content = self._render_text()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        import builtins as _b
        _b.print(f"Weekly review saved → {path}")


def _fmt_pnl(v) -> str:
    try:
        return f"{float(v):+.0f}"
    except (TypeError, ValueError):
        return "N/A"


# ── Main reviewer ────────────────────────────────────────────────────────────

class WeeklyReviewer:
    """
    Loads trade/performance/capital CSVs and produces a WeeklyReviewReport
    grouped by ISO week.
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

    def run(
        self,
        strategy: Optional[str] = None,
        weeks: Optional[int] = None,
    ) -> WeeklyReviewReport:
        trades_df  = self._load_trades(strategy=strategy, weeks=weeks)
        capital_df = self._load_capital(weeks=weeks)
        return self._build_report(trades_df, capital_df)

    # ── Loaders ──────────────────────────────────────────────────────────────

    def _load_trades(
        self,
        strategy: Optional[str] = None,
        weeks: Optional[int] = None,
    ) -> pd.DataFrame:
        try:
            df = pd.read_csv(self._trades_csv, dtype=str)
        except FileNotFoundError:
            return pd.DataFrame()

        # Drop duplicate header rows
        df = df[df.iloc[:, 0] != df.columns[0]].reset_index(drop=True)

        # Coerce numeric
        for col in ("entry_price", "exit_price", "stop_price", "tp_price",
                     "gross_ret_pct", "net_ret_pct"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Parse timestamps
        for col in ("entry_time", "exit_time"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        if "session_date" in df.columns:
            df["session_date"] = pd.to_datetime(df["session_date"], errors="coerce")

        df = df.sort_values("entry_time").reset_index(drop=True)

        if strategy and "strategy_name" in df.columns:
            df = df[df["strategy_name"] == strategy]

        if weeks:
            cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(weeks=weeks)
            df = df[df["entry_time"] >= cutoff]

        return df.reset_index(drop=True)

    def _load_capital(
        self,
        weeks: Optional[int] = None,
    ) -> pd.DataFrame:
        try:
            df = pd.read_csv(self._capital_csv, dtype=str)
        except FileNotFoundError:
            return pd.DataFrame()

        df = df[df.iloc[:, 0] != df.columns[0]].reset_index(drop=True)

        for col in ("pnl_paper", "pnl_futu", "pnl_futu_reconciled", "divergence"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if "session_date" in df.columns:
            df["session_date"] = pd.to_datetime(df["session_date"], errors="coerce")
            if weeks:
                cutoff = pd.Timestamp.now(tz=None) - pd.Timedelta(weeks=weeks)
                df = df[df["session_date"] >= cutoff]
            df["session_date"] = df["session_date"].dt.strftime("%Y-%m-%d")

        return df.reset_index(drop=True)

    # ── Core report builder ──────────────────────────────────────────────────

    def _build_report(
        self,
        trades_df: pd.DataFrame,
        capital_df: pd.DataFrame,
    ) -> WeeklyReviewReport:

        weekly_metrics: List[WeeklyMetrics] = []
        trends: List[Optional[WeekOverWeekTrend]] = []
        insights: List[str] = []

        if trades_df.empty:
            return WeeklyReviewReport(
                generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                weeks=[], trends=[], overall_n_trades=0,
                overall_win_rate=0.0, overall_avg_ev=0.0, overall_kelly_f=0.0,
                capital_sessions=[],
                insights=["No trades found in the selected period."],
            )

        # Add ISO week key
        trades_df = trades_df.copy()
        trades_df["_iso_year"] = trades_df["entry_time"].dt.isocalendar().year.astype(int)
        trades_df["_iso_week"] = trades_df["entry_time"].dt.isocalendar().week.astype(int)
        trades_df["_week_key"] = (
            trades_df["_iso_year"].astype(str) + "-W" +
            trades_df["_iso_week"].astype(str).str.zfill(2)
        )

        week_groups = trades_df.groupby("_week_key", sort=True)

        for week_key, wdf in week_groups:
            wm = self._compute_week(str(week_key), wdf)
            weekly_metrics.append(wm)

        # Compute WoW trends
        for i, wm in enumerate(weekly_metrics):
            if i == 0:
                trends.append(None)
            else:
                prev = weekly_metrics[i - 1]
                trends.append(WeekOverWeekTrend(
                    win_rate_delta=wm.win_rate - prev.win_rate,
                    avg_ev_delta=wm.avg_ev_pct - prev.avg_ev_pct,
                    trade_count_delta=wm.n_trades - prev.n_trades,
                    rr_ratio_delta=wm.rr_ratio - prev.rr_ratio,
                    improving=wm.avg_ev_pct > prev.avg_ev_pct,
                ))

        # Overall metrics
        overall_n = len(trades_df)
        wins = trades_df[trades_df["net_ret_pct"] > 0]
        losses = trades_df[trades_df["net_ret_pct"] <= 0]
        overall_wr = len(wins) / overall_n if overall_n > 0 else 0.0
        overall_ev = float(trades_df["net_ret_pct"].mean()) if overall_n > 0 else 0.0
        avg_win = float(wins["net_ret_pct"].mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses["net_ret_pct"].mean()) if len(losses) > 0 else 0.0
        rr = (avg_win / abs(avg_loss)) if avg_loss < 0 else 0.0
        if rr > 0:
            overall_kelly = max(0.0, min(1.0, (rr * overall_wr - (1 - overall_wr)) / rr))
        else:
            overall_kelly = 0.0

        # Generate insights
        insights = self._generate_insights(trades_df, weekly_metrics, trends)

        capital_sessions = capital_df.to_dict("records") if not capital_df.empty else []

        return WeeklyReviewReport(
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
            weeks=weekly_metrics,
            trends=trends,
            overall_n_trades=overall_n,
            overall_win_rate=overall_wr,
            overall_avg_ev=overall_ev,
            overall_kelly_f=overall_kelly,
            capital_sessions=capital_sessions,
            insights=insights,
        )

    @staticmethod
    def _compute_week(week_key: str, wdf: pd.DataFrame) -> WeeklyMetrics:
        n = len(wdf)

        # Week label
        min_date = wdf["entry_time"].min()
        max_date = wdf["entry_time"].max()
        week_start = (min_date - timedelta(days=min_date.weekday())).strftime("%Y-%m-%d")
        week_end = (min_date + timedelta(days=4 - min_date.weekday())).strftime("%Y-%m-%d")
        month_name = min_date.strftime("%b")
        week_label = f"{week_key} ({month_name} {min_date.day}–{max_date.day})"

        wins = wdf[wdf["net_ret_pct"] > 0]
        losses = wdf[wdf["net_ret_pct"] <= 0]
        n_wins = len(wins)
        n_losses = len(losses)
        win_rate = n_wins / n if n > 0 else 0.0

        avg_ev = float(wdf["net_ret_pct"].mean()) if n > 0 else 0.0
        total_ev = float(wdf["net_ret_pct"].sum()) if n > 0 else 0.0
        avg_gross = float(wdf["gross_ret_pct"].mean()) if n > 0 else 0.0
        avg_cost_drag = avg_gross - avg_ev

        avg_win = float(wins["net_ret_pct"].mean()) if n_wins > 0 else 0.0
        avg_loss = float(losses["net_ret_pct"].mean()) if n_losses > 0 else 0.0
        rr = (avg_win / abs(avg_loss)) if avg_loss < 0 else 0.0
        if rr > 0:
            kelly = max(0.0, min(1.0, (rr * win_rate - (1 - win_rate)) / rr))
        else:
            kelly = 0.0

        # Exit reason breakdown
        exit_reasons = wdf["exit_reason"].value_counts(normalize=True)
        tp_rate = float(exit_reasons.get("tp", 0.0))
        stop_rate = float(exit_reasons.get("stop", 0.0))
        loss_cap_rate = float(exit_reasons.get("loss_cap", 0.0))
        time_stop_rate = float(exit_reasons.get("time_stop", 0.0))

        # Per-code analysis
        code_stats = (
            wdf.groupby("stock_code")["net_ret_pct"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ev", "count": "n"})
            .sort_values("avg_ev", ascending=False)
        )
        top_codes = [(str(c), int(r["n"]), float(r["avg_ev"]))
                     for c, r in code_stats.head(3).iterrows()]
        worst_codes = [(str(c), int(r["n"]), float(r["avg_ev"]))
                       for c, r in code_stats.tail(3).iloc[::-1].iterrows()]

        best_code = str(code_stats.index[0]) if not code_stats.empty else ""
        best_code_ev = float(code_stats.iloc[0]["avg_ev"]) if not code_stats.empty else 0.0
        worst_code = str(code_stats.index[-1]) if not code_stats.empty else ""
        worst_code_ev = float(code_stats.iloc[-1]["avg_ev"]) if not code_stats.empty else 0.0

        # Hourly breakdown
        wdf2 = wdf.copy()
        wdf2["_hour"] = wdf2["entry_time"].dt.hour
        hour_stats = (
            wdf2.groupby("_hour")["net_ret_pct"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ev", "count": "n"})
            .sort_index()
        )
        hourly_breakdown = [(int(h), int(r["n"]), float(r["avg_ev"]))
                            for h, r in hour_stats.iterrows()]
        best_hour = int(hour_stats["avg_ev"].idxmax()) if not hour_stats.empty else -1
        worst_hour = int(hour_stats["avg_ev"].idxmin()) if not hour_stats.empty else -1

        # Daily breakdown
        wdf3 = wdf.copy()
        wdf3["_date"] = wdf3["entry_time"].dt.strftime("%Y-%m-%d")
        daily_stats = (
            wdf3.groupby("_date")["net_ret_pct"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ev", "count": "n"})
            .sort_index()
        )
        daily_breakdown = [(str(d), int(r["n"]), float(r["avg_ev"]))
                           for d, r in daily_stats.iterrows()]

        n_sessions = wdf3["_date"].nunique()

        return WeeklyMetrics(
            week_label=week_label,
            week_start=week_start,
            week_end=week_end,
            n_sessions=n_sessions,
            n_trades=n,
            n_wins=n_wins,
            n_losses=n_losses,
            win_rate=win_rate,
            avg_ev_pct=avg_ev,
            total_ev_pct=total_ev,
            avg_gross_pct=avg_gross,
            avg_cost_drag_pct=avg_cost_drag,
            rr_ratio=rr,
            kelly_f=kelly,
            tp_rate=tp_rate,
            stop_rate=stop_rate,
            loss_cap_rate=loss_cap_rate,
            time_stop_rate=time_stop_rate,
            best_code=best_code,
            best_code_ev=best_code_ev,
            worst_code=worst_code,
            worst_code_ev=worst_code_ev,
            best_hour=best_hour,
            worst_hour=worst_hour,
            top_codes=top_codes,
            worst_codes=worst_codes,
            hourly_breakdown=hourly_breakdown,
            daily_breakdown=daily_breakdown,
        )

    @staticmethod
    def _generate_insights(
        trades_df: pd.DataFrame,
        weeks: List[WeeklyMetrics],
        trends: List[Optional[WeekOverWeekTrend]],
    ) -> List[str]:
        insights: List[str] = []

        if not weeks:
            return insights

        latest = weeks[-1]

        # Edge assessment
        breakeven_wr = (1.0 / (1.0 + latest.rr_ratio)) if latest.rr_ratio > 0 else 1.0
        if latest.win_rate > breakeven_wr:
            margin = latest.win_rate - breakeven_wr
            insights.append(
                f"Edge confirmed this week: WR {latest.win_rate:.1%} > "
                f"breakeven {breakeven_wr:.1%} (+{margin:.1%} margin). "
                f"Kelly suggests max {latest.kelly_f:.0%} per trade."
            )
        else:
            insights.append(
                f"NO EDGE this week: WR {latest.win_rate:.1%} < "
                f"breakeven {breakeven_wr:.1%}. Reduce position size or pause."
            )

        # Cost drag
        if latest.avg_cost_drag_pct > 0.3:
            insights.append(
                f"Cost drag is {latest.avg_cost_drag_pct:.3f}%/trade — "
                f"eating {latest.avg_cost_drag_pct / latest.avg_gross_pct * 100:.0f}% "
                f"of gross returns. Consider reducing trade frequency."
                if latest.avg_gross_pct > 0 else
                f"Cost drag is {latest.avg_cost_drag_pct:.3f}%/trade on negative gross returns."
            )

        # Loss cap hits
        if latest.loss_cap_rate > 0.05:
            insights.append(
                f"Loss cap exits at {latest.loss_cap_rate:.0%} of trades — "
                f"large adverse moves happening. Review entry timing and stop placement."
            )

        # Best/worst hour
        if latest.hourly_breakdown:
            best_h = max(latest.hourly_breakdown, key=lambda x: x[2])
            worst_h = min(latest.hourly_breakdown, key=lambda x: x[2])
            if best_h[2] - worst_h[2] > 0.5:
                insights.append(
                    f"Hour {best_h[0]:02d}:xx ({best_h[1]} trades, {best_h[2]:+.3f}%) "
                    f"strongly outperforms hour {worst_h[0]:02d}:xx "
                    f"({worst_h[1]} trades, {worst_h[2]:+.3f}%). "
                    f"Consider restricting entries to profitable hours."
                )

        # WoW trend
        if len(trends) >= 2 and trends[-1] is not None:
            t = trends[-1]
            if t.improving:
                insights.append(
                    f"Week-over-week improvement: EV {t.avg_ev_delta:+.3f}%, "
                    f"WR {t.win_rate_delta:+.1%}. Keep current approach."
                )
            else:
                insights.append(
                    f"Week-over-week decline: EV {t.avg_ev_delta:+.3f}%, "
                    f"WR {t.win_rate_delta:+.1%}. Investigate what changed."
                )

        # Worst codes to consider removing
        all_code_ev = (
            trades_df.groupby("stock_code")["net_ret_pct"]
            .agg(["mean", "count"])
            .rename(columns={"mean": "avg_ev", "count": "n"})
        )
        repeat_losers = all_code_ev[(all_code_ev["avg_ev"] < -0.5) & (all_code_ev["n"] >= 3)]
        if not repeat_losers.empty:
            codes = ", ".join(
                f"{c} ({r['n']}t, {r['avg_ev']:+.2f}%)"
                for c, r in repeat_losers.sort_values("avg_ev").head(3).iterrows()
            )
            insights.append(f"Repeat losers to consider removing: {codes}")

        # Position sizing recommendation
        if latest.kelly_f > 0:
            half_kelly = latest.kelly_f / 2
            insights.append(
                f"Position sizing: Kelly f*={latest.kelly_f:.1%}, "
                f"half-Kelly={half_kelly:.1%}. "
                f"With {latest.n_trades} trades/week, "
                f"expected weekly EV = {latest.total_ev_pct:+.2f}% of risked capital."
            )

        return insights


# ── CLI ──────────────────────────────────────────────────────────────────────

def _main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    ap = argparse.ArgumentParser(
        description="Generate a weekly trading review from paper trading logs."
    )
    ap.add_argument("--strategy", default=None, metavar="NAME",
                    help="Filter by strategy name (default: all).")
    ap.add_argument("--weeks", type=int, default=None, metavar="N",
                    help="Limit to the last N weeks (default: all).")
    ap.add_argument("--output", default=None, metavar="PATH",
                    help="Save report to file (.html or .txt).")
    args = ap.parse_args()

    report = WeeklyReviewer().run(strategy=args.strategy, weeks=args.weeks)
    report.print()
    if args.output:
        report.save(args.output)


if __name__ == "__main__":
    _main()
