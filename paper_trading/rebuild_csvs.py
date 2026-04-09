"""
Rebuild trades.csv and performance.csv from paper_trading/logs/*.log files.

Usage
-----
    python -m paper_trading.rebuild_csvs [--logs-dir DIR] [--out-dir DIR] [--dry-run]
    python -m paper_trading.rebuild_csvs --futu-deals data/historical/csv/processed/futu_deals.csv

The script:
  1. Collects all paper_trading.*.log files from --logs-dir (default paper_trading/logs/).
  2. Parses OPEN / CLOSE / FORCE-CLOSE lines emitted by position_manager.py.
  3. Matches OPEN → CLOSE pairs by (strategy_name, stock_code) within each log file.
     Unmatched OPENs (position survived into next session) are carried forward.
  4. Optionally merges FUTU SIMULATE deal history from --futu-deals CSV, enriching each
     trade with actual fill prices and commission (futu_entry_price, futu_exit_price,
     futu_qty, futu_commission, futu_net_pct).
  5. Writes reconstructed trades.csv and performance.csv to --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

# ── Regex patterns (must match position_manager.py logger.info calls) ─────────
#
# Log line format (from run.py _setup_logging):
#   %(asctime)s %(name)-28s %(levelname)-8s %(message)s
#   2026-03-23 09:20:23,307 pt.positions                 INFO     OPEN  [fat_finger] HK.00512  entry=6.2186  stop=6.1876  tp=6.3426
#   2026-03-23 09:30:00,082 pt.positions                 INFO     CLOSE [fat_finger] HK.02899  stop  px=32.2953  net=-0.869%
#   2026-03-23 16:10:00,000 pt.positions                 INFO     FORCE-CLOSE [fat_finger] HK.00001  px=10.0000  net=1.500%

_TS   = r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})"   # group 1: timestamp
_SKIP = r"[^I]*INFO\s+"                               # skip name/level

_RE_OPEN = re.compile(
    _TS + _SKIP +
    r"OPEN\s+\[(\w+)\]\s+([\w.]+)\s+"
    r"entry=([\d.]+)\s+stop=([\d.]+)\s+tp=([\d.]+)"
)
_RE_CLOSE = re.compile(
    _TS + _SKIP +
    r"CLOSE\s+\[(\w+)\]\s+([\w.]+)\s+(\w+)\s+"
    r"px=([\d.]+)\s+net=([+-]?[\d.]+)%"
)
_RE_FORCE = re.compile(
    _TS + _SKIP +
    r"FORCE-CLOSE\s+\[(\w+)\]\s+([\w.]+)\s+"
    r"px=([\d.]+)\s+net=([+-]?[\d.]+)%"
)

# ── CSV field names (must match trade_logger.py) ──────────────────────────────
_TRADE_FIELDS = [
    "strategy_name", "stock_code", "entry_time", "exit_time",
    "entry_price", "exit_price", "stop_price", "tp_price",
    "exit_reason", "gross_ret_pct", "net_ret_pct", "session_date",
]

# Extra fields written when --futu-deals is provided
_FUTU_EXTRA_FIELDS = [
    "futu_entry_price", "futu_exit_price", "futu_qty",
    "futu_commission", "futu_net_pct",
]

# Max seconds between paper-trade log timestamp and FUTU deal create_time
# for a match to be accepted (log timestamps ≈ bar open time ± clock drift)
_FUTU_MATCH_WINDOW_SEC = 300   # 5 minutes

_PERF_FIELDS = [
    "strategy_name", "session_date",
    "n_signals", "n_trades", "n_wins", "n_losses", "n_time_stops",
    "win_rate", "avg_ev_pct", "vs_baseline_win_rate", "vs_baseline_ev_pct",
]

# Baseline values per strategy (for vs_baseline_* columns in performance.csv)
_BASELINE = {
    "fat_finger": {"win_rate": 0.89, "ev_pct": 1.35},
}
_DEFAULT_BASELINE = {"win_rate": 0.0, "ev_pct": 0.0}

_ROUND_TRIP_COST_PCT = 0.37   # matches paper_trading/run.py default 0.0037 * 100


# ── Helpers ───────────────────────────────────────────────────────────────────

def _gross(entry: float, exit_: float) -> float:
    return round((exit_ - entry) / entry * 100, 4)


def _ts_to_session_date(ts: str) -> str:
    """'2026-03-23 09:20:23' → '2026-03-23'"""
    return ts[:10]


# ── Per-file parser ───────────────────────────────────────────────────────────

def _parse_log_file(
    path: str,
    pending: Dict[Tuple[str, str], dict],
) -> Tuple[List[dict], Dict[Tuple[str, str], dict]]:
    """
    Parse one log file.

    pending  — carries unmatched OPEN events from a previous file in the same
               session (e.g. a restart mid-session).

    Returns (closed_trades, still_pending).
    """
    closed: List[dict] = []

    # local copy of pending so original is not mutated until we're done
    open_positions: Dict[Tuple[str, str], dict] = dict(pending)

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _RE_OPEN.search(line)
            if m:
                ts, strat, code, entry, stop_, tp = m.groups()
                key = (strat, code)
                open_positions[key] = {
                    "strategy_name": strat,
                    "stock_code":    code,
                    "entry_time":    ts,
                    "entry_price":   float(entry),
                    "stop_price":    float(stop_),
                    "tp_price":      float(tp),
                    "session_date":  _ts_to_session_date(ts),
                }
                continue

            m = _RE_CLOSE.search(line)
            if m:
                ts, strat, code, reason, px, net = m.groups()
                key = (strat, code)
                pos = open_positions.pop(key, None)
                if pos is None:
                    # Close without a matching open (e.g. position from a prior
                    # run whose OPEN log is missing) — reconstruct what we can.
                    pos = {
                        "strategy_name": strat,
                        "stock_code":    code,
                        "entry_time":    "",
                        "entry_price":   0.0,
                        "stop_price":    0.0,
                        "tp_price":      0.0,
                        "session_date":  _ts_to_session_date(ts),
                    }
                exit_px = float(px)
                closed.append({
                    "strategy_name": pos["strategy_name"],
                    "stock_code":    pos["stock_code"],
                    "entry_time":    pos["entry_time"],
                    "exit_time":     ts,
                    "entry_price":   pos["entry_price"],
                    "exit_price":    exit_px,
                    "stop_price":    pos["stop_price"],
                    "tp_price":      pos["tp_price"],
                    "exit_reason":   reason,
                    "gross_ret_pct": _gross(pos["entry_price"], exit_px) if pos["entry_price"] else "",
                    "net_ret_pct":   float(net),
                    "session_date":  pos["session_date"],
                })
                continue

            m = _RE_FORCE.search(line)
            if m:
                ts, strat, code, px, net = m.groups()
                key = (strat, code)
                pos = open_positions.pop(key, None)
                if pos is None:
                    pos = {
                        "strategy_name": strat,
                        "stock_code":    code,
                        "entry_time":    "",
                        "entry_price":   0.0,
                        "stop_price":    0.0,
                        "tp_price":      0.0,
                        "session_date":  _ts_to_session_date(ts),
                    }
                exit_px = float(px)
                closed.append({
                    "strategy_name": pos["strategy_name"],
                    "stock_code":    pos["stock_code"],
                    "entry_time":    pos["entry_time"],
                    "exit_time":     ts,
                    "entry_price":   pos["entry_price"],
                    "exit_price":    exit_px,
                    "stop_price":    pos["stop_price"],
                    "tp_price":      pos["tp_price"],
                    "exit_reason":   "time_stop",
                    "gross_ret_pct": _gross(pos["entry_price"], exit_px) if pos["entry_price"] else "",
                    "net_ret_pct":   float(net),
                    "session_date":  pos["session_date"],
                })

    return closed, open_positions


# ── Session stats builder ─────────────────────────────────────────────────────

def _build_perf(trades: List[dict]) -> List[dict]:
    """Build performance.csv rows from the reconstructed trade list."""
    # Group by (strategy_name, session_date)
    groups: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for t in trades:
        groups[(t["strategy_name"], t["session_date"])].append(t)

    rows = []
    for (strat, date), ts in sorted(groups.items()):
        n      = len(ts)
        n_wins = sum(1 for t in ts if float(t["net_ret_pct"]) > 0)
        n_loss = sum(1 for t in ts if t["exit_reason"] in ("stop", "loss_cap"))
        n_ts   = sum(1 for t in ts if t["exit_reason"] == "time_stop")
        wr     = round(n_wins / n, 4) if n else 0.0
        ev     = round(sum(float(t["net_ret_pct"]) for t in ts) / n, 4) if n else 0.0
        bl     = _BASELINE.get(strat, _DEFAULT_BASELINE)
        rows.append({
            "strategy_name":        strat,
            "session_date":         date,
            "n_signals":            "",   # not recoverable from logs
            "n_trades":             n,
            "n_wins":               n_wins,
            "n_losses":             n_loss,
            "n_time_stops":         n_ts,
            "win_rate":             wr,
            "avg_ev_pct":           ev,
            "vs_baseline_win_rate": round(wr - bl["win_rate"], 4),
            "vs_baseline_ev_pct":   round(ev - bl["ev_pct"], 4),
        })
    return rows


# ── FUTU deals loader & matcher ───────────────────────────────────────────────

def _load_futu_deal_pairs(path: str) -> List[dict]:
    """
    Read futu_deals.csv and return a list of round-trip (BUY→SELL) deal pairs.

    Each pair dict has keys:
        code, buy_time, sell_time, qty, buy_price, sell_price, commission, net_pct
    """
    if not os.path.exists(path):
        print(f"  WARNING: --futu-deals file not found: {path}")
        return []

    rows: List[dict] = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)

    if not rows:
        print(f"  WARNING: futu_deals.csv is empty: {path}")
        return []

    # Group by code, sort by create_time
    by_code: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_code[r["code"]].append(r)
    for lst in by_code.values():
        lst.sort(key=lambda x: x["create_time"])

    pairs: List[dict] = []
    for code, deals in by_code.items():
        buy_queue: List[dict] = []
        for d in deals:
            side = str(d.get("trd_side", "")).upper()
            if "BUY" in side or side in ("LONG", "B"):
                buy_queue.append(d)
            elif "SELL" in side or side in ("SHORT", "S"):
                if not buy_queue:
                    continue  # unmatched sell — skip
                buy = buy_queue.pop(0)
                buy_qty  = float(buy.get("qty", 0) or 0)
                sell_qty = float(d.get("qty",  0) or 0)
                # Accept if quantities are within 10% (partial fills)
                if buy_qty == 0 or abs(buy_qty - sell_qty) / buy_qty > 0.10:
                    buy_queue.insert(0, buy)   # put back — qty mismatch
                    continue
                buy_px   = float(buy.get("price", 0)      or 0)
                sell_px  = float(d.get("price",   0)      or 0)
                buy_comm = float(buy.get("commission", 0) or 0)
                sell_comm= float(d.get("commission",  0)  or 0)
                total_comm = buy_comm + sell_comm
                gross = (sell_px - buy_px) / buy_px * 100 if buy_px else 0.0
                comm_pct = total_comm / (buy_px * buy_qty) * 100 if (buy_px * buy_qty) else 0.0
                net_pct  = round(gross - comm_pct, 4)
                pairs.append({
                    "code":          code,
                    "buy_time":      buy["create_time"],
                    "sell_time":     d["create_time"],
                    "qty":           buy_qty,
                    "buy_price":     buy_px,
                    "sell_price":    sell_px,
                    "commission":    round(total_comm, 4),
                    "net_pct":       net_pct,
                    "_matched":      False,
                })

    print(f"  FUTU deals: loaded {len(rows)} deal row(s), "
          f"formed {len(pairs)} round-trip pair(s) from {path}")
    return pairs


def _parse_ts(ts: str) -> Optional[datetime]:
    """Parse 'YYYY-MM-DD HH:MM:SS' (ignore sub-second fractions)."""
    ts = ts.strip()[:19]
    try:
        return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _match_futu_deals(trades: List[dict], pairs: List[dict]) -> int:
    """
    Enrich each trade dict with FUTU deal data (in-place).

    Matching rule: same code, |entry_time − buy_time| ≤ _FUTU_MATCH_WINDOW_SEC,
    earliest unmatched pair wins (greedy).

    Returns the number of trades successfully matched.
    """
    if not pairs:
        return 0

    # Index pairs by code for fast lookup
    by_code: Dict[str, List[dict]] = defaultdict(list)
    for p in pairs:
        by_code[p["code"]].append(p)

    matched = 0
    for trade in trades:
        code = trade.get("stock_code", "")
        entry_ts = _parse_ts(str(trade.get("entry_time", "")))
        if not entry_ts or code not in by_code:
            continue

        best: Optional[dict] = None
        best_delta: Optional[float] = None
        for p in by_code[code]:
            if p["_matched"]:
                continue
            buy_ts = _parse_ts(p["buy_time"])
            if buy_ts is None:
                continue
            delta = abs((entry_ts - buy_ts).total_seconds())
            if delta <= _FUTU_MATCH_WINDOW_SEC:
                if best_delta is None or delta < best_delta:
                    best = p
                    best_delta = delta

        if best is None:
            continue

        best["_matched"] = True
        trade["futu_entry_price"] = best["buy_price"]
        trade["futu_exit_price"]  = best["sell_price"]
        trade["futu_qty"]         = best["qty"]
        trade["futu_commission"]  = best["commission"]
        trade["futu_net_pct"]     = best["net_pct"]
        matched += 1

    return matched


# ── Main ──────────────────────────────────────────────────────────────────────

def rebuild(logs_dir: str, out_dir: str, dry_run: bool = False,
            futu_deals_path: Optional[str] = None) -> None:
    # Collect log files sorted by timestamp embedded in filename
    pattern = "paper_trading."
    log_files = sorted(
        os.path.join(logs_dir, f)
        for f in os.listdir(logs_dir)
        if f.startswith(pattern) and f.endswith(".log")
    )

    if not log_files:
        print(f"No log files matching '{pattern}*.log' found in {logs_dir}")
        sys.exit(1)

    print(f"Found {len(log_files)} log file(s) in {logs_dir}")

    all_trades: List[dict] = []
    # pending: OPEN events that haven't been matched to a CLOSE yet
    # (carries across consecutive log files from the same session)
    pending: Dict[Tuple[str, str], dict] = {}

    for path in log_files:
        fname = os.path.basename(path)
        closed, pending = _parse_log_file(path, pending)
        if closed:
            print(f"  {fname}  →  {len(closed)} trade(s)")
        all_trades.extend(closed)

    if pending:
        print(f"\n  {len(pending)} position(s) still open at end of all logs "
              "(no matching CLOSE found) — excluded from trades.csv:")
        for (strat, code), pos in pending.items():
            print(f"    [{strat}] {code}  entry={pos['entry_price']}  opened={pos['entry_time']}")

    # Deduplicate: same (strategy, code, entry_time, exit_time) → keep first
    seen = set()
    deduped = []
    for t in all_trades:
        key = (t["strategy_name"], t["stock_code"], t["entry_time"], t["exit_time"])
        if key not in seen:
            seen.add(key)
            deduped.append(t)

    duplicates = len(all_trades) - len(deduped)
    if duplicates:
        print(f"\n  Removed {duplicates} duplicate row(s).")
    all_trades = deduped

    # ── Optional FUTU deals merge ─────────────────────────────────────────────
    futu_pairs: List[dict] = []
    if futu_deals_path:
        futu_pairs = _load_futu_deal_pairs(futu_deals_path)
        if futu_pairs:
            n_matched = _match_futu_deals(all_trades, futu_pairs)
            n_unmatched = sum(1 for p in futu_pairs if not p["_matched"])
            print(f"\n  FUTU deal matching: {n_matched} trade(s) enriched, "
                  f"{n_unmatched} pair(s) unmatched")

    perf_rows = _build_perf(all_trades)

    print(f"\n  Total trades : {len(all_trades)}")
    print(f"  Session rows : {len(perf_rows)}")

    if dry_run:
        print("\n  --dry-run: files not written.")
        _print_sample(all_trades, perf_rows)
        return

    os.makedirs(out_dir, exist_ok=True)
    trades_path = os.path.join(out_dir, "trades.csv")
    perf_path   = os.path.join(out_dir, "performance.csv")

    # Backup existing files before writing
    import time
    ts = time.strftime("%Y%m%d_%H%M%S")
    for p in (trades_path, perf_path):
        if os.path.exists(p) and os.path.getsize(p) > len(_TRADE_FIELDS[0]) * 3:
            bak = f"/tmp/{os.path.basename(p)}.bak.{ts}"
            import shutil
            shutil.copy2(p, bak)
            print(f"  Backed up {p} → {bak}")

    # Use extended fields if FUTU data was merged into any trade
    has_futu = any("futu_entry_price" in t for t in all_trades)
    trade_fields = _TRADE_FIELDS + _FUTU_EXTRA_FIELDS if has_futu else _TRADE_FIELDS

    with open(trades_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=trade_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_trades)

    with open(perf_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_PERF_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(perf_rows)

    print(f"\n  Written: {trades_path}")
    if has_futu:
        print(f"    (includes FUTU deal columns: {', '.join(_FUTU_EXTRA_FIELDS)})")
    print(f"  Written: {perf_path}")
    _print_sample(all_trades, perf_rows)


def _print_sample(trades: List[dict], perf: List[dict]) -> None:
    if not trades:
        print("\n  No trades found.")
        return
    print(f"\n  Sample trades (first 5):")
    for t in trades[:5]:
        print(f"    [{t['strategy_name']}] {t['stock_code']}  "
              f"{t['exit_reason']}  net={t['net_ret_pct']}%  "
              f"entry={t['entry_time']}  exit={t['exit_time']}")
    print(f"\n  Performance by session:")
    for p in perf:
        print(f"    {p['session_date']}  [{p['strategy_name']}]  "
              f"trades={p['n_trades']}  wr={p['win_rate']:.0%}  ev={p['avg_ev_pct']:.3f}%")


def _main() -> None:
    ap = argparse.ArgumentParser(
        description="Rebuild trades.csv and performance.csv from paper_trading log files."
    )
    ap.add_argument("--logs-dir", default="paper_trading/logs",
                    help="Directory containing paper_trading.*.log files (default: paper_trading/logs)")
    ap.add_argument("--out-dir",  default="data/historical/csv/processed",
                    help="Output directory for rebuilt CSVs (default: data/historical/csv/processed)")
    ap.add_argument("--dry-run",  action="store_true",
                    help="Parse and report without writing files")
    ap.add_argument("--futu-deals", default=None, metavar="PATH",
                    help="Path to futu_deals.csv (from futu_deals_fetcher.py); "
                         "enriches trades with actual FUTU fill prices and commission")
    args = ap.parse_args()
    rebuild(args.logs_dir, args.out_dir, args.dry_run,
            futu_deals_path=args.futu_deals)


if __name__ == "__main__":
    _main()
