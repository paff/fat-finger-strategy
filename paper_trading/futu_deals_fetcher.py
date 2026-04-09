"""
Fetch FUTU SIMULATE deal history and save to futu_deals.csv.

Connects to a local FUTU OpenD instance and queries history_deal_list_query
for the SIMULATE account over a date range.  Both the local Mac and the
remote CVM can run FUTU OpenD — whichever has it running works.

Usage
-----
    python -m paper_trading.futu_deals_fetcher [--start YYYY-MM-DD] [--end YYYY-MM-DD]
    python -m paper_trading.futu_deals_fetcher --days 14
    python -m paper_trading.futu_deals_fetcher --dry-run     # show without saving

If FUTU OpenD is running on the local Mac, just run the command above —
the default host 127.0.0.1:12321 connects to it directly.

If you want to fetch from the remote CVM's OpenD instead, set up a tunnel:
    ssh -L 12321:127.0.0.1:12321 ubuntu@43.129.77.145 -N &
    python -m paper_trading.futu_deals_fetcher

Output: data/historical/csv/processed/futu_deals.csv
Schema: deal_id, order_id, code, stock_name, trd_side, qty, limit_pos_price, real_fill_price, create_time, commission, pnl_hkd

Note: FUTU SIMULATE accounts do not expose deal history (history_deal_list_query
returns 模拟交易不支持成交数据).  This script uses history_order_list_query with
FILLED_ALL/FILLED_PART filter instead.  `deal_id` is set to `order_id`.

commission is estimated via the empirically fitted model in strategies/commissions.py
(formula: 15.86 + 0.1401% × notional, fitted on 34 real FUTU HK deals, MAE ≈ 2.57 HKD).

pnl_hkd for SELL deals is computed using FIFO matching against BUY deals loaded from
the existing CSV plus any BUYs in the current fetch batch:
    pnl_hkd = (sell_price − buy_price) × qty + buy_commission_slice + sell_commission
BUY deals always have pnl_hkd = 0.0.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
from datetime import datetime, timedelta
from typing import List, Dict

import pandas as pd
from collections import defaultdict, deque

from .config import FUTU_HOST, FUTU_PORT, FUTU_RSA_FILE, LOG_DIR
from strategies.commissions import futu_hk_commission

logger = logging.getLogger("pt.futu_deals_fetcher")

FUTU_DEALS_CSV = os.path.join("data", "historical", "csv", "processed", "futu_deals.csv")

_DEAL_FIELDS = [
    "deal_id", "order_id", "code", "stock_name", "trd_side",
    "qty", "limit_pos_price", "real_fill_price", "create_time", "commission", "pnl_hkd",
]

try:
    from futu import (  # type: ignore
        OpenSecTradeContext, TrdEnv, TrdMarket, OrderStatus, RET_OK, SysConfig,
    )
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False


def fetch_deals(
    start:    str,
    end:      str,
    host:     str = FUTU_HOST,
    port:     int = FUTU_PORT,
    rsa_file: str = FUTU_RSA_FILE,
) -> List[Dict]:
    """
    Query history_deal_list_query for SIMULATE account over [start, end].

    Returns a list of normalised deal dicts (schema = _DEAL_FIELDS).
    Raises RuntimeError if FUTU is unavailable or connection fails.
    """
    if not FUTU_AVAILABLE:
        raise RuntimeError("futu package not installed.")

    if rsa_file:
        SysConfig.enable_proto_encrypt(True)
        SysConfig.set_init_rsa_file(rsa_file)
        logger.info("RSA encryption enabled: %s", rsa_file)

    logger.info("Connecting to FUTU OpenD at %s:%d ...", host, port)
    ctx = OpenSecTradeContext(host=host, port=port)

    try:
        # Resolve account id
        ret, acc_df = ctx.get_acc_list()
        if ret != RET_OK or acc_df is None or acc_df.empty:
            raise RuntimeError(f"get_acc_list failed: ret={ret}")
        sim_row = acc_df[acc_df["trd_env"].astype(str).str.upper() == "SIMULATE"]
        acc_id = int(sim_row.iloc[0]["acc_id"]) if not sim_row.empty else 0
        logger.info("SIMULATE acc_id=%d", acc_id)

        # SIMULATE accounts do not support history_deal_list_query
        # ("模拟交易不支持成交数据").  Use history_order_list_query with
        # FILLED_ALL / FILLED_PART statuses instead.
        filled = [OrderStatus.FILLED_ALL, OrderStatus.FILLED_PART]
        deals = []
        for market in (TrdMarket.HK, TrdMarket.US, TrdMarket.CN):
            ret, df = ctx.history_order_list_query(
                status_filter_list=filled,
                start=start,
                end=end,
                trd_env=TrdEnv.SIMULATE,
                acc_id=acc_id,
                order_market=market,
            )
            if not isinstance(df, pd.DataFrame) or df.empty:
                logger.info("Market %s: ret=%d, no data (%s)", market, ret,
                            df if isinstance(df, str) else "empty")
                continue
            for _, r in df.iterrows():
                deals.append({
                    # Use order_id as deal_id (no deal_id in order records)
                    "deal_id":          str(r.get("order_id",         "")),
                    "order_id":         str(r.get("order_id",         "")),
                    "code":             str(r.get("code",              "")),
                    "stock_name":       str(r.get("stock_name",        "")),
                    "trd_side":         str(r.get("trd_side",          "")),
                    "qty":              float(r.get("dealt_qty",       0)),
                    "limit_pos_price":  float(r.get("price",          0.0)),
                    "real_fill_price":  float(r.get("dealt_avg_price", 0.0)),
                    "create_time":      str(r.get("create_time",       "")),
                    "commission":       0.0,   # enriched below
                    "pnl_hkd":          0.0,   # enriched below
                })
            logger.info("Market %s: %d filled order(s)", market, len(df))

        logger.info("Fetched %d filled order(s) total (%s – %s)",
                    len(deals), start, end)
        enrich_commission_and_pnl(deals)
        return deals

    finally:
        ctx.close()


def enrich_commission_and_pnl(
    new_deals: List[Dict],
    existing_csv: str = FUTU_DEALS_CSV,
) -> None:
    """
    Fill in `commission` and `pnl_hkd` in-place for each deal in new_deals.

    commission: estimated via futu_hk_commission(real_fill_price × qty), stored negative (cost).
    pnl_hkd:   SELL only — (sell_fill − buy_fill) × qty + buy_comm_slice + sell_comm.
               Matched FIFO per stock code using BUYs from the existing CSV then
               from new_deals itself (sorted by create_time).
               BUY deals keep pnl_hkd = 0.0.
    """
    # ── Step 1: calculate commission for all new deals ────────────────────────
    for d in new_deals:
        notional = float(d["real_fill_price"]) * float(d["qty"])
        d["commission"] = -round(futu_hk_commission(notional), 2)

    # ── Step 2: build FIFO buy-queue by replaying entire existing CSV ─────────
    # We must simulate both BUYs and SELLs to arrive at the correct remaining
    # open positions; loading only BUYs would include already-closed positions.
    buy_queue: Dict[str, deque] = defaultdict(deque)

    if os.path.exists(existing_csv) and os.path.getsize(existing_csv) > 0:
        with open(existing_csv, encoding="utf-8") as fh:
            rows = sorted(csv.DictReader(fh), key=lambda r: r.get("create_time", ""))
        for row in rows:
            side = str(row.get("trd_side", "")).upper()
            code = row["code"]
            qty  = float(row.get("qty", 0) or 0)
            if side == "BUY":
                fill = float(row.get("real_fill_price") or row.get("price", 0) or 0)
                buy_queue[code].append({
                    "qty":        qty,
                    "price":      fill,
                    "commission": float(row.get("commission", 0) or 0),
                })
            elif side == "SELL":
                # Consume FIFO to track remaining open positions
                remaining = qty
                q = buy_queue[code]
                while remaining > 0 and q:
                    head = q[0]
                    take = min(remaining, head["qty"])
                    head["qty"] -= take
                    if head["qty"] <= 0:
                        q.popleft()
                    remaining -= take

    # Also enqueue BUY deals from the current batch (sorted by time so BUYs precede SELLs)
    for d in sorted(new_deals, key=lambda x: x["create_time"]):
        if str(d.get("trd_side", "")).upper() == "BUY":
            buy_queue[d["code"]].append({
                "qty":        float(d["qty"]),
                "price":      float(d["real_fill_price"]),
                "commission": float(d["commission"]),
            })

    # ── Step 3: match SELLs to BUYs (FIFO) and compute pnl_hkd ───────────────
    for d in sorted(new_deals, key=lambda x: x["create_time"]):
        if str(d.get("trd_side", "")).upper() != "SELL":
            continue

        sell_qty   = float(d["qty"])
        sell_price = float(d["real_fill_price"])
        sell_comm  = float(d["commission"])
        code       = d["code"]
        queue      = buy_queue[code]

        if not queue:
            logger.warning("No matching BUY found for SELL %s %s — pnl_hkd set to 0.0", code, d.get("deal_id"))
            continue

        remaining = sell_qty
        weighted_buy_price = 0.0
        buy_comm_slice     = 0.0

        while remaining > 0 and queue:
            head = queue[0]
            take = min(remaining, head["qty"])
            frac = take / head["qty"]

            weighted_buy_price += head["price"] * take
            buy_comm_slice     += head["commission"] * frac

            head["qty"] -= take
            if head["qty"] <= 0:
                queue.popleft()
            remaining -= take

        if remaining > 0:
            logger.warning("Partial BUY match for SELL %s %s (%.0f shares unmatched) — pnl_hkd may be understated",
                           code, d.get("deal_id"), remaining)

        matched_qty  = sell_qty - remaining
        avg_buy_price = weighted_buy_price / matched_qty if matched_qty else 0.0
        gross         = (sell_price - avg_buy_price) * matched_qty
        d["pnl_hkd"]  = round(gross + buy_comm_slice + sell_comm, 2)

    logger.info("Enriched %d deal(s) with commission and pnl_hkd", len(new_deals))


def save_deals(deals: List[Dict], path: str = FUTU_DEALS_CSV) -> None:
    """Append deals to CSV, skipping rows with duplicate deal_id."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Load existing deal_ids to avoid duplicates
    existing_ids: set = set()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                existing_ids.add(row.get("deal_id", ""))

    new_rows = [d for d in deals if str(d["deal_id"]) not in existing_ids]
    if not new_rows:
        logger.info("No new deals to append (all already in %s).", path)
        return

    needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=_DEAL_FIELDS, extrasaction="ignore")
        if needs_header:
            w.writeheader()
        w.writerows(new_rows)

    logger.info("Appended %d new deal(s) to %s", len(new_rows), path)


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(
        description="Fetch FUTU SIMULATE deal history and save to futu_deals.csv."
    )
    ap.add_argument("--start",   default=None, metavar="YYYY-MM-DD",
                    help="Start date (default: 30 days ago)")
    ap.add_argument("--end",     default=None, metavar="YYYY-MM-DD",
                    help="End date (default: today)")
    ap.add_argument("--days",    type=int, default=None, metavar="N",
                    help="Shorthand: last N days (overrides --start/--end)")
    ap.add_argument("--out",     default=FUTU_DEALS_CSV, metavar="PATH",
                    help=f"Output CSV path (default: {FUTU_DEALS_CSV})")
    ap.add_argument("--host",    default=FUTU_HOST)
    ap.add_argument("--port",    type=int, default=FUTU_PORT)
    ap.add_argument("--dry-run", action="store_true",
                    help="Fetch and print without saving")
    args = ap.parse_args()

    today = datetime.now().strftime("%Y-%m-%d")
    if args.days:
        start = (datetime.now() - timedelta(days=args.days)).strftime("%Y-%m-%d")
        end   = today
    else:
        start = args.start or (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        end   = args.end   or today

    print(f"Fetching SIMULATE deals {start} → {end} from {args.host}:{args.port}")

    try:
        deals = fetch_deals(start=start, end=end, host=args.host, port=args.port)
    except Exception as exc:
        print(f"ERROR: {exc}")
        print("\nMake sure FUTU OpenD is running and reachable at "
              f"{args.host}:{args.port}.")
        print("If using the remote CVM's OpenD, set up a tunnel first:")
        print("  ssh -L 12321:127.0.0.1:12321 ubuntu@43.129.77.145 -N &")
        sys.exit(1)

    if not deals:
        print("No deals found.")
        return

    print(f"\nFetched {len(deals)} deal(s):\n")
    print(f"  {'time':<22} {'code':<14} {'side':<5} {'qty':>8} {'limit':>10} {'fill':>10} {'commission':>12} {'pnl_hkd':>10}")
    print("  " + "-" * 97)
    for d in sorted(deals, key=lambda x: x["create_time"]):
        print(f"  {d['create_time']:<22} {d['code']:<14} {d['trd_side']:<5} "
              f"{d['qty']:>8.0f} {d['limit_pos_price']:>10.4f} {d['real_fill_price']:>10.4f} "
              f"{d['commission']:>12.2f} {d['pnl_hkd']:>10.2f}")

    if args.dry_run:
        print("\n--dry-run: not saved.")
        return

    save_deals(deals, path=args.out)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    _main()
