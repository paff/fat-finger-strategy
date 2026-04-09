"""
Paper Trading Framework — CLI Entry Point

Usage
-----
  source .venv/bin/activate

  # Run all registered strategies (fat finger by default):
  python -m paper_trading.run

  # Validate subscription plan without connecting:
  python -m paper_trading.run --dry-run

  # Use custom watchlist CSVs for fat finger:
  python -m paper_trading.run \\
      --ff-subscription path/to/historical_all.csv \\
      --ff-watchlist    path/to/screener_results.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime


def _setup_logging(log_dir: str) -> None:
    os.makedirs(log_dir, exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    fp  = os.path.join(log_dir, f"paper_trading.{ts}.log")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    fh = logging.FileHandler(fp, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s %(name)-28s %(levelname)-8s %(message)s"))
    root.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", "%H:%M:%S"))
    root.addHandler(sh)
    logging.info("Log: %s", fp)


def _dry_run(args: argparse.Namespace) -> None:
    from paper_trading.strategies.fat_finger import FatFingerStrategy
    from paper_trading.config import SLOT_BUDGET

    print("\n=== DRY RUN — Subscription Plan ===\n")
    strat = FatFingerStrategy(
        subscription_csv=args.ff_subscription,
        trading_csv=args.ff_watchlist,
    )
    k1m   = strat.k1m_codes
    quote = strat.quote_codes
    total = len(k1m) + len(quote)
    print(f"Strategy         : {strat.name}")
    print(f"K_1M codes       : {len(k1m)}")
    print(f"QUOTE codes      : {len(quote)}")
    print(f"Total slots      : {total} / {SLOT_BUDGET}")
    status = "OK" if total <= SLOT_BUDGET else "OVER BUDGET"
    print(f"Budget status    : {status}")
    print(f"\nTop 10 trading codes:")
    for i, (code, W) in enumerate(list(strat._trading_wl.items())[:10], 1):
        print(f"  {i:2d}. {code}  W={W}min")
    print("\n(dry run complete — no FUTU connection made)\n")


def main() -> None:
    from paper_trading.config import LOG_DIR
    from paper_trading.strategies.fat_finger import (
        FatFingerStrategy,
        SUBSCRIPTION_CSV,
        TRADING_CSV,
    )

    parser = argparse.ArgumentParser(description="Paper Trading Runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print subscription plan and exit.")
    parser.add_argument("--ff-subscription", default=SUBSCRIPTION_CSV, metavar="CSV",
                        help="Fat finger broad subscription universe CSV.")
    parser.add_argument("--ff-watchlist", default=TRADING_CSV, metavar="CSV",
                        help="Fat finger active trading watchlist CSV.")
    parser.add_argument("--hsi-threshold", type=float,
                        default=None,  # resolved after config import below
                        metavar="PCT",
                        help="HSI intraday drop threshold (%%); block entries when HSI is down "
                             "more than this from open. Set to 0 to disable (default: "
                             "HSI_FILTER_THRESHOLD_PCT env var or 1.5).")
    parser.add_argument("--simulate-orders", action="store_true",
                        help="Also send SIMULATE limit orders to FUTU OpenD "
                             "so fills appear in the FUTU deal history.")
    parser.add_argument("--sim-qty", type=int, default=100, metavar="N",
                        help="Shares per simulate order when capital manager is OFF (default 100).")

    # Capital management (all optional; omit to run without capital tracking)
    cap_grp = parser.add_argument_group("capital management (optional)")
    cap_grp.add_argument("--capital", type=float, default=None, metavar="HKD",
                         help="Initial capital in HKD.  Activates capital management "
                              "and fixed-fractional position sizing.")
    cap_grp.add_argument("--max-positions", type=int, default=10, metavar="N",
                         help="Max concurrent open positions across all strategies (default 10).")
    cap_grp.add_argument("--risk-pct", type=float, default=1.0, metavar="PCT",
                         help="Percent of available capital at risk per trade (default 1.0).")
    cap_grp.add_argument("--max-exposure-pct", type=float, default=90.0, metavar="PCT",
                         help="Max total open notional as percent of initial capital (default 50.0).")

    kelly_grp = parser.add_argument_group(
        "Kelly Criterion sizing (requires --capital)"
    )
    kelly_grp.add_argument("--kelly", action="store_true",
                           help="Enable Kelly Criterion dynamic position sizing.")
    kelly_grp.add_argument("--kelly-fraction", type=float, default=0.5, metavar="F",
                           help="Safety multiplier on full Kelly (default 0.5 = half-Kelly).")
    kelly_grp.add_argument("--kelly-min-trades", type=int, default=20, metavar="N",
                           help="Trades needed before Kelly activates; uses fixed risk until then (default 20).")
    kelly_grp.add_argument("--kelly-lookback", type=int, default=50, metavar="N",
                           help="Rolling window of recent trades used to compute Kelly (default 50).")
    kelly_grp.add_argument("--kelly-max-risk", type=float, default=5.0, metavar="PCT",
                           help="Absolute cap on Kelly risk fraction, percent (default 5.0).")

    args = parser.parse_args()

    # Resolve HSI threshold default after config is importable
    if args.hsi_threshold is None:
        from paper_trading.config import HSI_FILTER_THRESHOLD_PCT
        args.hsi_threshold = HSI_FILTER_THRESHOLD_PCT

    _setup_logging(LOG_DIR)

    if args.dry_run:
        _dry_run(args)
        return

    from paper_trading.session import PaperTradingSession

    from paper_trading.config import MAX_POSITION_LOSS_PCT
    session = PaperTradingSession(
        round_trip_cost=0.0037,
        time_stop_bars=240,
        max_loss_pct=MAX_POSITION_LOSS_PCT,
        hsi_threshold_pct=args.hsi_threshold,
    )
    session.add(
        FatFingerStrategy(
            subscription_csv=args.ff_subscription,
            trading_csv=args.ff_watchlist,
        )
    )
    if args.hsi_threshold > 0:
        logging.info("HSI trend filter: threshold=%.1f%%", args.hsi_threshold)
    else:
        logging.info("HSI trend filter: DISABLED")

    trader = None
    cm = None

    # Connect simulate trader first (before CapitalManager) so we can read the
    # FUTU account balance and use it as initial_capital.
    if args.simulate_orders:
        from data.connectors.futu_simulate_trader import FutuSimulateTrader
        from paper_trading.config import FUTU_HOST, FUTU_PORT, FUTU_RSA_FILE
        trader = FutuSimulateTrader(
            host=FUTU_HOST,
            port=FUTU_PORT,
            rsa_file=FUTU_RSA_FILE,
            default_qty=args.sim_qty,
        )
        if not trader.connect():
            logging.error("FutuSimulateTrader failed to connect — aborting.")
            return
        session.set_trader(trader)
        logging.info(
            "Simulate orders ENABLED (default_qty=%d; overridden by capital manager when active).",
            args.sim_qty,
        )

        # Override --capital with the actual FUTU SIMULATE cash so that position
        # sizing stays within what FUTU can fill (cash, not total_assets).
        if args.capital is not None:
            futu_balance = trader.get_cash_balance()
            if futu_balance is not None:
                logging.info(
                    "Overriding --capital=%.0f with FUTU SIMULATE cash=%.2f",
                    args.capital, futu_balance,
                )
                args.capital = futu_balance
            else:
                logging.warning(
                    "Could not read FUTU SIMULATE cash — keeping --capital=%.0f",
                    args.capital,
                )

    if args.capital is not None:
        if args.kelly and args.capital is None:
            logging.error("--kelly requires --capital. Aborting.")
            return
        from paper_trading.capital_manager import CapitalManager
        cm = CapitalManager(
            initial_capital    = args.capital,
            max_positions      = args.max_positions,
            risk_per_trade_pct = args.risk_pct / 100.0,
            max_exposure_pct   = args.max_exposure_pct / 100.0,
            enable_kelly       = args.kelly,
            kelly_fraction     = args.kelly_fraction,
            kelly_min_trades   = args.kelly_min_trades,
            kelly_lookback     = args.kelly_lookback,
            kelly_max_risk_pct = args.kelly_max_risk / 100.0,
        )
        session.set_capital_manager(cm)
        logging.info(
            "Capital management ENABLED: capital=%.0f  max_pos=%d  "
            "risk=%.1f%%  max_exp=%.0f%%  kelly=%s",
            args.capital, args.max_positions, args.risk_pct, args.max_exposure_pct,
            f"ON (f={args.kelly_fraction} min={args.kelly_min_trades} lb={args.kelly_lookback})"
            if args.kelly else "OFF",
        )

    # Wire FUTU confirmed P&L back to the capital manager so both pnl_paper
    # and pnl_futu are tracked independently.
    if trader is not None and cm is not None:
        trader.set_pnl_callback(cm.record_futu_pnl)
        # When an orphaned position's SELL deal fires, release its reserved
        # capital and update pnl_futu in the capital manager.
        trader.set_orphan_close_callback(cm.release_futu_residual_close)

    session.run()


if __name__ == "__main__":
    main()
