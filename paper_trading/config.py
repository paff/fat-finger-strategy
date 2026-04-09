"""
Paper Trading Framework — Global Configuration
"""

import os

# ── FUTU connection ───────────────────────────────────────────────────────────
FUTU_HOST = os.getenv("FUTU_HOST", "127.0.0.1")
FUTU_PORT = int(os.getenv("FUTU_PORT", "12321"))
FUTU_RSA_FILE = os.getenv("FUTU_RSA_KEY_FILE", "")

# ── Subscription ──────────────────────────────────────────────────────────────
SLOT_BUDGET = 950  # leave 50 headroom out of FUTU's 1000-slot total
SUBSCRIPTION_BATCH = 100  # codes per subscribe() call
BATCH_SLEEP_SEC = 0.3  # pause between batches

# ── Rolling window ────────────────────────────────────────────────────────────
WARMUP_BARS = 30  # bars fetched at startup via get_cur_kline()
WINDOW_MAXLEN = 300  # deque length per stock (must exceed max TIME_STOP_BARS + max W)

# ── Persistence & logs ────────────────────────────────────────────────────────
_ROOT = "paper_trading"
STATE_FILE = os.path.join(_ROOT, "state", "positions.json")
_CSV_DIR = os.path.join("data", "historical", "csv", "processed")
TRADES_CSV = os.path.join(_CSV_DIR, "trades.csv")
PERF_CSV = os.path.join(_CSV_DIR, "performance.csv")
CAPITAL_CSV = os.path.join(_CSV_DIR, "capital.csv")
LOG_DIR = os.path.join(_ROOT, "logs")

# ── Risk controls ─────────────────────────────────────────────────────────────
# Hard intraday loss cap per position.  If a bar's low falls this far below
# entry price, the position is closed immediately regardless of the structural
# stop — guards against gap-downs that skip past the strategy's stop level.
# Set to 0 to disable.
MAX_POSITION_LOSS_PCT = float(os.getenv("MAX_POSITION_LOSS_PCT", "0.05"))

# ── HSI trend filter ──────────────────────────────────────────────────────────
# Block new entries when HSI intraday return falls below -HSI_FILTER_THRESHOLD_PCT.
# Set to 0 to disable the filter entirely.
HSI_FILTER_THRESHOLD_PCT = float(os.getenv("HSI_FILTER_THRESHOLD_PCT", "1.5"))

# ── Session ───────────────────────────────────────────────────────────────────
STATUS_INTERVAL_SEC = 60

# ── Market hours (HK timezone UTC+8) ─────────────────────────────────────────
# Session auto-stops when local HKT time passes this value.
# HK continuous trading ends 16:00; closing auction ends 16:10.
# Override via env var for other markets, e.g. MARKET_CLOSE_HKT=21:00 for US.
MARKET_CLOSE_HKT = os.getenv("MARKET_CLOSE_HKT", "16:10")

# ── End-of-day wind-down (three phases) ───────────────────────────────────────
# Phase 1: stop all new entries (strategy signals are suppressed).
WIND_DOWN_STOP_ENTRIES_HKT = os.getenv("WIND_DOWN_STOP_ENTRIES_HKT", "15:50")
# Phase 2: cancel any pending FUTU limit/stop orders.
WIND_DOWN_CANCEL_ORDERS_HKT = os.getenv("WIND_DOWN_CANCEL_ORDERS_HKT", "15:55")
# Phase 3: force-close every open paper position at last known price.
WIND_DOWN_FORCE_CLOSE_HKT = os.getenv("WIND_DOWN_FORCE_CLOSE_HKT", "15:58")

# ── Heartbeat watchdog (B3 Disconnection recovery) ───────────────────────────
# If no QUOTE/K_1M received for more than this duration, all positions
# are force-closed as a safety measure (market is blind).
HEARTBEAT_TIMEOUT_MINS = int(os.getenv("HEARTBEAT_TIMEOUT_MINS", "5"))
