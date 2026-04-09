# Fat Finger Strategy — Optimization Plan - V1.1

**Date**: 2026-04-09
**Based on**: Paper trading (2026-03-23 ~ 2026-04-08) vs FUTU simulate trading comparison

## 1. Problem Statement

### 1.1 
> The fill rate in FUTU simulate account is much less than expected(current <12% vs expected 25%~35%)

### 1.2 
> Tier S(CAGR >3000%)/A(CAGR 1000%-3000%) stocks's backtest edge (high frequency × high WR) doesn't translate to simulate account

### 1.3
>Tier D (CAGR < 200%) stocks contributes most loss in the tradings

## 2. Root Cause Analysis

### 2.1 Low-Fill-Rate (16 FUTU fills / 137 paper signals = 11.7%)

**Evidence summary**

| Metric | Paper Engine | FUTU Simulate | Backtest Screener |
|--------|:---:|:---:|:---:|
| Fill assumption | Instant guaranteed at `entry_price` | LIMIT order, queue-dependent | `bar_low ≤ limit → filled` on 1-min OHLC |
| Effective fill rate | 100% (by design) | **11.7%** | 56–86% (`real_fraction`) |
| Trades 03-23→04-08 | 137 | 16 BUYs | — |

#### RC-1: OHLC-bar fill model systematically overstates fillability

The backtest screener (`hit_rate_screener.py`) counts a fill whenever `bar_low ≤ limit_price` on a 1-min bar. This is the industry-standard OHLC assumption, but it carries three known biases that compound in fast-recovering shock strategies:

1. **No queue priority**: the assumption that *any* touch of the limit level equals a fill ignores that real exchanges match orders by price-time priority. A limit BUY submitted *after* the bar opens is behind all resting orders at that level.
2. **Sub-bar timing invisible**: a 1-min bar that ticks down to the limit for 2 seconds then rebounds spends 97% of the bar above the limit — but the OHLC model scores it as a guaranteed fill.
3. **Infinite liquidity at limit**: the model assumes the full desired quantity fills at the exact limit price. In reality, for small-cap HK stocks (many Tier S/A names), the depth at the shock low may be only a few lots.

The screener reports `real_fraction` of 72–86% for Tier S/A stocks. Actual FUTU simulate fills for those tiers: **0–4.5%**. The OHLC model overstates fillability by **~20×** for the highest-frequency shock stocks.

#### RC-2: Paper engine assumes instant, guaranteed fills — no limit order simulation

The paper engine (`position_manager.py:open_position`) creates a `PaperPosition` the instant `on_bar()` returns a `SignalEvent`. There is no limit order queue, no fill delay, no partial fill. The position opens at the computed `entry_price = shock_low × (1 + ENTRY_ALPHA)` and begins tracking P&L immediately.

Median paper hold times are 2–4 seconds (1–2 bars). This means:
- Paper detects shock on bar *t*, opens position, and closes (stop or TP) on bar *t+1* or *t+2*.
- The entire trade lifecycle happens within the duration of a single bar window.
- For FUTU, the limit BUY is placed async via `FutuSimulateTrader.on_open()` — the order may still be resting when the paper engine has already closed the position.

This creates a fundamental asymmetry: **paper PnL includes trades that FUTU never had a chance to fill**.

#### RC-3: FUTU simulate limit order mechanics penalize fast-recovering shocks

`FutuSimulateTrader._place_limit_order()` submits `OrderType.NORMAL` (LIMIT) at the signal's entry price, tick-rounded via HKEX tick table. Evidence from actual fills:

| Fill metric | Value |
|---|---|
| FUTU BUY orders that filled | 16 |
| Average limit-to-fill gap | -0.15% (fill slightly below limit — price improvement) |
| Signal-to-order latency | 0–3 seconds (essentially instant) |

The latency is not the bottleneck. The issue is structural: FUTU simulate's matching engine only fills limit orders when the real market price crosses the limit level *while the order is active*. For shocks that recover within 1–2 bars (which is the defining characteristic of Tier S/A fat fingers), the fill window is extremely narrow.

#### RC-4: Capital guards + burst signals create order suppression

On high-signal days, the `CapitalManager.can_open()` guards suppress FUTU order submission:

| Date | Paper trades | Max concurrent | Capital guard active? |
|------|:---:|:---:|:---:|
| 03-23 | 48 | ~15 | Yes — `max_positions=10` breached |
| 03-24 | 26 | ~2 | Unlikely |
| 03-27 | 15 | ~4 | Unlikely |

The paper engine processes bars synchronously — positions open and close within 1–2 bars, so 48 trades can happen sequentially even with `max_positions=10`. But FUTU orders are asynchronous: a pending unfilled BUY still consumes capital reservation (`CapitalManager.reserve()`), preventing new signals from being submitted. On burst days, this creates a **cascading suppression effect**: early (often lower-quality opening-bar) signals block later (often higher-quality) signals.

#### RC-5: ENTRY_ALPHA = 0.3% is too thin for limit order viability

The entry price formula is `shock_low × 1.003` — only 0.3% above the extreme low of the shock window. With HKEX tick rounding, the actual limit price can be at or below the shock bar's low. For a stock recovering from a fat finger:
- The price must come back DOWN to the limit level after the shock bar completes.
- If the shock low was the genuine bottom, the price has already moved up by the time the FUTU order posts.
- A 0.3% buffer above the exact low provides almost no margin for fill.

**Quantitative framing**: entry-to-stop risk is uniformly ~0.5% across all tiers. The TP is 4× risk = ~2.0%. This means the strategy is trying to catch a 2% rebound by placing a limit order 0.3% above the exact bottom — a very aggressive bid that works in OHLC backtest but rarely fills in practice.

#### Summary: Root Cause Decomposition

| Root Cause | Contribution to fill gap | Fixable? |
|---|---|---|
| RC-1: OHLC fill assumption overstates by ~20× | **Primary** — sets wrong expectations | Partially (use tick data for backtest) |
| RC-2: Paper engine guaranteed fills | **Primary** — inflates paper trade count | Yes (add limit order sim to paper) |
| RC-3: FUTU simulate matching mechanics | Moderate | No (exchange behavior) |
| RC-4: Capital guard suppression on burst days | Moderate on peak days | Yes (smarter order queuing) |
| RC-5: ENTRY_ALPHA too thin | Contributing | Yes (widen alpha, accept lower R:R) |
