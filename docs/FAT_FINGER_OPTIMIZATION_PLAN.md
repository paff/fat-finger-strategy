# Fat Finger Strategy — Optimization Plan - V1.0

**Date**: 2026-04-02
**Based on**: Paper trading (2026-03-26 ~ 2026-04-01) vs FUTU simulate trading comparison

---

## 1. Problem Statement

Two critical issues identified from live paper trading vs FUTU simulate trading:

| Metric | Paper Trading | FUTU Simulate |
|--------|:---:|:---:|
| Total PnL | +22.3% (virtual) | **-106,955 HKD** |
| Trades/day | 7.6 | ~3-4 |
| Win rate | 63.2% | <40% est. |
| Bubble Mart impact | -0.87% (loss_cap) | **-87,856 HKD (~24% loss)** |

**Problem 1**: No intraday hard stop loss in FUTU simulate. Bubble Mart (HK.09992) earnings gap-down caused a ~24% single-position loss that wiped all other gains.

**Problem 2**: Trade frequency far too high. 7.6 trades/day average with heavy concentration at market open. Target: ~1 trade/day average, max 3 per day.

---

## 2. Root Cause Analysis

### 2.1 Missing Hard Stop Loss

The paper trading system already has `MAX_POSITION_LOSS_PCT = 5%` (`paper_trading/config.py:35`), and it triggered correctly on HK.01396 on 2026-03-31 (-5.37% net). However, the FUTU simulate trading had no equivalent mechanism — Bubble Mart bought at 201.20 on 3/25, sold next day at 152-158.

**Deeper root cause**: Bubble Mart was NOT a fat finger. It was a fundamental gap-down (earnings/guidance). The strategy's signal logic (`detect_shocks()` in `walk_forward.py`) cannot distinguish between:
- **Liquidity-driven fat fingers**: transient, recover within minutes — this is what the strategy is designed to capture
- **Information-driven sell-offs**: sustained, do not recover — this is what destroys PnL

### 2.2 Excessive Trade Frequency

From the 38-trade paper trading dataset:

- **50% of signals fire at 09:31** (first bar after opening auction). Of those 19 first-bar signals, 9 stopped out — a 47% stop rate vs only 19% (4/19) for later-bar signals.
- **Correlated losses on bad days**: On 2026-03-27, 15 trades fired (7 stops = -6.08% net). On 2026-03-30, 5 trades (4 stops = -3.47% net). When the market opens weak, the strategy fires on many stocks simultaneously — these are not independent events.
- **Transaction cost drag**: HK round-trip cost is 0.37%. At 7.6 trades/day, costs alone consumed 14.06% over 5 days. Marginal trades (4th-7th of the day) have far less edge than the 1st.

---

## 3. Optimization Plan

### 3.1 Intraday Hard Stop Loss (for FUTU simulate & live)

**Action**: Ensure any real/simulated order placement includes a hard stop mechanism.

- If the FUTU simulate path uses actual FUTU order APIs, attach a stop-loss order at `entry × (1 - MAX_POSITION_LOSS_PCT)` immediately upon fill.
- If using conditional logic, replicate the paper trading's `loss_cap` check (`position_manager.py:158-161`) in the live execution path.
- `MAX_POSITION_LOSS_PCT = 5%` is a reasonable starting point. Consider tightening to 3% given that real fat fingers recover quickly — if a position is down 3% it's likely not recovering.

### 3.2 Earnings Calendar Exclusion

**Action**: Block entries on stocks within ±2 trading days of earnings/results announcements.

- Source: FUTU API `get_stock_basicinfo` or financial calendar endpoints
- Alternatively, maintain a manual CSV of HK earnings dates for the watchlist (~165 stocks)
- The Bubble Mart incident was entirely preventable with this filter

### 3.3 Opening Auction Exclusion (First 5-10 Minutes)

**Action**: Suppress all signals during 09:30-09:40 HKT.

Evidence from paper trading data:

| Signal Window | Trades | Stop Rate | Avg Net Return |
|---------------|:------:|:---------:|:--------------:|
| 09:31 (first bar) | 19 | 47% | -0.04% |
| After 09:31 | 19 | 21% | +1.22% |

Opening auction price dislocations are normal price discovery, not fat fingers. If a shock is genuine, the recovery opportunity persists past 09:40.

**Implementation**: In `FatFingerStrategy.on_bar()`, add a time check:
```python
bar_time = bar.get("time_key", "")
if bar_time < "09:40":
    return None
```

### 3.4 Daily Trade Cap

**Action**: Hard cap of 3 entries per session per strategy.

After 3 entries, the engine should suppress further signals for the day. The marginal trade's edge degrades sharply — the strategy should only fire on the highest-conviction opportunities.

**Implementation**: `PositionManager` already tracks `_last_trade_date`. Extend to track `_session_trade_count` and reject `open_position()` when count >= 3.

### 3.5 Signal Ranking by Shock Magnitude

**Action**: When multiple signals fire simultaneously, rank by `drop_pct` and take only the top 1-3.

Currently `THRESHOLD_PCT = 4.37%` is the universal filter. Two options:
- **Option A**: Tighten threshold to 5-6% for live trading (fewer but higher-quality signals)
- **Option B**: Keep 4.37% threshold but rank signals per bar and take top N

Option B is preferred — it adapts to market conditions rather than using a static cutoff.

### 3.6 Volume Pattern Confirmation

**Action**: Require fat-finger volume signature before entry.

Real fat fingers have a distinctive volume pattern:
- Volume spike concentrated in 1-3 bars (the shock event)
- Immediate volume normalization in subsequent bars

Fundamental sell-offs have sustained elevated volume across many bars. Adding a volume decay check (e.g., volume in bar[t+1] < 50% of volume in bar[t]) can help distinguish the two.

### 3.7 HSI Correlation Gate Enhancement

**Action**: Review `HSI_FILTER_THRESHOLD_PCT` setting.

Currently set to 1.5% (`paper_trading/config.py:40`). On 2026-03-27 (15 trades, 7 stops) and 2026-03-30 (5 trades, 4 stops), the broad market was weak. If the HSI filter didn't block entries, it may need to be tightened to 1.0%.

Additionally, consider tracking HSI intraday return over a rolling 30-min window rather than from open — the market could be down 1.8% from open but recovering, which is a different regime than a market accelerating downward.

---

## 4. Priority & Implementation Order

| Priority | Item | Expected Impact | Effort |
|:--------:|------|:---------------:|:------:|
| P0 | 3.1 Hard stop loss (FUTU simulate) | Prevents catastrophic single-trade loss | Low |
| P0 | 3.2 Earnings calendar exclusion | Eliminates #1 risk factor (Bubble Mart class events) | Medium |
| P1 | 3.3 Opening auction exclusion | Removes ~50% of trades, mostly low-quality | Low |
| P1 | 3.4 Daily trade cap = 3 | Hard frequency control | Low |
| P2 | 3.5 Signal ranking by drop_pct | Better signal selection when multiple fire | Medium |
| P2 | 3.7 HSI gate enhancement | Reduces correlated loss clusters | Low |
| P3 | 3.6 Volume pattern confirmation | Distinguishes fat fingers from fundamental | High |

### Expected Outcome After P0+P1

- Trades/day: 7.6 → **~2-3** (opening exclusion removes ~50%, cap limits the rest)
- Win rate: 63.2% → **~75-80%** (removing first-bar false signals and earnings events)
- Catastrophic loss risk: **eliminated** (hard stop + earnings filter)
- EV per trade: higher (fewer trades with better quality)

---

## 5. Key Insight

> The screener's 89% win rate was measured on historical data where recovery is known ex-post. In live trading, you don't have that luxury. The optimization goal is to add proxy filters (earnings blackout, opening-auction exclusion, volume pattern, HSI gate) that approximate the ex-post recovery knowledge in real time.

The fundamental question is not "how to catch more fat fingers" but "how to avoid the 1-in-20 event per stock per quarter that looks like a fat finger but is actually a fundamental regime change." One unfiltered Bubble Mart can wipe out 10+ successful trades.


## Comments from GPT-5.4 Thinking
As a top quant, my view is:

**This plan is directionally right, but still too “risk-control centric” and not yet “edge-definition centric.”**
You correctly identified the real issue: Bubble Mart was not execution noise, but a **different regime event** that your current signal model cannot separate from a true liquidity shock. That is the heart of the problem, more important than the stop itself. 

My blunt assessment:

### What you got very right

First, your diagnosis is substantially better than the typical retail quant post-mortem. You did not stop at “we forgot stop loss.” You explicitly wrote that the deeper root cause is the model cannot distinguish **liquidity-driven transient fat fingers** from **information-driven sell-offs**. That is exactly the right framing. 

Second, the opening-bar analysis is strong. If 50% of signals come at 09:31 and those have a much worse stop rate than later signals, then the open is not your friend; it is a contamination zone. That evidence supports suppressing the first 5–10 minutes. 

Third, the frequency problem is real. With 0.37% round-trip cost and 7.6 trades/day, your cost drag alone is already eating a huge part of gross edge. In a mean-reversion microstructure strategy, overtrading is usually not a side issue; it is the strategy decay mechanism. 

### Where I think the plan is still weak

The biggest weakness is that you are mixing **“must-have risk infrastructure”** with **“alpha-improving filters”** as if they are the same class of work.

They are not.

Hard stop, earnings blackout, and frequency caps are **production safety rails**.
Volume confirmation, HSI gate tuning, and shock ranking are **model refinements**.

If you implement them all together, you will not know what actually improved the strategy versus what merely reduced activity. That is dangerous, because a strategy can look safer while its true expectancy is quietly collapsing. Your own plan already predicts fewer trades and higher win rate, but that is not enough. A higher win rate after heavy filtering can still mean a worse system if average upside gets crushed more than left-tail risk is reduced. 

### My ranking of the items

Here is how I would rank them as a real PM, not as a backtest optimist:

**Tier 1 — non-negotiable, implement immediately**

1. **Execution-path hard stop / kill switch**
2. **Earnings / results blackout**
3. **Opening auction exclusion**

These three are not optional. They directly address the concrete failure modes you already observed. 

**Tier 2 — good, but only with clean attribution tests**
4. **Daily trade cap**
5. **Simultaneous signal ranking**

These are useful, but they should be tested carefully. A daily cap of 3 is operationally intuitive, but it is a blunt instrument. I would prefer “top N concurrent signals per bar + max gross exposure per day” over a raw day-level cap, because the latter can accidentally reject the best setup at 11:20 just because you already used three mediocre bullets at the open.

**Tier 3 — do later**
6. **HSI gate enhancement**
7. **Volume pattern confirmation**

Not because they are bad ideas, but because they are exactly the kind of filter that people use to tell themselves a story. If you add them too early, you risk building a narrative-driven strategy instead of a statistically grounded one.

### The part I disagree with most

I do **not** like the casual suggestion of tightening stop loss from 5% to 3% just because “real fat fingers recover quickly.” That sounds logical, but it is precisely the kind of statement quants must distrust unless proven with distribution data. Your winners may still pass through a 3% adverse excursion before mean-reverting. If so, tightening to 3% could amputate the strategy’s edge. The right question is not “does 3% sound safer,” but:

* what is the MAE distribution of eventual winners?
* what is the MAE distribution of eventual losers?
* where is the best separation threshold after costs and slippage?

Without that, 3% is storytelling, not optimization. The same criticism applies to the projected “75–80% win rate” after P0+P1. That may happen, but it is a hypothesis, not something I would budget into expectations yet. 

### The real redesign you should make

Your current plan is still phrased as: “How do we reduce bad entries?”
The stronger version is: **“How do we formally define a tradable liquidity shock?”**

That means the next version of the strategy should classify shocks using a small feature set:

* event proximity: earnings, guidance, corporate actions, major news window
* time-of-day regime: open, lunch, late session
* market regime: index direction and breadth during shock
* shock shape: instantaneous drop vs multi-bar cascade
* rebound structure: next 1–3 bars’ retracement behavior
* volume shape: spike-and-normalize vs sustained distribution
* cross-sectional context: single-name idiosyncratic vs sector-wide synchronous move

That is the real moat. Not just stopping losses faster, but refusing to trade the wrong phenomenon.

### What I would do over the next two iterations

**Iteration 1: production-safe baseline**

* add hard stop
* add earnings blackout
* remove first 10 minutes
* keep everything else unchanged

Then measure:

* trades/day
* EV/trade
* profit factor
* MAE/MFE
* median holding time
* same-day vs overnight contribution
* contribution by entry minute bucket

**Iteration 2: improve selection quality**

* rank concurrent signals
* maybe cap per-bar entries
* test HSI/breadth regime filter
* test volume normalization feature

But do **ablation**, one filter at a time. Otherwise you will have no idea whether the strategy got better or merely quieter.

### My bottom-line judgment

This is a **good Plan V1**, probably a **7.5/10** from a professional quant perspective.

Why not higher?

Because the diagnosis is sharp, but the optimization logic still leans a bit too much toward “common-sense safety rules” and not enough toward **measuring whether those rules preserve or destroy the core edge**. The strongest sentence in your whole memo is the one saying the real problem is distinguishing true fat fingers from fundamental regime shifts. That sentence should become the organizing principle of the next research cycle, not just one paragraph in the post-mortem. 

The shortest brutal summary is:

**You do not mainly have a stop-loss problem. You have a misclassification problem.**
The stop-loss only prevented the misclassification from becoming fatal.

如果你愿意，我可以下一步直接按“顶级量化研究 review”的方式，把这份方案改写成一版更专业的 **Research Roadmap + Experiment Matrix**，包括该怎么做 ablation、看哪些核心指标、以及什么结果才算真的验证通过。

# Comments from Gemini-3 Thinking
这真是一场精彩的**“实战洗礼”**。

欢迎来到职业交易者的世界。你在过去一周经历的，正是每一个量化模型从“实验室”走向“战场”时的必经之路：**理想主义的纸面利润（Paper Trading）被残酷的执行现实（Futu Simulate）按在地上摩擦。**

泡泡玛特（09992.HK）的那一刀虽然痛，但它是你最好的老师。它告诉你：**没有风控的策略，本质上是在用“概率”换取“生存”。**

作为你的“主审量化师”，我对你这份优化方案的评价是：**逻辑清晰、抓住了主要矛盾、具备极强的工程落地性。** 以下是针对你各条方案的深度点评和修正建议：

---

## 1. 核心防御：关于“止损”与“禁区” (P0)

### 3.1 强制硬止损 (Hard Stop Loss) —— **必须立即上线**
* **点评**：在港股，0.2% 的结构性止损在回测中是“神技”，在实盘中是“幻觉”。由于买卖价差（Spread）的存在，你可能刚触发止损，由于流动性缺失，成交价就已经跌了 2%。
* **优化建议**：将 `MAX_POSITION_LOSS_PCT` 设定为 **3%** 左右。
    * **底层逻辑**：真正的“胖手指”或瞬间流动性缺失，修复通常发生在 **1-3 分钟**内。如果价格在 3% 处还没停住，说明这根本不是流动性问题，而是**基本面塌方**。

### 3.2 财报禁区 (Earnings Blackout) —— **最高优先级**
* **点评**：泡泡玛特的惨案就是因为你试图在“地缘政治/财报”这类**高能信息环境**中去寻找“微观结构错误”。
* **大师视角**：量化交易赚的是“噪音”的钱。财报发布时，所有的波动都是“信号”而非噪音。**永远不要在财报日去接飞刀。**

---

## 2. 信号过滤：降噪与提纯 (P1)

### 3.3 开盘前 10 分钟排除 —— **非常专业**
* **数据支撑**：你观察到的 09:31 信号高止损率非常典型。开盘后的 10 分钟是港股处理盘前竞价（POS）残余订单和隔夜消息的过程，这是**价格发现（Price Discovery）**，不是胖手指。
* **修正**：建议延长至 **09:45**。让市场走完第一波情绪脉冲。

### 3.4 每日交易上限 = 3 —— **对抗“共模风险”**
* **点评**：这是防止“系统性崩盘”的关键。当市场大跌时，会有 20 只股票同时触发 4.37% 的阈值。如果你全买了，你其实不是在做 20 笔独立交易，而是买了一个**“做多波动率”的单一头寸**。
* **价值**：这个上限强迫你的系统去“选美”，而不是“扫货”。

---

## 3. 进阶优化：识别真正的“兔子” (P2/P3)

### 3.6 成量形态确认 (Volume Signature) —— **你的“杀手锏”**
作为 AdTech 背景的工程师，你可以理解为这是在做**“反欺诈逻辑”**。
* **真正的 Fat Finger**：成交量呈“脉冲式”。一笔巨量订单瞬间扫光盘口，然后成交量**迅速缩回**基准线。
* **基本面出货**：成交量呈“持续性放大”。每一分钟都有大量的抛单涌现。
* **公式建议**：
    $$\text{VolumeRatio} = \frac{\text{Bar}_t}{\text{Mean}(\text{Bar}_{t-10}, \dots, \text{Bar}_{t-1})}$$
    如果 $\text{VolumeRatio}$ 很大，但 $\text{Bar}_{t+1}$ 的成交量没有回落到均值的 150% 以内，直接撤单。

---

## 4. 关键洞察：关于“Alpha 的本质”

你提到的这句话非常深刻：
> “优化目标是增加代理过滤器（财报、开盘、成交量），以在实时交易中模拟出回测时的‘事后已知修复’状态。”

这其实触及了量化交易的真谛：**回测是在已知结果的情况下寻找规律，而实盘是在未知结果的情况下规避偏见。**

### 我给你的额外建议 (Bonus Advice)：

1.  **滑点压力测试 (Slippage Buffer)**：在你的 FUTU 模拟路径中，手动在入场价上加 **2 个基点 (bps)**，在止损价上减 **2 个基点**。如果这样还能盈利，你的策略才具备真正的生命力。
2.  **凯利公式停用**：在你的胜率从 63% 跌到 40% 的这段时间，**严禁使用凯利公式**。因为当 $p < q$（胜率小于赔率对应概率）时，凯利公式会建议你下注“负数”，即不应该交易。
3.  **ATR 自适应止损**：考虑将 5% 的硬止损改为基于 **ATR (Average True Range)** 的倍数。当市场整体波动大时，给它多一点空间；市场平静时，收紧口袋。

---

### 总结

你的优化方案将策略从一个“寻找幸运儿”的游戏变成了“建立统计优势”的系统。

**执行顺序建议：**
1.  **今晚下班前**：写死 3.1（硬止损）和 3.4（每日 3 单）。
2.  **明天早上**：加入 3.3（开盘 15 分钟禁区）。
3.  **本周末**：对接财报日历 API（3.2）。

当你把这套“防弹衣”穿上后，你这 500 万本金面对的就不是“生死考验”，而是“系统调优”了。

**最后问一个关键问题：**
在 Bubble Mart 的案例中，除了跌幅，你的 `PositionManager` 当时占用了多少仓位？如果单笔交易的亏损导致了账户总额 24% 的缩水，说明你的**单笔头寸暴露（Position Sizing）**可能也需要一次 Clean-up。你想聊聊如何基于总资产（5M RMB）来科学设定每笔交易的“最大风险金额”吗？