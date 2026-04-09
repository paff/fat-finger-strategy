"""
Paper Trading Framework — HSI Intraday Trend Filter

Blocks new fat-finger entries when the Hang Seng Index is in significant
intraday decline, preventing the strategy from buying into market-wide
sell-offs that look like fat fingers but are real distribution.

Rule (from docs/TROUBLESHOOT.md):
    If HSI is down >threshold_pct% intraday at signal time, skip entry.

Typical usage:
    filter = HsiTrendFilter(threshold_pct=1.5)
    filter.update(open_price=20000, last_price=19600)  # from QUOTE push
    if not filter.is_market_ok():
        return None  # skip signal
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger("pt.hsi_filter")

# FUTU code for the Hang Seng Index
HSI_CODE = "HK.800000"


class HsiTrendFilter:
    """
    Tracks HSI intraday return and gates new entries.

    Behaviour
    ---------
    - Fail-open: if no HSI data has been received yet, is_market_ok() returns
      True so early-session entries are not silently blocked.
    - update() is called by the engine on every HSI QUOTE push.
    - reset() is called at on_session_start() to clear stale data from a
      previous session.
    """

    def __init__(self, threshold_pct: float = 1.5) -> None:
        """
        Parameters
        ----------
        threshold_pct : Positive percentage.  Block entries when HSI intraday
                        return falls below -threshold_pct.  Default 1.5 → block
                        when HSI is down more than 1.5% from its session open.
        """
        if threshold_pct <= 0:
            raise ValueError(f"threshold_pct must be positive, got {threshold_pct}")
        self._threshold_pct  = threshold_pct
        self._open_price: Optional[float] = None
        self._last_price: Optional[float] = None

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, open_price: float, last_price: float) -> None:
        """
        Ingest latest HSI prices from a QUOTE tick.

        Parameters
        ----------
        open_price : Today's session open (FUTU QUOTE field "open_price").
        last_price : Current price (FUTU QUOTE field "last_price").
        """
        if open_price <= 0 or last_price <= 0:
            return
        self._open_price = open_price
        self._last_price = last_price
        logger.debug(
            "HSI update: open=%.1f  last=%.1f  intraday=%.3f%%",
            open_price, last_price, self.intraday_pct,
        )

    def reset(self) -> None:
        """Clear accumulated data.  Call at the start of each session."""
        self._open_price = None
        self._last_price = None

    # ── Query ─────────────────────────────────────────────────────────────────

    @property
    def intraday_pct(self) -> Optional[float]:
        """
        Current HSI intraday return in percent.
        None if no data has been received yet.
        """
        if self._open_price is None or self._last_price is None:
            return None
        return (self._last_price - self._open_price) / self._open_price * 100

    def is_market_ok(self) -> bool:
        """
        True if it is safe to open a new fat-finger entry.

        Returns True when:
          - No HSI data received yet (fail-open — do not block early entries).
          - HSI intraday return >= -threshold_pct (market within tolerance).

        Returns False when:
          - HSI is down more than threshold_pct% from session open.
        """
        pct = self.intraday_pct
        if pct is None:
            return True  # fail-open
        ok = pct >= -self._threshold_pct
        if not ok:
            logger.info(
                "HSI trend filter BLOCKING (intraday=%.2f%% < -%.1f%%)",
                pct, self._threshold_pct,
            )
        return ok
