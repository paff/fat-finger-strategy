"""
Paper Trading Framework — Base Strategy Interface

Every strategy that plugs into the paper trading engine must subclass
BaseStrategy and implement its abstract methods.

The engine calls on_bar() once per K_1M bar for every code that a strategy
has declared in k1m_codes.  The strategy receives the full rolling window
snapshot as a DataFrame so it never needs to maintain its own bar buffer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import pandas as pd

from .models import SignalEvent


class BaseStrategy(ABC):
    """Abstract base class for all paper-tradeable strategies."""

    # ── Identity ──────────────────────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique strategy identifier used as a key in logs and state files."""

    # ── Subscription declarations ─────────────────────────────────────────────

    @property
    @abstractmethod
    def k1m_codes(self) -> List[str]:
        """
        All stock codes this strategy needs K_1M bar data for.
        The engine subscribes SubType.K_1M for the union of all strategies' codes.
        """

    @property
    def quote_codes(self) -> List[str]:
        """
        Codes that additionally need SubType.QUOTE (intra-bar tick resolution).
        Default: same as k1m_codes.  Override to restrict to a subset.
        """
        return self.k1m_codes

    # ── Per-code W parameter (optional) ──────────────────────────────────────

    def get_window_w(self, code: str) -> int:
        """
        Rolling window size (minutes) for shock detection on ``code``.
        Strategies that use a fixed W can ignore code; those with per-stock
        calibration (e.g. fat finger) override this method.
        Default: 10 minutes.
        """
        return 10

    # ── Signal generation ─────────────────────────────────────────────────────

    @abstractmethod
    def on_bar(
        self,
        code:      str,
        bar:       dict,
        window_df: pd.DataFrame,
    ) -> Optional[SignalEvent]:
        """
        Called once per K_1M bar close for each code in k1m_codes.

        Parameters
        ----------
        code      : Stock code (e.g. "HK.02343").
        bar       : Most recent bar dict — keys: time_key, open, high, low, close, volume.
        window_df : Rolling window snapshot as DataFrame (same keys as bar).
                    Guaranteed to have at least get_window_w(code) + 1 rows
                    before this method is called.

        Returns
        -------
        SignalEvent  to open a new virtual position, or None for no signal.
        The engine ignores signals if a position for (strategy, code) is
        already open or was already traded today.
        """

    # ── Feature declarations (optional, for FeatureEngine integration) ────────

    @property
    def required_features(self) -> List[str]:
        """
        DataFrame column names this strategy needs pre-computed by a
        ``FeatureEngine`` before the simulation or paper-trading loop starts.

        Override this property when using ML models or expensive shared
        indicators so the engine can compute them once per stock upfront.
        Default: ``[]`` (strategy computes its own indicators inside on_bar).
        """
        return []

    # ── Performance baseline ──────────────────────────────────────────────────

    @property
    def baseline_win_rate(self) -> float:
        """Expected win rate from backtesting.  Used by performance monitor."""
        return 0.5

    @property
    def baseline_ev_pct(self) -> float:
        """Expected net EV per trade (% of position).  Used by performance monitor."""
        return 0.0

    # ── Lifecycle hooks (optional overrides) ──────────────────────────────────

    def on_session_start(self, session_date: str) -> None:
        """Called once before market opens.  Override for session-level setup."""

    def on_session_end(self, session_date: str) -> None:
        """Called once after market closes.  Override for session-level teardown."""

    # ── Repr ──────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} name={self.name!r} "
            f"codes={len(self.k1m_codes)}>"
        )
