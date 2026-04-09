"""
Paper Trading Framework — Per-Stock Rolling Bar Buffer

Shared across all strategies.  The engine owns one WindowRegistry; every
strategy receives window_df snapshots from it via on_bar().
Thread-safe: push() is called from the FUTU handler thread.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Dict, List, Optional

import pandas as pd

from .config import WINDOW_MAXLEN

_MIN_READY_BARS = 11   # W=10 + 1 reference bar


class RollingWindow:
    def __init__(self, stock_code: str, maxlen: int = WINDOW_MAXLEN) -> None:
        self.stock_code = stock_code
        self._bars: deque = deque(maxlen=maxlen)
        self._lock  = threading.Lock()

    def push(self, bar: dict) -> None:
        with self._lock:
            self._bars.append(bar)

    def warmup(self, bars: List[dict]) -> None:
        with self._lock:
            for b in bars:
                self._bars.append(b)

    def to_dataframe(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._bars))

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return len(self._bars) >= _MIN_READY_BARS

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._bars)

    @property
    def last_bar_time(self) -> Optional[str]:
        with self._lock:
            return self._bars[-1].get("time_key") if self._bars else None


class WindowRegistry:
    """One RollingWindow per subscribed stock code, shared across strategies."""

    def __init__(self, codes: List[str], maxlen: int = WINDOW_MAXLEN) -> None:
        self._windows: Dict[str, RollingWindow] = {
            c: RollingWindow(c, maxlen) for c in codes
        }

    def add_codes(self, codes: List[str], maxlen: int = WINDOW_MAXLEN) -> None:
        """Register additional codes (e.g. from a newly added strategy)."""
        for c in codes:
            if c not in self._windows:
                self._windows[c] = RollingWindow(c, maxlen)

    def push_bar(self, code: str, bar: dict) -> None:
        w = self._windows.get(code)
        if w is not None:
            w.push(bar)

    def warmup_stock(self, code: str, bars: List[dict]) -> None:
        w = self._windows.get(code)
        if w is not None:
            w.warmup(bars)

    def get(self, code: str) -> Optional[RollingWindow]:
        return self._windows.get(code)

    def all_codes(self) -> List[str]:
        return list(self._windows.keys())

    def ready_count(self) -> int:
        return sum(1 for w in self._windows.values() if w.is_ready)

    def total_count(self) -> int:
        return len(self._windows)
