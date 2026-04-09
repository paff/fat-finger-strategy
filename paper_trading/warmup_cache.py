"""
Paper Trading — Warmup Bar Cache
=================================
Persists K_1M warmup bars to disk so re-runs on the same market day skip the
541 sequential get_cur_kline API calls and load from the local JSON file instead.

Cache lifecycle
---------------
- One file per calendar day: ``paper_trading/state/warmup_cache.YYYYMMDD.json``
- Format: ``{"HK.09638": [{bar}, ...], ...}``
- On startup: load today's file → warmup from cache → fetch only the missing
  codes from FUTU → append to cache → save.
- Files from previous days are deleted automatically on first run of a new day.
"""

from __future__ import annotations

import glob
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger("pt.warmup_cache")

_Bar  = Dict[str, object]
_Cache = Dict[str, List[_Bar]]

_STATE_DIR  = os.path.join("paper_trading", "state")
_FILE_FMT   = "warmup_cache.{date}.json"
_FILE_GLOB  = "warmup_cache.*.json"


def _today() -> str:
    return datetime.now().strftime("%Y%m%d")


def _cache_path(date: str) -> str:
    return os.path.join(_STATE_DIR, _FILE_FMT.format(date=date))


def _purge_old(today: str) -> None:
    """Delete warmup cache files from previous days."""
    pattern = os.path.join(_STATE_DIR, _FILE_GLOB)
    for path in glob.glob(pattern):
        fname = os.path.basename(path)
        date  = fname.replace("warmup_cache.", "").replace(".json", "")
        if date != today:
            try:
                os.remove(path)
                logger.debug("Purged stale warmup cache: %s", path)
            except OSError as exc:
                logger.warning("Failed to purge %s: %s", path, exc)


class WarmupCache:
    """
    Thin read/write wrapper around the daily warmup cache JSON file.

    Usage
    -----
    cache = WarmupCache()
    hit, miss = cache.partition(codes)          # split into cached / uncached
    for code in hit:
        bars = cache.get(code)                  # load from disk
        window_registry.warmup_stock(code, bars)
    # ... fetch `miss` from FUTU ...
    cache.put(code, bars)                       # stage new bars
    cache.flush()                               # write to disk once
    """

    def __init__(self, date: Optional[str] = None) -> None:
        self._date  = date or _today()
        self._path  = _cache_path(self._date)
        self._data: _Cache = {}
        self._dirty = False
        _purge_old(self._date)
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def partition(self, codes: List[str]) -> tuple[List[str], List[str]]:
        """Return (cached_codes, missing_codes)."""
        cached  = [c for c in codes if c in self._data]
        missing = [c for c in codes if c not in self._data]
        return cached, missing

    def get(self, code: str) -> List[_Bar]:
        """Return cached bars for *code* (empty list if not found)."""
        return self._data.get(code, [])

    def put(self, code: str, bars: List[_Bar]) -> None:
        """Stage bars for *code*; call flush() to persist."""
        if bars:
            self._data[code] = bars
            self._dirty = True

    def flush(self) -> None:
        """Write staged changes to disk if anything changed."""
        if not self._dirty:
            return
        os.makedirs(_STATE_DIR, exist_ok=True)
        tmp = self._path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._data, f, separators=(",", ":"))
            os.replace(tmp, self._path)
            self._dirty = False
            logger.debug("Warmup cache saved: %s (%d codes)", self._path, len(self._data))
        except Exception as exc:
            logger.warning("Failed to save warmup cache: %s", exc)

    @property
    def size(self) -> int:
        return len(self._data)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not os.path.exists(self._path):
            logger.debug("No warmup cache for %s — will fetch from FUTU.", self._date)
            return
        try:
            with open(self._path, encoding="utf-8") as f:
                self._data = json.load(f)
            logger.info(
                "Warmup cache loaded: %s (%d codes cached).", self._path, len(self._data)
            )
        except Exception as exc:
            logger.warning("Failed to load warmup cache %s: %s — ignoring.", self._path, exc)
            self._data = {}
