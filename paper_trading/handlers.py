"""
Paper Trading Framework — FUTU Push Handlers

Subclasses CurKlineHandlerBase and StockQuoteHandlerBase.
The handlers extract structured data from raw FUTU protobuf pushes and
forward them to the engine via callbacks.

Uses OpenQuoteContext only (read-only market data).
"""

from __future__ import annotations

import logging
from typing import Callable

logger = logging.getLogger("pt.handlers")

try:
    from futu import CurKlineHandlerBase, StockQuoteHandlerBase, RET_OK, RET_ERROR
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

    class CurKlineHandlerBase:          # type: ignore[no-redef]
        def on_recv_rsp(self, rsp_pb):
            return 1, None

    class StockQuoteHandlerBase:        # type: ignore[no-redef]
        def on_recv_rsp(self, rsp_pb):
            return 1, None

    RET_OK    = 0
    RET_ERROR = 1


class KlineHandler(CurKlineHandlerBase):
    """Receives K_1M bar push.  Forwards (code, bar_dict) to on_bar_callback."""

    def __init__(self, on_bar_callback: Callable[[str, dict], None]) -> None:
        super().__init__()
        self._cb = on_bar_callback

    def on_recv_rsp(self, rsp_pb) -> tuple:
        ret, data = super().on_recv_rsp(rsp_pb)
        if ret != RET_OK or data is None or data.empty:
            return RET_ERROR, data
        try:
            for _, row in data.iterrows():
                code = str(row.get("code", ""))
                bar  = {
                    "time_key": str(row.get("time_key", "")),
                    "open":     float(row.get("open",   0)),
                    "high":     float(row.get("high",   0)),
                    "low":      float(row.get("low",    0)),
                    "close":    float(row.get("close",  0)),
                    "volume":   float(row.get("volume", 0)),
                }
                if code and bar["close"] > 0:
                    self._cb(code, bar)
        except Exception as exc:
            logger.exception("KlineHandler error: %s", exc)
        return RET_OK, data


class QuoteHandler(StockQuoteHandlerBase):
    """Receives QUOTE tick push.  Forwards (code, quote_dict) to on_quote_callback."""

    def __init__(self, on_quote_callback: Callable[[str, dict], None]) -> None:
        super().__init__()
        self._cb = on_quote_callback

    def on_recv_rsp(self, rsp_pb) -> tuple:
        ret, data = super().on_recv_rsp(rsp_pb)
        if ret != RET_OK or data is None or data.empty:
            return RET_ERROR, data
        try:
            for _, row in data.iterrows():
                code  = str(row.get("code", ""))
                quote = {
                    "last_price":  float(row.get("last_price",  0)),
                    "high_price":  float(row.get("high_price",  0)),
                    "low_price":   float(row.get("low_price",   0)),
                    "update_time": str(row.get("data_time",    "")),
                }
                if code and quote["last_price"] > 0:
                    self._cb(code, quote)
        except Exception as exc:
            logger.exception("QuoteHandler error: %s", exc)
        return RET_OK, data
