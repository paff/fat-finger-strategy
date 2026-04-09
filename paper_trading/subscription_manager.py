"""
Paper Trading Framework — Quota-Aware Subscription Manager

Batches subscribe() calls across all registered strategies.
Tracks active subscriptions for clean teardown.
Uses OpenQuoteContext (read-only market data).
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Tuple

from .config import BATCH_SLEEP_SEC, SUBSCRIPTION_BATCH

logger = logging.getLogger("pt.subscription")

try:
    from futu import SubType, RET_OK
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False
    RET_OK = 0

    class SubType:          # type: ignore[no-redef]
        K_1M  = "K_1M"
        QUOTE = "QUOTE"


class SubscriptionManager:
    """Batched, quota-aware subscription controller for OpenQuoteContext."""

    def __init__(self, quote_ctx) -> None:
        self._ctx = quote_ctx
        self._subscribed: Dict[str, List] = {}

    def subscribe_k1m(
        self,
        codes:         List[str],
        is_first_push: bool = True,
    ) -> Tuple[int, List[str]]:
        return self._batch_subscribe(codes, [SubType.K_1M], is_first_push)

    def subscribe_quote(
        self,
        codes:         List[str],
        is_first_push: bool = True,
    ) -> Tuple[int, List[str]]:
        return self._batch_subscribe(codes, [SubType.QUOTE], is_first_push)

    def unsubscribe_all(self) -> None:
        try:
            self._ctx.unsubscribe_all()
            logger.info("Unsubscribed all.")
        except Exception as exc:
            logger.warning("unsubscribe_all error: %s", exc)
        self._subscribed.clear()

    @property
    def slot_count(self) -> int:
        return sum(len(v) for v in self._subscribed.values())

    def _batch_subscribe(
        self,
        codes:         List[str],
        subtypes:      list,
        is_first_push: bool,
    ) -> Tuple[int, List[str]]:
        n_ok   = 0
        failed = []
        label  = [str(s) for s in subtypes]

        for start in range(0, len(codes), SUBSCRIPTION_BATCH):
            batch = codes[start : start + SUBSCRIPTION_BATCH]
            try:
                ret, err = self._ctx.subscribe(
                    batch, subtypes,
                    is_first_push=is_first_push,
                    subscribe_push=True,
                )
                if ret == RET_OK:
                    n_ok += len(batch)
                    for c in batch:
                        self._subscribed.setdefault(c, []).extend(subtypes)
                else:
                    logger.warning("Batch %d–%d failed %s: %s", start, start+len(batch)-1, label, err)
                    failed.extend(batch)
            except Exception as exc:
                logger.error("Exception in batch %d–%d %s: %s", start, start+len(batch), label, exc)
                failed.extend(batch)

            if start + SUBSCRIPTION_BATCH < len(codes):
                time.sleep(BATCH_SLEEP_SEC)

        logger.info("Subscribed %d/%d to %s (%d failed).", n_ok, len(codes), label, len(failed))
        return n_ok, failed
