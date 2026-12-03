"""Causal rolling price window and proportional signal generation."""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass


class CausalRollingWindow:
    """Maintains a fixed-size sliding window of strictly past prices.

    Uses a deque (insertion order) paired with a sorted list (for fast
    percentile lookups) using only the Python standard library.
    """

    def __init__(self, max_size: int) -> None:
        if max_size < 1:
            raise ValueError("max_size must be at least 1.")
        self._max_size = max_size
        self._fifo: deque[float] = deque()
        self._sorted: list[float] = []

    def __len__(self) -> int:
        return len(self._fifo)

    def is_ready(self, min_samples: int) -> bool:
        """Return True once enough historical samples exist to trade."""
        return len(self._fifo) >= min_samples

    def add(self, value: float) -> None:
        """Append a new observation after it has been evaluated (keeps causality)."""
        if len(self._fifo) == self._max_size:
            oldest = self._fifo.popleft()
            idx = bisect.bisect_left(self._sorted, oldest)
            self._sorted.pop(idx)
        self._fifo.append(value)
        bisect.insort(self._sorted, value)

    def percentile_rank(self, value: float) -> float:
        """Compute the causal percentile rank [0, 100] of `value` vs. prior history.

        Uses midpoint ranking so ties sit cleanly between lower and upper bounds.
        """
        n = len(self._sorted)
        if n == 0:
            return 50.0
        lower = bisect.bisect_left(self._sorted, value)
        upper = bisect.bisect_right(self._sorted, value)
        rank = 0.5 * (lower + upper)
        return (rank / n) * 100.0

    def percentile_value(self, percentile: float) -> float:
        """Return the linearly interpolated price at `percentile` in [0, 100]."""
        n = len(self._sorted)
        if n == 0:
            raise ValueError("Cannot compute percentile on an empty window.")
        pos = (percentile / 100.0) * (n - 1)
        low_idx = int(pos)
        high_idx = min(low_idx + 1, n - 1)
        weight = pos - low_idx
        return self._sorted[low_idx] * (1.0 - weight) + self._sorted[high_idx] * weight


@dataclass(frozen=True)
class MarketSignal:
    """Action recommendation and proportional sizing for a single market."""

    market: str
    action: str  # "BUY", "SELL", or "HOLD"
    price: float
    percentile_rank: float
    power_fraction: float  # in [0.0, 1.0]


def evaluate_market_signal(
    market: str,
    price: float,
    window: CausalRollingWindow,
    min_samples: int,
    buy_percentile: float,
    sell_percentile: float,
    min_sell_price: float,
    can_buy: bool,
    can_sell: bool,
    sizing_mode: str = "proportional",
    min_power_fraction: float = 0.25,
) -> MarketSignal:
    """Evaluate a causal BUY / SELL / HOLD signal and target power fraction.

    In 'proportional' mode (Option 1), power fraction scales linearly from
    `min_power_fraction` (just inside the threshold) up to 1.0 (at the extreme
    0th or 100th percentile of the rolling window).
    """
    if not window.is_ready(min_samples):
        return MarketSignal(market, "HOLD", price, 50.0, 0.0)

    rank = window.percentile_rank(price)

    if can_buy and rank <= buy_percentile:
        if sizing_mode == "all_in":
            fraction = 1.0
        else:
            intensity = (buy_percentile - rank) / buy_percentile
            fraction = min_power_fraction + (1.0 - min_power_fraction) * intensity
        return MarketSignal(market, "BUY", price, rank, min(1.0, max(0.0, fraction)))

    if can_sell and rank >= sell_percentile and price >= min_sell_price:
        if sizing_mode == "all_in":
            fraction = 1.0
        else:
            intensity = (rank - sell_percentile) / (100.0 - sell_percentile)
            fraction = min_power_fraction + (1.0 - min_power_fraction) * intensity
        return MarketSignal(market, "SELL", price, rank, min(1.0, max(0.0, fraction)))

    return MarketSignal(market, "HOLD", price, rank, 0.0)
