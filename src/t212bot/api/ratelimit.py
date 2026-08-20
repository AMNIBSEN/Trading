"""Per-endpoint rate limiting for the Trading 212 public API.

Trading 212 enforces different limits on different endpoint groups (for
example account info is 1 request / 30s while portfolio is 1 request / 5s).
Exceeding them returns HTTP 429, so we throttle client-side rather than
relying on retry-after handling.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class Bucket:
    """A simple fixed-window limiter: ``limit`` calls per ``window`` seconds."""

    limit: int
    window: float
    _calls: list[float] = field(default_factory=list)

    def acquire(self, *, block: bool = True) -> float:
        """Reserve a slot, sleeping if necessary. Returns seconds waited."""
        waited = 0.0
        while True:
            now = time.monotonic()
            # Drop timestamps that have aged out of the window.
            self._calls = [t for t in self._calls if now - t < self.window]
            if len(self._calls) < self.limit:
                self._calls.append(now)
                return waited
            if not block:
                raise RateLimitExceeded(
                    f"{self.limit} calls per {self.window}s exhausted"
                )
            sleep_for = self.window - (now - self._calls[0]) + 0.01
            time.sleep(sleep_for)
            waited += sleep_for


class RateLimitExceeded(RuntimeError):
    """Raised when a non-blocking acquire finds no capacity."""


# Documented Trading 212 limits, keyed by a logical endpoint group.
# Values are (max_calls, window_seconds) and are deliberately a touch more
# conservative than the published figures to absorb clock skew.
DEFAULT_LIMITS: dict[str, tuple[int, float]] = {
    "account": (1, 31.0),
    "portfolio": (1, 6.0),
    "orders_read": (1, 6.0),
    "orders_write": (1, 2.0),
    "metadata": (1, 51.0),
    "history": (6, 61.0),
    "exports": (1, 31.0),
    "pies": (1, 31.0),
}


class RateLimiter:
    """Thread-safe collection of per-group buckets."""

    def __init__(self, limits: dict[str, tuple[int, float]] | None = None) -> None:
        cfg = dict(DEFAULT_LIMITS)
        if limits:
            cfg.update(limits)
        self._buckets = {k: Bucket(limit=v[0], window=v[1]) for k, v in cfg.items()}
        self._lock = threading.Lock()

    def acquire(self, group: str) -> float:
        bucket = self._buckets.get(group)
        if bucket is None:
            return 0.0
        with self._lock:
            return bucket.acquire()
