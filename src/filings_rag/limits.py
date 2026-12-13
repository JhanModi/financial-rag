"""Rate limits for the public web app.

Anyone with the link can ask, and every question spends the hosted model's free daily tokens.
Two limits: a daily cap shared by all visitors (the real budget), and a per-visitor hourly cap
with a short gap between questions (so one visitor can't use up the day). A visitor is a browser
session, so reloading the page starts a new one; the daily cap still holds.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime

HOUR = 3600.0


class RateLimiter:
    """Thread-safe: Streamlit runs each visitor's session on its own thread."""

    def __init__(
        self,
        per_day: int,
        per_visitor_hour: int,
        min_gap_s: float = 5.0,
        clock: Callable[[], float] = time.time,
    ):
        self.per_day = per_day
        self.per_visitor_hour = per_visitor_hour
        self.min_gap_s = min_gap_s
        self.clock = clock
        self._lock = threading.Lock()
        self._day = None
        self._today = 0
        self._visitors: dict[str, deque[float]] = {}

    def acquire(self, visitor: str) -> str | None:
        """Count one question from `visitor` and return None, or return why it can't be asked."""
        with self._lock:
            now = self.clock()
            self._roll_day(now)
            recent = self._visitors.setdefault(visitor, deque())
            while recent and now - recent[0] >= HOUR:
                recent.popleft()
            if self._today >= self.per_day:
                return "The app's questions for today are used up. It resets at midnight UTC."
            if len(recent) >= self.per_visitor_hour:
                minutes = max(1, round((recent[0] + HOUR - now) / 60))
                return (
                    f"You've asked {len(recent)} questions this hour. "
                    f"Try again in {minutes} minute{'s' if minutes != 1 else ''}."
                )
            if recent and now - recent[-1] < self.min_gap_s:
                return "One question at a time, please. Try again in a few seconds."
            recent.append(now)
            self._today += 1
            return None

    def left_today(self) -> int:
        with self._lock:
            self._roll_day(self.clock())
            return max(0, self.per_day - self._today)

    def _roll_day(self, now: float) -> None:
        day = datetime.fromtimestamp(now, UTC).date()
        if day != self._day:
            self._day, self._today = day, 0
            self._visitors = {v: q for v, q in self._visitors.items() if q and now - q[-1] < HOUR}
