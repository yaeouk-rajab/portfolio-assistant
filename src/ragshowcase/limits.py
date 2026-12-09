"""Abuse and cost protection for a public endpoint. In-memory, per process.

Fine for one instance (a free-tier host). With several instances, move the
counters to Redis. Limits are deliberately conservative for a free LLM quota.
"""
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone


class Limited(Exception):
    def __init__(self, message: str, retry_after: int, status: int = 429):
        super().__init__(message)
        self.message, self.retry_after, self.status = message, retry_after, status


class SlidingWindow:
    def __init__(self, limit: int, window_s: float, clock=time.monotonic, max_keys: int = 10_000):
        self.limit, self.window, self.clock, self.max_keys = limit, window_s, clock, max_keys
        self.hits: dict[str, deque] = {}

    def check(self, key: str) -> int:
        """Record a hit. Returns 0 if allowed, else seconds to wait."""
        now = self.clock()
        q = self.hits.setdefault(key, deque())
        while q and now - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.limit:
            return max(1, int(self.window - (now - q[0])) + 1)
        q.append(now)
        if len(self.hits) > self.max_keys:  # bound memory under a flood of distinct IPs
            for k in [k for k, v in self.hits.items() if not v or now - v[-1] >= self.window]:
                del self.hits[k]
        return 0


@dataclass
class DailyCap:
    limit: int
    today = staticmethod(lambda: datetime.now(timezone.utc).date())
    day = None
    count: int = 0

    def check(self) -> int:
        d = self.today()
        if d != self.day:
            self.day, self.count = d, 0
        if self.count >= self.limit:
            now = datetime.now(timezone.utc)
            return int((24 * 3600) - (now.hour * 3600 + now.minute * 60 + now.second)) + 1
        self.count += 1
        return 0


class Guard:
    def __init__(self, per_min: int, per_hour: int, daily: int, clock=time.monotonic):
        self.minute = SlidingWindow(per_min, 60, clock)
        self.hour = SlidingWindow(per_hour, 3600, clock)
        self.daily = DailyCap(daily)

    def check(self, ip: str) -> None:
        if wait := self.minute.check(ip):
            raise Limited("Too many questions. Please wait a moment.", wait)
        if wait := self.hour.check(ip):
            raise Limited("Hourly question limit reached. Please try again later.", wait)
        if wait := self.daily.check():
            raise Limited("The assistant has reached its daily limit. Please try again tomorrow.", wait, 503)
