"""Stop one line of code filling the disk when something keeps failing.

9 Dec 2026: the laptop's WiFi dropped from 08:21 to after 16:27 UK. The bots
kept retrying and logged an error every second or so: about 1.2 GB per log
file in 8 hours. :class:`RepeatLimiter` is a loguru filter. Each line of
code may log up to ``burst`` times a minute as normal; past that it goes
quiet, with one reminder every ``remind_seconds`` saying how many lines were
hidden, until it has been quiet for a minute. Nothing else changes."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import Any


class RepeatLimiter:
    def __init__(self, burst: int = 20, window: float = 60.0,
                 remind_seconds: float = 600.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.burst = burst
        self.window = window
        self.remind = remind_seconds
        self.clock = clock
        self._seen: dict[tuple, deque] = {}
        self._hidden: dict[tuple, int] = {}
        self._quiet_since: dict[tuple, float] = {}   # key -> when throttling started / last reminder

    def __call__(self, record: dict[str, Any]) -> bool:
        key = (record["name"], record["function"], record["line"])
        now = self.clock()
        recent = self._seen.setdefault(key, deque())
        while recent and now - recent[0] > self.window:
            recent.popleft()
        recent.append(now)
        if len(self._seen) > 2000:          # never grow without limit
            self._seen = {key: recent}
            self._hidden.clear()
            self._quiet_since.clear()
        throttled = key in self._quiet_since
        if throttled and len(recent) == 1:
            # quiet for a whole window: back to normal, say what was hidden
            return self._release(key, record, now, end=True)
        if not throttled and len(recent) <= self.burst:
            return True
        if not throttled:
            self._quiet_since[key] = now
            self._hidden[key] = 0
            record["message"] += (f"  [repeating: shown once every "
                                  f"{int(self.remind // 60)} min until it stops]")
            return True
        if now - self._quiet_since[key] >= self.remind:
            return self._release(key, record, now, end=False)
        self._hidden[key] = self._hidden.get(key, 0) + 1
        return False

    def _release(self, key: tuple, record: dict[str, Any], now: float, end: bool) -> bool:
        hidden = self._hidden.pop(key, 0)
        if end:
            self._quiet_since.pop(key, None)
        else:
            self._quiet_since[key] = now
            self._hidden[key] = 0
        if hidden:
            record["message"] += f"  [{hidden} more like this hidden]"
        return True
