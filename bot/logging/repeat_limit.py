"""Stop one line of code filling the disk when something keeps failing.

9 Dec 2026: the laptop's WiFi dropped from 08:21 to after 16:27 UK. The bots
kept retrying and logged an error every second or so: about 1.2 GB per log
file in 8 hours. :class:`RepeatLimiter` is a loguru filter. Each line of
code may log up to ``burst`` times a minute as normal; past that it goes
quiet, with one reminder every ``remind_seconds`` saying how many lines were
hidden, until it has been quiet for a minute. Nothing else changes.

11 Dec 2026: the WiFi dropped again, 09:48 to 16:24 UK, and each log still
grew to ~27 MB. The burst rule never kicked in: the failing calls ran every
30 s or so, under 20 a minute, but each one printed a ~10 KB error report
(traceback). Errors that carry a report now have their own rule: the first
one is shown in full; repeats of the same line are hidden while it keeps
failing, with a one-line reminder (no report) every ``remind_seconds``. Once
that line has been quiet for ``remind_seconds`` the next error shows in full
again."""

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
        # errors with a report (traceback): key -> last time seen / shown, hidden count
        self._err_seen: dict[tuple, float] = {}
        self._err_shown: dict[tuple, float] = {}
        self._err_hidden: dict[tuple, int] = {}

    def __call__(self, record: dict[str, Any]) -> bool:
        key = (record["name"], record["function"], record["line"])
        now = self.clock()
        if record.get("exception") is not None:
            return self._error_with_report(key, record, now)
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

    def _error_with_report(self, key: tuple, record: dict[str, Any], now: float) -> bool:
        if len(self._err_seen) > 2000:      # never grow without limit
            self._err_seen.clear()
            self._err_shown.clear()
            self._err_hidden.clear()
        last = self._err_seen.get(key)
        self._err_seen[key] = now
        if last is None or now - last >= self.remind:
            # first time, or quiet for a while: show it in full
            self._err_shown[key] = now
            self._err_hidden[key] = 0
            return True
        if now - self._err_shown.get(key, now) >= self.remind:
            hidden = self._err_hidden.get(key, 0)
            self._err_shown[key] = now
            self._err_hidden[key] = 0
            record["exception"] = None      # reminder only, no report
            record["message"] += (f"  [still failing: {hidden} more like this hidden, "
                                  f"error report shown once]")
            return True
        self._err_hidden[key] = self._err_hidden.get(key, 0) + 1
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
