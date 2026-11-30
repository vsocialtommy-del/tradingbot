"""Simulated clock for the replay.

The bot reads the time in two ways: ``datetime.now(timezone.utc)`` (the
trading day, Friday flat, caches) and ``time.monotonic()`` (TTL caches:
OHLC 30 s, daily risk 10 s, drawdown breaker 30 s). Both are pointed at
the replay's clock, which moves with the candles, so every cache and
every time rule behaves as it would live.
"""

from __future__ import annotations

import sys
import time as _real_time
from datetime import datetime as _RealDatetime
from datetime import timezone
from typing import Any

UTC = timezone.utc


class SimClock:
    def __init__(self, start: _RealDatetime) -> None:
        self.utc = start.astimezone(UTC)
        self._origin = self.utc

    def set(self, when: _RealDatetime) -> None:
        when = when.astimezone(UTC)
        if when < self.utc:
            raise ValueError(f"clock can't go back: {when} < {self.utc}")
        self.utc = when

    def monotonic(self) -> float:
        return (self.utc - self._origin).total_seconds() + 1_000_000.0


_CLOCK: SimClock | None = None


class SimDatetime(_RealDatetime):
    """``datetime`` whose ``now()`` / ``utcnow()`` read the replay clock."""

    @classmethod
    def now(cls, tz: Any = None):  # type: ignore[override]
        assert _CLOCK is not None, "replay clock not installed"
        t = _CLOCK.utc
        if tz is None:
            return _RealDatetime.fromtimestamp(t.timestamp())  # naive local, rarely used
        return t.astimezone(tz)

    @classmethod
    def utcnow(cls):  # type: ignore[override]
        assert _CLOCK is not None
        return _CLOCK.utc.replace(tzinfo=None)


class SimTime:
    """Stand-in for the ``time`` module inside the bot's modules."""

    def monotonic(self) -> float:
        assert _CLOCK is not None
        return _CLOCK.monotonic()

    def time(self) -> float:
        assert _CLOCK is not None
        return _CLOCK.utc.timestamp()

    def sleep(self, _seconds: float) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(_real_time, name)


def install(clock: SimClock) -> None:
    """Point every loaded ``bot.*`` module's ``datetime`` / ``time`` at
    ``clock``. Call after the bot modules are imported."""
    global _CLOCK
    _CLOCK = clock
    sim_time = SimTime()
    for name, mod in list(sys.modules.items()):
        if not (name == "bot" or name.startswith("bot.")) or mod is None:
            continue
        if name.startswith("bot.backtest.replay"):
            continue
        if getattr(mod, "datetime", None) is _RealDatetime:
            mod.datetime = SimDatetime  # type: ignore[attr-defined]
        if getattr(mod, "time", None) is _real_time:
            mod.time = sim_time  # type: ignore[attr-defined]
