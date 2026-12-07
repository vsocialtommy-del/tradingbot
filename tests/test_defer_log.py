"""'Waiting for price' lines are logged once per zone, not every second."""

from __future__ import annotations

from types import SimpleNamespace

from loguru import logger

from bot import main
from bot.main import Bot


def _zone(top: float = 3010.0, bottom: float = 3000.0) -> SimpleNamespace:
    return SimpleNamespace(direction="BUY", top=top, bottom=bottom)


def _capture() -> tuple[list[str], int]:
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(str(m)), level="INFO", format="{message}")
    return lines, sink


def test_same_zone_logged_once_then_every_ten_minutes(monkeypatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr(main.time, "monotonic", lambda: clock[0])
    holder = SimpleNamespace()
    lines, sink = _capture()
    try:
        for _ in range(60):  # a minute of 1 s loops
            Bot._log_defer(holder, _zone(), "retest", "waiting A")
            clock[0] += 1
        assert lines == ["waiting A\n"]
        clock[0] += 600
        Bot._log_defer(holder, _zone(), "retest", "waiting A")
        assert len(lines) == 2
    finally:
        logger.remove(sink)


def test_new_reason_or_new_zone_logs_straight_away(monkeypatch) -> None:
    monkeypatch.setattr(main.time, "monotonic", lambda: 50.0)
    holder = SimpleNamespace()
    lines, sink = _capture()
    try:
        Bot._log_defer(holder, _zone(), "retest", "a")
        Bot._log_defer(holder, _zone(), "gap", "b")
        Bot._log_defer(holder, _zone(3020.0, 3015.0), "retest", "c")
        Bot._log_defer(holder, _zone(), "gap", "b again")
        assert [x.strip() for x in lines] == ["a", "b", "c"]
    finally:
        logger.remove(sink)
