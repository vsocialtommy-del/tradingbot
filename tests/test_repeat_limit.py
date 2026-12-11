"""9 Dec 2026: 8 hours offline wrote ~1.2 GB per log file. A line that keeps
repeating is now shown once every 10 minutes; the supervisor says once when
the connection drops and once when it's back."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from loguru import logger

import bot.supervisor as sup
from bot.logging.repeat_limit import RepeatLimiter


def _rec(line: int = 10, msg: str = "x") -> dict:
    return {"name": "bot.main", "function": "f", "line": line, "message": msg}


def test_normal_logging_untouched() -> None:
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    for i in range(20):
        clock[0] = i * 2.0
        assert lim(_rec())


def test_spam_is_cut_to_one_line_every_ten_minutes() -> None:
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    shown = []
    for i in range(8 * 3600):              # one line a second for 8 hours
        clock[0] = float(i)
        r = _rec()
        if lim(r):
            shown.append(r["message"])
    assert len(shown) < 20 + 8 * 6 + 2     # was 28,800
    assert "repeating" in shown[20]
    assert "more like this hidden" in shown[21]


def test_back_to_normal_after_a_quiet_minute() -> None:
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    for i in range(30):
        clock[0] = float(i)
        lim(_rec())
    clock[0] = 200.0
    r = _rec()
    assert lim(r) and "hidden" in r["message"]
    clock[0] = 201.0
    assert lim(_rec())


def test_other_lines_not_affected() -> None:
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    for i in range(100):
        clock[0] = float(i) / 10
        lim(_rec(line=10))
    assert lim(_rec(line=99))


def _err(line: int = 30) -> dict:
    r = _rec(line, "config refresh: kill_switch read failed")
    r["exception"] = object()            # stands in for loguru's traceback
    return r


def test_slow_repeating_errors_show_the_report_once() -> None:
    # 11 Dec 2026: an error with a ~10 KB report every 30 s for 6.5 hours.
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    shown = []
    for i in range(int(6.5 * 3600 / 30)):
        clock[0] = i * 30.0
        r = _err()
        if lim(r):
            shown.append(r)
    assert shown[0]["exception"] is not None          # first one in full
    assert all(r["exception"] is None for r in shown[1:])   # reminders: no report
    assert len(shown) <= 1 + 6.5 * 6 + 1              # was 780
    assert "still failing" in shown[1]["message"]


def test_error_shows_in_full_again_after_a_quiet_spell() -> None:
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    assert lim(_err())
    clock[0] = 30.0
    assert not lim(_err())
    clock[0] = 30.0 + 600.0                            # quiet for 10 min
    r = _err()
    assert lim(r) and r["exception"] is not None


def test_errors_on_other_lines_still_show() -> None:
    clock = [0.0]
    lim = RepeatLimiter(clock=lambda: clock[0])
    assert lim(_err(30))
    clock[0] = 5.0
    assert lim(_err(40))
    assert lim(_rec(50))                              # normal lines untouched


def test_real_loguru_reminder_has_no_traceback() -> None:
    import io
    clock = [0.0]
    buf = io.StringIO()
    hid = logger.add(buf, filter=RepeatLimiter(clock=lambda: clock[0]), format="{message}")
    try:
        for t in (0.0, 30.0, 330.0, 630.0):
            clock[0] = t
            try:
                raise ConnectionError("getaddrinfo failed")
            except ConnectionError:
                logger.exception("config refresh failed")
    finally:
        logger.remove(hid)
    out = buf.getvalue()
    assert out.count("Traceback") == 1
    assert out.count("config refresh failed") == 2
    assert "still failing: 2 more like this hidden" in out


def test_supervisor_logs_outage_once_and_recovery() -> None:
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(str(m)), level="INFO", format="{message}")
    try:
        ch = sup.Channel(MagicMock(), "M1")
        ch.client.table.side_effect = OSError("[Errno 11001] getaddrinfo failed")
        for _ in range(500):
            ch.pending()
            ch.heartbeat(True, None)
        assert len(lines) == 1 and "Can't reach the dashboard" in lines[0]
        ch._down_since = datetime.now(UTC) - timedelta(hours=8, minutes=6)
        ch.client.table.side_effect = None
        ch.pending()
        assert "connection back" in lines[-1] and "8h 6m" in lines[-1]
        ch.pending()
        assert len(lines) == 2
    finally:
        logger.remove(sink)
