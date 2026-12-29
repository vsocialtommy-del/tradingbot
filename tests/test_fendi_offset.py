"""29 Dec 2026: Thursday's trades showed on Saturday / Sunday in the calendar.
A stale weekend tick 71 h old passed as a 71 h broker offset."""
from datetime import UTC, datetime, timedelta

from bot.fendi.run import _broker_offset


class _MT5:
    def __init__(self, tick):
        self.tick = tick

    def get_current_price(self, symbol):
        return {"time": self.tick}


def test_live_tick_gives_the_broker_offset():
    now = datetime.now(UTC)
    assert _broker_offset(_MT5(now + timedelta(hours=2, seconds=3))) == timedelta(hours=2)


def test_stale_weekend_tick_on_a_whole_hour_is_not_an_offset():
    now = datetime.now(UTC)
    assert _broker_offset(_MT5(now - timedelta(hours=71, seconds=30))) is None
    assert _broker_offset(_MT5(now + timedelta(hours=2) - timedelta(hours=48))) is None


def test_stale_tick_off_the_hour_is_not_an_offset():
    now = datetime.now(UTC)
    assert _broker_offset(_MT5(now - timedelta(hours=5, minutes=17))) is None
