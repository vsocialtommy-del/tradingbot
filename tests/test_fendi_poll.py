"""28 Dec 2026: Telegram missed the live update for his 💵 on signal 10296; the
group is also read every 20 s, and those messages go through the same path."""
from datetime import datetime, timezone

from bot.fendi.run import handle_event
from tests.test_fendi import NOW, trader

SELL = "Gold Sell 3599 - 3607"


def test_message_from_the_regular_read_is_handled(tmp_path):
    t, b = trader(tmp_path, 3595.5, 3595.8)
    handle_event(t, ("msg", 1, SELL, NOW, None))
    assert t.live[1].legs
    handle_event(t, ("pmsg", 2, "💵", NOW, 1))          # missed live, found by the read
    assert t.live[1].replied
    assert all(("cancel", g.ticket) in b.calls for g in t.live[1].legs)


def test_same_message_twice_is_handled_once(tmp_path):
    t, b = trader(tmp_path, 3595.5, 3595.8)
    handle_event(t, ("msg", 1, SELL, NOW, None))
    n = len(b.calls)
    handle_event(t, ("pmsg", 1, SELL, NOW, None))       # the read sees it again
    assert len(b.calls) == n and len(t.live) == 1


def test_warn_and_ready_events_do_nothing_to_trades(tmp_path):
    t, b = trader(tmp_path, 3595.5, 3595.8)
    handle_event(t, ("ready", "Golden Results Signal"))
    handle_event(t, ("warn", "reading the group failed (x)"))
    assert not b.calls and not t.live
    assert datetime.now(timezone.utc) >= NOW
