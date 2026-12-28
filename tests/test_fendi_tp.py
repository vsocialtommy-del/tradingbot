"""22 Dec 2026: his TP reached before our orders filled cancels them."""
import pytest
from tests.test_fendi import NOW, trader


@pytest.fixture(autouse=True)
def _two_entries(monkeypatch):
    """These tests are for the 0.01 edge + 20% entries (before the 23 Dec ladder)."""
    monkeypatch.setattr("bot.fendi.trader.LADDER", False)


LINE = "GOLD SELL 3594 SL 3604 TP 3590"
ZONE = "Gold Sell 3700 - 3708 SL 3710 TP1 3696"


def cancels(b):
    return [c for c in b.calls if c[0] == "cancel"]


def test_tp_hit_before_fill_cancels(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    t.tick(NOW)                                        # ask 3695.3 is already past TP 3696
    assert not cancels(b)
    b.bid, b.ask = 3697.0, 3697.3                      # zone side of TP 3696
    t.tick(NOW)
    assert not cancels(b)
    b.bid, b.ask = 3695.6, 3695.9                      # ask reaches his TP
    t.tick(NOW)
    assert len(cancels(b)) == 2 and t.live[1].done


def test_stand_in_tp_hit_before_fill_cancels_too(tmp_path):
    """28 Dec 2026 (signal 10296): zone only, no TP yet (stand-in 4 pts past
    the zone); price went through the stand-in and the layers sat waiting."""
    t, b = trader(tmp_path, 3595.5, 3595.8)
    t.on_message(1, "Gold Sell 3599 - 3607", NOW, None)
    assert not t.live[1].tp_given and t.live[1].tp == 3595
    t.tick(NOW)
    assert not cancels(b)
    b.bid, b.ask = 3593.8, 3594.0                      # through the stand-in TP
    t.tick(NOW)
    assert len(cancels(b)) == len(t.live[1].legs) and t.live[1].done


def test_posted_with_price_already_past_tp_waits_for_it_to_come_back(tmp_path):
    t, b = trader(tmp_path, 3690.0, 3690.3)            # already below his TP 3696
    t.on_message(1, ZONE, NOW, None)
    t.tick(NOW); t.tick(NOW)
    assert not cancels(b)                              # still waiting for the zone


def test_filled_trade_left_to_its_own_tp(tmp_path):
    t, b = trader(tmp_path, 3697.0, 3697.3)
    t.on_message(1, ZONE, NOW, None)
    t.tick(NOW)
    b.fill()
    b.bid, b.ask = 3695.0, 3695.3
    t.tick(NOW)
    assert not cancels(b) and not [c for c in b.calls if c[0] == "close"]


def test_todays_3594_sell(tmp_path):
    t, b = trader(tmp_path, 3591.5, 3591.8)            # where price was at 11:20
    t.on_message(1, LINE, NOW, None)
    t.tick(NOW)
    b.bid, b.ask = 3587.5, 3587.8                      # 11:30: down through 3590
    t.tick(NOW)
    assert cancels(b) and t.live[1].done


def test_card_shows_open_positions_with_live_pl(tmp_path):
    from bot.fendi.run import _status
    from datetime import datetime, timezone
    t, b = trader(tmp_path, 3697.0, 3697.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()
    for p in b.positions:
        p.setdefault("profit", -1.25); p.setdefault("type", 1); p.setdefault("price_open", 3700.0)
    b.get_account_info = lambda: {"balance": 1000.0, "equity": 998.0, "currency": "GBP"}
    d = _status(b, t, True, datetime.now(timezone.utc), 100.0)
    assert d["open_positions"] and d["open_positions"][0]["direction"] == "SELL"
    assert d["open_positions"][0]["profit"] == -1.25


# --- 23 Dec 2026: 25% off at his first reply (💵), entries in profit only -------
def test_first_reply_closes_a_quarter_of_entries_in_profit(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, "Gold Sell 3700 - 3708 SL 3710 TP1 3690", NOW, None)
    b.fill()                                                  # 0.01 at 3700 + the rest at 3701.6
    for p in b.positions:
        p["volume"] = 0.01 if p["comment"].endswith(":top") else 0.16
    b.bid, b.ask = 3694.5, 3694.8                             # both in profit, halfway to TP
    t.on_message(2, "💵💵", NOW, 1)
    parts = [c for c in b.calls if c[0] == "part"]
    assert parts == [("part", 102, 0.04)]                      # 25% of 0.16; the 0.01 can't split
    assert ("modify", 101, 3700) in b.calls and all(g.be for g in t.live[1].legs)


def test_first_reply_leaves_losing_entries_alone(tmp_path):
    t, b = trader(tmp_path, 3700.5, 3700.8)
    t.on_message(1, "Gold Sell 3700 - 3708 SL 3710 TP1 3690", NOW, None)
    b.fill()
    for p in b.positions:
        p["volume"] = 0.16
    b.bid, b.ask = 3709.0, 3709.3                             # in a loss
    t.on_message(2, "💵", NOW, 1)
    assert not [c for c in b.calls if c[0] in ("part", "close")]
