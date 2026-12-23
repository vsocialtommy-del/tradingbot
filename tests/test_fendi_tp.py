"""22 Dec 2026: his TP reached before our orders filled cancels them."""
from tests.test_fendi import NOW, trader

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
