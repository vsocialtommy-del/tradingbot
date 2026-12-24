"""24 Dec 2026 (Tommy): a bare price ("3657") is a one-price signal, the
direction from where price is; only within 20 pts; an edit the other way undoes it."""
from tests.test_fendi import NOW, orders, trader




def test_bare_price_above_price_sells_on_his_line(tmp_path):
    t, b = trader(tmp_path, 3656.4, 3656.7)
    t.on_message(1, "3657", NOW, None)
    o = orders(b)
    assert len(o) == 5 and {x[1] for x in o} == {"SELL"} and {x[3] for x in o} == {3657}
    assert t.live[1].sl == 3667                               # 10 pts past his line until his SL
    assert t.live[1].guessed


def test_bare_price_below_price_buys(tmp_path):
    t, b = trader(tmp_path, 4012.0, 4012.3)
    t.on_message(1, "4010", NOW, None)
    o = orders(b)
    assert o and {x[1] for x in o} == {"BUY"} and {x[3] for x in o} == {4010}


def test_bare_price_too_far_is_ignored(tmp_path):
    t, b = trader(tmp_path, 3600.0, 3600.3)
    t.on_message(1, "3657", NOW, None)
    assert not orders(b) and 1 not in t.live


def test_bare_price_reply_or_text_is_not_a_signal(tmp_path):
    t, b = trader(tmp_path, 3656.4, 3656.7)
    t.on_message(1, "3657 again", NOW, None)
    t.on_message(2, "3657", NOW, 99)                          # a reply to something
    assert not orders(b)


def test_edit_same_direction_becomes_his_zone(tmp_path):
    t, b = trader(tmp_path, 3656.4, 3656.7)
    t.on_message(1, "3657", NOW, None)
    t.on_edit(1, "Gold Sell 3657 - 3665", NOW, None)
    lv = t.live[1]
    assert lv.direction == "SELL" and not lv.line and lv.top == 3665


def test_edit_other_direction_undoes_the_guess(tmp_path):
    t, b = trader(tmp_path, 3656.4, 3656.7)
    t.on_message(1, "3657", NOW, None)
    first = [g.ticket for g in t.live[1].legs]
    t.on_edit(1, "Gold Buy 3657 - 3650 SL 3648", NOW, None)
    cancelled = {c[1] for c in b.calls if c[0] == "cancel"}
    assert set(first) <= cancelled                            # the guessed sells are gone
    assert t.live[1].direction == "BUY" and not t.live[1].guessed
