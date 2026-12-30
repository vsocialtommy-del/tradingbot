"""23 Dec 2026 (Tommy): 5 layers from his zone edge to 20% in, each double the
one before (1-2-4-8-16), £100 in all. 24 Dec 2026: at his first reply the 2
filled layers nearest the edge close if in profit, and the rest share one SL at
the entry of the nearest one left. 28 Dec 2026: only once price is back out of
his zone; a message with price still in it waits for that. The break even waits
for price halfway from his edge to his TP.

30 Dec 2026: the live rule is now the full-zone ladder + keep-the-deepest
(tests/test_fendi_keep_deepest.py). These tests keep the old rule working
(LADDER_FULL_ZONE / KEEP_DEEPEST off) as the fallback."""
import pytest

import bot.fendi.trader as T
from tests.test_fendi import NOW, orders, trader


@pytest.fixture(autouse=True)
def _old_rule(monkeypatch):
    monkeypatch.setattr(T, "LADDER_FULL_ZONE", False)
    monkeypatch.setattr(T, "KEEP_DEEPEST", False)

ZONE = "Gold Sell 3700 - 3710 SL 3712 TP1 3690"      # edge 3700, 20% in = 3702


def loss(o, sl=3712):
    return sum(x[2] * abs(x[3] - sl) * 100 / 1.32 for x in o)


def test_five_layers_doubling_edge_to_20pct(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    o = orders(b)
    assert [x[3] for x in o] == [3700, 3700.5, 3701, 3701.5, 3702]     # evenly, edge -> 20% in
    lots = [x[2] for x in o]
    assert lots == sorted(lots) and lots[0] >= 0.01
    assert all(abs(b2 / a - 2) < 0.6 for a, b2 in zip(lots, lots[1:]) if a >= 0.02)   # ~doubling
    assert 90 <= loss(o) <= 100                                          # £100 at his SL
    assert all(x[4] == 3712 and x[5] == 3690 for x in o)                 # hard SL, TP1


def test_risky_is_half_the_size(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE + " Risky", NOW, None)
    assert len(orders(b)) == 5 and 40 <= loss(orders(b)) <= 50


def test_line_stacks_the_layers_on_his_line(tmp_path):
    t, b = trader(tmp_path, 3600.0, 3600.3)
    t.on_message(1, "GOLD SELL SLOWLY 3605", NOW, None)
    o = orders(b)
    assert len(o) == 5 and {x[3] for x in o} == {3605}


def test_first_reply_closes_the_edge_layer_rest_to_be(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()                                                             # all 5 filled
    b.bid, b.ask = 3690.5, 3690.8                                        # all in profit
    t.on_message(2, "💵💵", NOW, 1)
    legs = t.live[1].legs
    closed = [g for g in legs if ("close", g.ticket) in b.calls]
    assert [g.entry for g in closed] == [3700, 3700.5]                   # the 2 nearest the edge
    assert all(g.be for g in legs if g not in closed)
    sls = {c[1]: c[2] for c in b.calls if c[0] == "modify"}
    assert {sls[g.ticket] for g in legs if g not in closed} == {3701}    # all share the nearest one's entry
    assert not [c for c in b.calls if c[0] == "part"]                    # no partials on top


def test_first_reply_in_a_loss_closes_nothing(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()
    b.bid, b.ask = 3705.0, 3705.3
    t.on_message(2, "💵", NOW, 1)
    assert not [c for c in b.calls if c[0] in ("close", "part", "modify")]


def test_his_sl_later_resizes_the_waiting_layers(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, "Gold Sell 3700 - 3710", NOW, None)                  # zone first, SL = far edge
    t.on_message(2, "SL 3720 TP1 3690", NOW, None)                        # wider SL: smaller layers
    live = [g for g in t.live[1].legs if not g.done]
    assert len(live) == 5
    assert sum(g.lots * abs(g.entry - 3720) * 100 / 1.32 for g in live) <= 100


def test_running_cancels_every_waiting_layer(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    t.on_message(3, "Gold Sell Running +100pips", NOW, 99)
    assert len([c for c in b.calls if c[0] == "cancel"]) == 5


def test_message_with_price_in_his_zone_waits_until_it_is_out(tmp_path):
    """28 Dec 2026 (Tommy, signal 10292): his message came with price still in
    his zone; the shared stop went 0.7 pts under price and noise took the
    layers out before his TP. Now nothing closes or moves until price is back
    out of the zone, then the 2 nearest the edge close, and the rest share a stop
    once price is halfway to his TP."""
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()
    b.bid, b.ask = 3700.7, 3701.0            # in the zone, edge 3700
    t.on_message(2, "💵", NOW, 1)
    assert not [c for c in b.calls if c[0] in ("close", "part", "modify")]
    assert t.live[1].reply_wait == "good"
    t.tick(NOW)                              # still in the zone
    assert not [c for c in b.calls if c[0] in ("close", "part", "modify")]
    b.bid, b.ask = 3699.4, 3699.7            # back out of the zone: every layer green
    t.tick(NOW)
    legs = t.live[1].legs
    closed = [g.entry for g in legs if ("close", g.ticket) in b.calls]
    assert closed == [3700, 3700.5]          # the 2 nearest the edge
    assert t.live[1].reply_wait == "" and t.live[1].be_wait
    assert not [c for c in b.calls if c[0] == "modify"]      # break even waits: halfway to TP is 3695
    b.bid, b.ask = 3694.6, 3694.9
    t.tick(NOW)
    sls = {c[1]: c[2] for c in b.calls if c[0] == "modify"}
    assert {sls[g.ticket] for g in legs if g.entry not in closed} == {3701}
    assert not t.live[1].be_wait


def test_waiting_message_survives_a_restart(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()
    b.bid, b.ask = 3700.7, 3701.0
    t.on_message(2, "💵", NOW, 1)
    t.save()
    t.live.clear()
    t.load()
    assert t.live[1].reply_wait == "good" and t.live[1].replied
    b.bid, b.ask = 3699.4, 3699.7            # out: edge layers close, break even waits
    t.tick(NOW)
    t.save(); t.live.clear(); t.load()
    assert t.live[1].be_wait and t.live[1].reply_wait == ""


def test_two_filled_closes_one_and_keeps_one(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    keep = b.pending[:2]; b.pending = b.pending[2:]; b.positions += keep  # only 3700 and 3700.5 filled
    b.bid, b.ask = 3690.5, 3690.8
    t.on_message(2, "💵", NOW, 1)
    legs = t.live[1].legs
    closed = [g.entry for g in legs if ("close", g.ticket) in b.calls]
    assert closed == [3700]
    sls = {c[1]: c[2] for c in b.calls if c[0] == "modify"}
    assert [sls[g.ticket] for g in legs if g.entry == 3700.5] == [3700.5]
