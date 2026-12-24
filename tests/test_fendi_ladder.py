"""23 Dec 2026 (Tommy): 5 layers from his zone edge to 20% in, each double the
one before (1-2-4-8-16), £100 in all. 24 Dec 2026: at his first reply the 2
filled layers nearest the edge close if in profit, and the rest share one SL at
the entry of the nearest one left."""
from tests.test_fendi import NOW, orders, trader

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
    assert not [c for c in b.calls if c[0] in ("close", "part")]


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


def test_shared_be_needs_price_past_the_nearest_layer(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()
    b.bid, b.ask = 3701.0, 3701.3            # past 3701.5 and 3702 only: no shared stop at 3701
    t.on_message(2, "💵", NOW, 1)
    legs = t.live[1].legs
    sls = {c[1]: c[2] for c in b.calls if c[0] == "modify"}
    own = {g.entry: sls.get(g.ticket) for g in legs}
    assert own[3701.5] == 3701.5 and own[3702] == 3702                   # each its own break even
    assert own[3701] is None                                             # in a loss: his SL stays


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
