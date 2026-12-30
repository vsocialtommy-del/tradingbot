"""30 Dec 2026 (Tommy): the 5 layers (1-2-4-8-16, £risk in all at his SL) go from
his zone edge right to the far edge. His first message (not "risk hit") closes
every filled layer, profit or not, except the deepest, which stays with its SL
at its own entry; in a loss right then, it keeps his SL until price is back past
its entry, then goes to break even."""
from tests.test_fendi import NOW, orders, trader

ZONE = "Gold Sell 3700 - 3710 SL 3712 TP1 3690"      # edge 3700, far edge 3710


def loss(o, sl=3712):
    return sum(x[2] * abs(x[3] - sl) * 100 / 1.32 for x in o)


def test_layers_go_edge_to_far_edge(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    o = orders(b)
    assert [x[3] for x in o] == [3700, 3702.5, 3705, 3707.5, 3710]
    lots = [x[2] for x in o]
    assert lots == sorted(lots) and lots[-1] > lots[0]
    assert 90 <= loss(o) <= 100                                          # still £100 at his SL
    assert all(x[4] == 3712 and x[5] == 3690 for x in o)


def test_deepest_stays_off_his_sl(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, "Gold Sell 3700 - 3710 SL 3711 TP1 3690", NOW, None)   # SL 1 pt past the far edge
    o = orders(b)
    assert o[-1][3] == 3709                                              # 2 pts off his SL, not 3710
    assert 90 <= loss(o, 3711) <= 100


def test_first_message_closes_all_but_the_deepest(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()                                                             # all 5 filled
    b.bid, b.ask = 3703.0, 3703.3                                        # still in his zone, 2 layers in a loss
    t.on_message(2, "💵", NOW, 1)
    legs = t.live[1].legs
    closed = sorted(g.entry for g in legs if ("close", g.ticket) in b.calls)
    assert closed == [3700, 3702.5, 3705, 3707.5]                        # profit or not
    deep = [g for g in legs if g.entry == 3710][0]
    assert ("modify", deep.ticket, 3710) in b.calls and deep.be          # deepest to break even
    assert not t.live[1].reply_wait                                      # no waiting for out of zone


def test_unfilled_layers_cancelled_and_deepest_filled_kept(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    first3 = b.pending[:3]
    b.positions += first3
    b.pending = b.pending[3:]                                            # L0-L2 filled
    b.bid, b.ask = 3698.0, 3698.3
    t.on_message(2, "Running +40pips", NOW, 1)
    legs = t.live[1].legs
    assert sum(1 for c in b.calls if c[0] == "cancel") == 2              # L3, L4 never filled
    closed = sorted(g.entry for g in legs if ("close", g.ticket) in b.calls)
    assert closed == [3700, 3702.5]
    deep = [g for g in legs if g.entry == 3705][0]
    assert ("modify", deep.ticket, 3705) in b.calls


def test_deepest_in_a_loss_waits_then_break_even(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.positions += b.pending[:2]
    b.pending = b.pending[2:]                                            # L0 3700, L1 3702.5 filled
    b.bid, b.ask = 3702.6, 3702.9                                        # L1 in a loss
    t.on_message(2, "💵", NOW, 1)
    legs = t.live[1].legs
    deep = [g for g in legs if g.entry == 3702.5][0]
    assert not [c for c in b.calls if c[0] == "modify"] and not deep.be  # his SL stays for now
    assert t.live[1].deep_be
    b.bid, b.ask = 3701.7, 3702.0                                        # back past its entry
    t.tick(NOW)
    assert ("modify", deep.ticket, 3702.5) in b.calls and deep.be


def test_risk_hit_still_closes_everything(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    b.fill()
    b.bid, b.ask = 3709.0, 3709.3
    t.on_message(2, "Risk hit", NOW, 1)
    assert not b.positions


def test_nothing_filled_at_his_message(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, ZONE, NOW, None)
    t.on_message(2, "💵", NOW, 1)
    assert not b.pending and not b.positions
    assert not [c for c in b.calls if c[0] in ("close", "modify")]
