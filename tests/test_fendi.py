"""Fendi mode on CLAUDE DEMO (18 Dec 2026)."""
import pytest
from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.fendi.parse import parse_signal, reply_kind
from bot.fendi.trader import BACKUP_PTS, FendiTrader


@pytest.fixture(autouse=True)
def _two_entries(monkeypatch):
    """These tests are for the 0.01 edge + 20% entries (before the 23 Dec ladder)."""
    monkeypatch.setattr("bot.fendi.trader.LADDER", False)


NOW = datetime.now(timezone.utc)


def test_parse_sell_signal():
    s = parse_signal("Gold Sell 3700 - 3708 SL 3710 (M5 Close) TP1 3696 TP2 Open")
    assert (s.direction, s.top, s.bottom, s.sl, s.tp1, s.risky) == ("SELL", 3708, 3700, 3710, 3696, False)
    assert s.entry == 3701.6 and s.tp == 3696


def test_parse_buy_tp_open_and_risky():
    s = parse_signal("Gold Buy 4392 - 4386 SL 4384 TP Open (Risky)")
    assert s.direction == "BUY" and s.tp1 is None and s.tp == 4396 and s.risky
    assert s.entry == 4390.8


def test_not_a_signal():
    assert parse_signal("Running 40 pips 💵") is None
    assert parse_signal("Gold Buy 4392 - 4386 SL 4395") is None   # SL inside the zone


def test_reply_kinds():
    assert reply_kind("SL risk hit, sorry") == "bad"
    assert reply_kind("Running +30 pips") == "good"
    assert reply_kind("💵") == "good"


class FakeBroker:
    def __init__(self, bid, ask):
        self.bid, self.ask = bid, ask
        self.pending, self.positions, self.calls, self.bars = [], [], [], None
        self.n = 100

    def get_current_price(self, symbol):
        return {"bid": self.bid, "ask": self.ask}

    def calc_loss_per_lot(self, symbol, direction, entry, sl):
        return abs(entry - sl) * 100 / 1.32

    def _order(self, kind, direction, lots, price, sl, tp, comment):
        self.n += 1
        self.calls.append((kind, direction, lots, price, sl, tp))
        rec = {"ticket": self.n, "comment": comment, "time": 0}
        (self.positions if kind == "market" else self.pending).append(rec)
        return self.n

    def place_limit_order(self, symbol, direction, lot_size, price, sl=None, tp=None, comment=""):
        return self._order("limit", direction, lot_size, price, sl, tp, comment)

    def place_market_order(self, symbol, direction, lot_size, sl=None, tp=None, comment=""):
        return self._order("market", direction, lot_size, None, sl, tp, comment)

    def cancel_pending_order(self, ticket):
        self.calls.append(("cancel", ticket))
        self.pending = [o for o in self.pending if o["ticket"] != ticket]

    def get_pending_orders(self, symbol=None):
        return list(self.pending)

    def get_open_positions(self, symbol=None):
        return list(self.positions)

    def get_ohlc(self, symbol, timeframe, count):
        return self.bars

    def modify_order(self, ticket, sl=None, tp=None):
        self.calls.append(("modify", ticket, sl))

    def close_position(self, ticket, partial_lots=None):
        if partial_lots:
            self.calls.append(("part", ticket, partial_lots))
            return
        self.calls.append(("close", ticket))
        self.positions = [p for p in self.positions if p["ticket"] != ticket]

    def fill(self):
        self.positions += self.pending
        self.pending = []


SELL = "Gold Sell 3700 - 3708 SL 3710 TP1 3696"


def trader(tmp_path, bid, ask):
    b = FakeBroker(bid, ask)
    return FendiTrader(b, tmp_path / "state.json"), b


def orders(b):
    return [c for c in b.calls if c[0] in ("limit", "market")]


def _bars(rows, start=1000, step=300):
    """rows of (open, close); the last row is the candle still forming."""
    idx = pd.to_datetime([start + i * step for i in range(len(rows))], unit="s", utc=True)
    return pd.DataFrame({"open": [r[0] for r in rows], "close": [r[1] for r in rows]}, index=idx)


def test_top_001_and_rest_at_20pct_backup_sl(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    (k1, _, lots1, p1, sl1, tp1), (k2, _, lots2, p2, sl2, tp2) = orders(b)
    assert (k1, p1, lots1) == ("limit", 3700, 0.01)              # top of his zone
    assert (k2, p2) == ("limit", 3701.6)                          # 20% in
    assert sl1 == sl2 == 3710 and tp1 == tp2 == 3696               # plain SL: hard stop on his number
    # £100 in total to HIS SL: 0.01 x 10 pts = £7.58, the rest over 8.4 pts
    assert lots2 == 0.14


def test_already_in_zone_takes_it_at_market(tmp_path):
    t, b = trader(tmp_path, 3701.0, 3701.3)                       # past the top, not 20%
    t.on_message(1, SELL, NOW, None)
    assert [o[0] for o in orders(b)] == ["market", "limit"]
    t2, b2 = trader(tmp_path / "x", 3703.0, 3703.3)               # past 20% too
    t2.on_message(1, SELL, NOW, None)
    assert [o[0] for o in orders(b2)] == ["market", "market"]
    t3, b3 = trader(tmp_path / "y", 3710.5, 3710.8)               # past his SL
    t3.on_message(1, SELL, NOW, None)
    assert b3.calls == []


def test_skips_old(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(2, SELL, NOW - timedelta(minutes=30), None)
    assert b.calls == []


def test_20pct_keeps_waiting_when_price_taps_and_leaves_zone(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    b.bars = _bars([(3699, 3699.5), (3699.5, 3700.2)], step=60)
    b.bid, b.ask = 3700.4, 3700.7                                 # touches the zone
    b.positions.append(b.pending.pop(0))                          # top 0.01 filled
    t.tick(NOW)
    assert t.live[1].touched and not any(c[0] == "cancel" for c in b.calls)
    b.bars = _bars([(3699.5, 3700.2), (3700.2, 3699.1), (3699.1, 3699)], step=60)
    b.bid, b.ask = 3699.0, 3699.3                                 # closed back out
    t.tick(NOW)
    assert ("cancel", 102) not in b.calls                         # 23 Dec 2026: the 20% order waits


def test_stays_if_price_still_in_zone(tmp_path):
    t, b = trader(tmp_path, 3701.0, 3701.3)                       # in the zone already
    t.on_message(1, SELL, NOW, None)
    b.bars = _bars([(3700.5, 3701.2), (3701.2, 3700.8), (3700.8, 3701)], step=60)
    t.tick(NOW); t.tick(NOW)
    assert not any(c[0] == "cancel" for c in b.calls)


def test_m5_rule_needs_open_and_close_past_his_sl(tmp_path):
    t, b = trader(tmp_path, 3703.0, 3703.3)                       # both at market
    t.on_message(1, SELL + " (M5 Close)", NOW, None)
    b.bars = _bars([(3708, 3709), (3709.0, 3711.0), (3711, 3711)])
    t.tick(NOW)
    assert not any(c[0] == "close" for c in b.calls)
    b.bars = _bars([(3709, 3711), (3711.0, 3712.0), (3712, 3712)], start=1300)
    t.tick(NOW)
    assert ("close", 101) in b.calls and ("close", 102) in b.calls and t.live[1].done


def test_first_message_in_his_zone_waits_then_be(tmp_path):
    # 28 Dec 2026: with price still in his zone nothing moves until it's out.
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    b.fill(); b.bid, b.ask = 3700.5, 3700.8                       # in his zone
    t.on_message(2, "Running 25 pips", NOW, 1)
    assert not any(c[0] in ("modify", "close", "part") for c in b.calls)
    b.bid, b.ask = 3699.0, 3699.3                                 # out of it
    t.tick(NOW)
    assert t.live[1].reply_wait == "" and t.live[1].be_wait
    assert not any(c[0] == "modify" for c in b.calls)             # TP 3696: halfway is 3698
    b.bid, b.ask = 3697.6, 3697.9
    t.tick(NOW)
    assert any(c[0] == "modify" for c in b.calls) and not t.live[1].be_wait


def test_risk_hit_closes_everything(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    b.fill()
    t.on_message(2, "SL risk hit", NOW, 1)
    assert ("close", 101) in b.calls and ("close", 102) in b.calls


def test_waiting_orders_cancelled_at_message_or_4h(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    t.on_message(2, "Running", NOW, 1)
    assert ("cancel", 101) in b.calls and ("cancel", 102) in b.calls
    t2, b2 = trader(tmp_path / "z", 3695.0, 3695.3)
    t2.on_message(1, SELL, NOW, None)
    b2.bars = _bars([(3695, 3695), (3695, 3695), (3695, 3695)], step=60)
    t2.tick(NOW + timedelta(hours=4, minutes=1))
    assert ("cancel", 101) in b2.calls and ("cancel", 102) in b2.calls
    assert t2.live[1].done


def test_state_survives_restart(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(5, SELL, NOW, None)
    t2 = FendiTrader(b, tmp_path / "state.json")
    t2.load()
    assert t2.last_msg_id == 5 and t2.live[5].backup == 3710 and len(t2.live[5].legs) == 2
    t2.on_message(5, SELL, NOW, None)                    # same message again: ignored
    assert len(orders(b)) == 2


def test_m5_slot_defaults_to_fendi(mocker, monkeypatch):
    import sys

    import bot.fendi.run as fendi_run
    import bot.main as main_mod
    monkeypatch.delenv("M5_MODE", raising=False)
    mocker.patch.object(sys, "argv", ["bot.main", "--bot", "m5"])
    mocker.patch.object(main_mod, "load_dotenv")
    mocker.patch.object(main_mod, "_single_instance_lock", return_value=object())
    run = mocker.patch.object(fendi_run, "run")
    bot_cls = mocker.patch.object(main_mod, "Bot")
    main_mod.main()
    run.assert_called_once()
    bot_cls.assert_not_called()


def test_m1_slot_never_fendi(mocker, monkeypatch):
    import bot.fendi.run as fendi_run
    import bot.main as main_mod
    src = __import__("inspect").getsource(main_mod.main)
    assert 'args.bot == "m5" and os.environ.get("M5_MODE", "fendi")' in src
    assert fendi_run.FENDI_MAGIC != main_mod.MT5Connector.__init__.__defaults__[1]


def test_dashboard_status_named_golden_results_signal():
    from unittest.mock import MagicMock

    from bot.fendi.run import LABEL, _status
    mt5 = MagicMock()
    mt5.get_current_price.return_value = {"bid": 4300.0, "ask": 4300.3}
    mt5.get_account_info.return_value = {"login": 5058387501, "balance": 10000, "equity": 10010}
    tr = FendiTrader(MagicMock(), None)
    d = _status(mt5, tr, True, NOW, 100.0)
    assert LABEL == "Golden Results Signal" and d["label"] == LABEL and d["bot"] == "M5"
    assert d["fendi"]["telegram"] is True and d["account"]["login"] == 5058387501
    assert d["spread"] == 0.3


def test_calendar_fresh_from_fendi_start_and_one_signal_one_trade():
    from unittest.mock import MagicMock

    from bot.fendi.run import CALENDAR_FROM, _closed_rows, _status
    from bot.fendi.trader import FENDI_MAGIC
    d = _status(MagicMock(), FendiTrader(MagicMock(), None), True, NOW, 100.0)
    assert d["calendar_from"] == CALENDAR_FROM == "2026-12-18T18:15:00+00:00"

    t0 = int(datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc).timestamp()) + 7200   # server time
    def deal(pos, entry, magic, comment, profit=0.0, vol=0.01):
        return {"position_id": pos, "entry": entry, "magic": magic, "comment": comment,
                "time": t0 + (60 if entry else 0), "volume": vol, "price": 4300.0,
                "type": 1, "profit": profit, "commission": 0.0, "swap": 0.0, "fee": 0.0}
    mt5 = MagicMock()
    mt5.get_deals.return_value = [
        deal(11, 0, FENDI_MAGIC, "fendi:555:top"), deal(11, 1, 0, "", 5.0),
        deal(12, 0, FENDI_MAGIC, "fendi:555:20", vol=0.14), deal(12, 1, 0, "", 60.0, 0.14),
        deal(13, 0, 234567, "bot s=abcdef12"), deal(13, 1, 0, "", -40.0),   # not Fendi
    ]
    rows = _closed_rows(mt5, timedelta(hours=2))
    assert {r["position_id"] for r in rows} == {11, 12}
    assert {r["setup_key"] for r in rows} == {"fendi555"} and {r["bot"] for r in rows} == {"M5"}
    assert rows[0]["close_time"].startswith("2026-12-19T10:01")


def test_broker_offset_from_tick():
    from unittest.mock import MagicMock

    from bot.fendi.run import _broker_offset
    mt5 = MagicMock()
    mt5.get_current_price.return_value = {"time": datetime.now(timezone.utc) + timedelta(hours=2, seconds=3)}
    assert _broker_offset(mt5) == timedelta(hours=2)
    mt5.get_current_price.return_value = {"time": datetime.now(timezone.utc) - timedelta(hours=40, minutes=17)}
    assert _broker_offset(mt5) is None                      # market shut, stale tick


# ---- 21 Dec 2026: zone first, SL / TP later ---------------------------------
ZONE_ONLY = "Gold buy\n3641-3633"


def test_zone_only_signal_uses_zone_edge_and_open_tp(tmp_path):
    t, b = trader(tmp_path, 3650.0, 3650.3)
    t.on_message(1, ZONE_ONLY, NOW, None)
    (k1, d1, lots1, p1, sl1, tp1), (_, _, _, p2, sl2, _) = orders(b)
    assert (k1, d1, p1, lots1) == ("limit", "BUY", 3641.0, 0.01) and p2 == 3639.4
    assert sl1 == sl2 == 3633 - BACKUP_PTS and tp1 == 3645.0
    lv = t.live[1]
    assert lv.sl == 3633 and not lv.sl_given and not lv.tp_given


def test_edit_adds_sl_tp_before_fill_resizes_orders(tmp_path):
    t, b = trader(tmp_path, 3650.0, 3650.3)
    t.on_message(1, ZONE_ONLY, NOW, None)
    lots_before = orders(b)[1][2]
    t.on_edit(1, "Gold buy\n3641-3633\nSL 3629 TP1 3650", NOW, None)
    lv = t.live[1]
    assert lv.sl == 3629 and lv.sl_given and lv.tp == 3650 and lv.backup == 3629
    assert ("cancel", 101) in b.calls and ("cancel", 102) in b.calls
    new = orders(b)[2:]
    assert [o[3] for o in new] == [3641.0, 3639.4] and all(o[4] == 3629 and o[5] == 3650 for o in new)
    assert new[1][2] < lots_before                      # wider stop, smaller size, still ~£100


def test_separate_message_with_sl_moves_open_trade(tmp_path):
    t, b = trader(tmp_path, 3650.0, 3650.3)
    t.on_message(1, ZONE_ONLY, NOW, None)
    b.fill()
    t.on_message(2, "SL 3630", NOW, None)
    assert t.live[1].sl == 3630 and ("modify", 101, 3630) in b.calls and ("modify", 102, 3630) in b.calls


def test_reply_with_levels_is_not_his_first_message(tmp_path):
    t, b = trader(tmp_path, 3650.0, 3650.3)
    t.on_message(1, ZONE_ONLY, NOW, None)
    b.fill()
    t.on_message(2, "SL 3630 TP1 3652", NOW, 1)
    lv = t.live[1]
    assert lv.sl == 3630 and lv.tp == 3652 and not lv.replied   # BE still waits for his real update


def test_message_that_becomes_a_signal_when_edited(tmp_path):
    t, b = trader(tmp_path, 3650.0, 3650.3)
    t.on_message(1, "Gold buy 👀", NOW, None)
    assert orders(b) == []
    t.on_edit(1, ZONE_ONLY, NOW, None)
    assert len(orders(b)) == 2


def test_his_sl_inside_the_zone_is_ignored(tmp_path):
    t, b = trader(tmp_path, 3650.0, 3650.3)
    t.on_message(1, ZONE_ONLY, NOW, None)
    t.on_message(2, "SL 3636", NOW, None)
    assert t.live[1].sl == 3633


# ---- 21 Dec 2026: risky signals tracked on paper ------------------------------
RISKY = "Gold Buy Risky 3657 - 3649 SL 3647"


def _ohlc(rows, start=1000, step=60):
    """rows of (open, high, low, close); the last row is the candle still forming."""
    idx = pd.to_datetime([start + i * step for i in range(len(rows))], unit="s", utc=True)
    return pd.DataFrame({"open": [r[0] for r in rows], "high": [r[1] for r in rows],
                         "low": [r[2] for r in rows], "close": [r[3] for r in rows]}, index=idx)


def _paper_rows(tmp_path):
    import csv
    p = tmp_path / "paper_risky.csv"
    return list(csv.DictReader(p.open())) if p.exists() else []


def test_paper_book_still_works_for_old_ones(tmp_path):
    t, b = trader(tmp_path, 3660.0, 3660.3)
    b.bars = _ohlc([(3660, 3660, 3660, 3660)] * 3)
    t.paper.open(1, parse_signal(RISKY), NOW)
    assert orders(b) == [] and t.paper.has(1)
    leg_top, leg20 = t.paper.trades[1].legs
    assert (leg_top.price, leg_top.lots, leg20.price) == (3657, 0.01, 3655.4)


def test_paper_risky_both_filled_then_m5_rule_loss_logged(tmp_path):
    t, b = trader(tmp_path, 3660.0, 3660.3)
    b.bars = _ohlc([(3660, 3660, 3660, 3660)] * 3)
    t.paper.open(1, parse_signal(RISKY), NOW)
    b.bid, b.ask = 3655.0, 3655.3                                   # dips into the zone
    b.bars = _ohlc([(3660, 3660, 3660, 3660), (3657, 3657, 3654.8, 3655), (3655, 3655, 3655, 3655)], start=1060)
    t.tick(NOW)
    p = t.paper.trades[1]
    assert all(g.fill is not None for g in p.legs) and not p.done
    b.bid, b.ask = 3645.0, 3645.3
    b.bars = _ohlc([(3655, 3655, 3655, 3655), (3646.6, 3647.5, 3644.5, 3645.05), (3645, 3645, 3645, 3645)], start=1400)
    t.tick(NOW)
    assert p.done and p.how == "his SL (M5 rule)"
    (row,) = _paper_rows(tmp_path)
    assert float(row["pnl_gbp"]) < -100 and row["main_fill"].startswith("3655.40")
    assert orders(b) == []                                          # never touched MT5


def test_paper_risky_top_only_then_tp(tmp_path):
    t, b = trader(tmp_path, 3660.0, 3660.3)
    b.bars = _ohlc([(3660, 3660, 3660, 3660)] * 3)
    t.paper.open(1, parse_signal(RISKY), NOW)
    b.bid, b.ask = 3656.8, 3657.1
    b.bars = _ohlc([(3660, 3660, 3660, 3660), (3658, 3658, 3656.6, 3657.5), (3657.5, 3657.5, 3657.5, 3657.5)], start=1060)
    t.tick(NOW)                                                     # 0.01 filled, closed back out: 20% cancelled
    p = t.paper.trades[1]
    assert p.legs[0].fill == 3657 and p.legs[1].cancelled
    b.bid, b.ask = 3661.2, 3661.5
    b.bars = _ohlc([(3657.5,) * 4, (3658, 3661.3, 3658, 3661), (3661,) * 4], start=1120)
    t.tick(NOW)
    assert p.done and p.how == "TP"
    assert 0 < float(_paper_rows(tmp_path)[0]["pnl_gbp"]) < 5


def test_paper_risky_his_risk_hit_message_closes(tmp_path):
    t, b = trader(tmp_path, 3660.0, 3660.3)
    b.bars = _ohlc([(3660, 3660, 3660, 3660)] * 3)
    t.paper.open(1, parse_signal(RISKY), NOW)
    b.bid, b.ask = 3655.0, 3655.3
    b.bars = _ohlc([(3660,) * 4, (3657, 3657, 3654.8, 3655), (3655,) * 4], start=1060)
    t.tick(NOW)
    b.bid, b.ask = 3650.0, 3650.3
    t.on_message(2, "SL risk hit", NOW, 1)
    p = t.paper.trades[1]
    assert p.done and p.how == "risk hit message" and float(_paper_rows(tmp_path)[0]["pnl_gbp"]) < 0


def test_paper_survives_restart(tmp_path):
    t, b = trader(tmp_path, 3660.0, 3660.3)
    b.bars = _ohlc([(3660, 3660, 3660, 3660)] * 3)
    t.paper.open(1, parse_signal(RISKY), NOW)
    t.save()
    t2 = FendiTrader(b, tmp_path / "state.json")
    t2.load()
    assert t2.paper.has(1) and t2.paper.trades[1].legs[1].price == 3655.4


# --- 22 Dec 2026: one price on its own is his entry line ----------------------
LINE = "GOLD SELL SLOWLY \n\n3610"


def test_parse_one_price_is_his_line():
    s = parse_signal(LINE)
    assert (s.direction, s.top, s.bottom, s.line, s.sl, s.sl_given) == ("SELL", 3610, 3610, True, 3620, False)
    assert s.entry == s.near == 3610 and s.tp == 3606
    b = parse_signal("Gold buy 3610.5 SL 3601 TP1 3620")
    assert b.line and b.sl == 3601 and b.sl_given and b.tp1 == 3620 and b.entry == 3610.5
    assert parse_signal("Gold Sell Running +100Pips") is None
    assert parse_signal("Gold sell 3610 3615 3620") is None       # several loose prices: not a line


def test_line_puts_the_whole_risk_on_the_line(tmp_path):
    t, b = trader(tmp_path, 3605.0, 3605.3)
    t.on_message(1, LINE, NOW, None)
    (o,) = orders(b)
    kind, d, lots, price, sl, tp = o
    assert (kind, d, price, sl, tp) == ("limit", "SELL", 3610, 3620 + BACKUP_PTS, 3606)
    assert 92 < lots * 10 * 100 / 1.32 <= 100                     # ~£100 to the stop 10 pts away (rounded down)
    lv = t.live[1]
    assert lv.line and lv.sl == 3620 and not lv.sl_given


def test_line_in_price_already_takes_it_at_market(tmp_path):
    t, b = trader(tmp_path, 3611.0, 3611.3)
    t.on_message(1, LINE, NOW, None)
    assert orders(b)[0][0] == "market"


def test_line_edited_into_zone_switches_to_zone_rules(tmp_path):
    t, b = trader(tmp_path, 3605.0, 3605.3)
    t.on_message(1, LINE, NOW, None)
    t.on_edit(1, "GOLD SELL SLOWLY \n\n3610-3620", NOW, None)
    assert ("cancel", 101) in b.calls
    new = orders(b)[1:]
    assert [(o[0], o[3]) for o in new] == [("limit", 3610.0), ("limit", 3612.0)] and new[0][2] == 0.01
    lv = t.live[1]
    assert not lv.line and (lv.bottom, lv.top, lv.sl) == (3610, 3620, 3620) and lv.backup == 3630
    t.on_edit(1, "GOLD SELL SLOWLY \n\n3610-3620\n\nSL 3621", NOW, None)
    assert t.live[1].sl == 3621                                     # his SL still lands after


def test_line_filled_before_his_zone_is_kept(tmp_path):
    t, b = trader(tmp_path, 3605.0, 3605.3)
    t.on_message(1, LINE, NOW, None)
    b.fill()
    t.on_edit(1, "GOLD SELL SLOWLY 3610-3620 SL 3621", NOW, None)
    assert len(orders(b)) == 1                                     # no new entries
    assert t.live[1].sl == 3621 and ("modify", 101, 3621) in b.calls


def test_line_then_his_sl_resizes_the_waiting_order(tmp_path):
    t, b = trader(tmp_path, 3605.0, 3605.3)
    t.on_message(1, LINE, NOW, None)
    before = orders(b)[0][2]
    t.on_edit(1, "GOLD SELL SLOWLY 3610 SL 3615", NOW, None)
    after = orders(b)[1]
    assert after[3] == 3610 and after[4] == 3615 and after[2] > before   # tighter stop, bigger size, ~£100


def test_zone_reposted_as_new_message_upgrades_the_line(tmp_path):
    t, b = trader(tmp_path, 3605.0, 3605.3)
    t.on_message(1, LINE, NOW, None)
    t.on_message(2, "Gold sell 3610-3620 SL 3621 TP1 3600", NOW, None)
    assert 2 not in t.live and t.live[1].top == 3620 and t.live[1].sl == 3621
    assert len(orders(b)) == 3                                     # line, then top + 20%


# --- 22 Dec 2026: any "Running" message cancels waiting orders that way -------
def test_running_reply_to_another_signal_cancels_waiting_orders(tmp_path):
    t, b = trader(tmp_path, 3590.0, 3590.3)
    t.on_message(10270, "GOLD SELL 3594 - 3603 SL 3604", NOW, None)
    t.on_message(10271, "Gold Buy 3560 - 3555 SL 3553", NOW, None)
    n = len(orders(b))
    t.on_message(10273, "2nd Gold Sell Running +340pips\n3rd Gold Sell Running +180pips", NOW, 10265)
    cancelled = [c for c in b.calls if c[0] == "cancel"]
    assert len(cancelled) == 2                                       # both sell legs, not the buys
    assert all(g.done for g in t.live[10270].legs)
    assert not any(g.done for g in t.live[10271].legs)
    assert len(orders(b)) == n                                       # nothing new placed


def test_running_without_direction_cancels_all_waiting(tmp_path):
    t, b = trader(tmp_path, 3590.0, 3590.3)
    t.on_message(1, "GOLD SELL 3594 - 3603 SL 3604", NOW, None)
    t.on_message(2, "Gold Buy 3560 - 3555 SL 3553", NOW, None)
    t.on_message(3, "Running +100pips", NOW, None)
    assert len([c for c in b.calls if c[0] == "cancel"]) == 4


def test_running_leaves_filled_trades_alone(tmp_path):
    t, b = trader(tmp_path, 3590.0, 3590.3)
    t.on_message(1, "GOLD SELL 3594 - 3603 SL 3604", NOW, None)
    b.fill()
    t.on_message(2, "Gold Sell Running another +100pips", NOW, 99)
    assert not [c for c in b.calls if c[0] in ("cancel", "close")]


# --- 22 Dec 2026: the Golden Results Signal card's Today line ----------------
def test_today_line_counts_each_signal_once():
    from bot.fendi.run import _today
    now = datetime(2026, 12, 22, 15, 0, tzinfo=timezone.utc)
    rows = [
        {"setup_key": "fendi10265", "profit": 30.0, "close_time": "2026-12-22T07:00:00+00:00", "trading_day": "2026-12-22"},
        {"setup_key": "fendi10270", "profit": -15.0, "close_time": "2026-12-22T14:46:00+00:00", "trading_day": "2026-12-22"},
        {"setup_key": "fendi10270", "profit": -200.0, "close_time": "2026-12-22T14:46:00+00:00", "trading_day": "2026-12-22"},
        {"setup_key": "fendi10250", "profit": 99.0, "close_time": "2026-12-21T10:00:00+00:00", "trading_day": "2026-12-21"},
    ]
    t = _today(rows, now, floating=12.345)
    assert t["trading_day"] == "2026-12-22"
    assert t["realised"] == -185.0 and t["trades"] == 2
    assert (t["wins"], t["losses"], t["loss_streak"]) == (1, 1, 1)
    assert t["floating"] == 12.35 and t["blocked"] is False
