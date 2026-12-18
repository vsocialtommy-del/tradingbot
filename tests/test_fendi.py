"""Fendi mode on CLAUDE DEMO (18 Dec 2026)."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from bot.fendi.parse import parse_signal, reply_kind
from bot.fendi.trader import BACKUP_PTS, FendiTrader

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
        self.calls.append(("close", ticket))
        self.positions = [p for p in self.positions if p["ticket"] != ticket]

    def fill(self):
        self.positions += self.pending
        self.pending = []


SELL = "Gold Sell 3700 - 3708 SL 3710 TP1 3696"


def trader(tmp_path, bid, ask):
    b = FakeBroker(bid, ask)
    return FendiTrader(b, tmp_path / "state.json"), b


def test_limit_20pct_in_backup_sl_10_past_his(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    kind, d, lots, price, sl, tp = b.calls[0]
    assert (kind, d, price, tp) == ("limit", "SELL", 3701.6, 3696)
    assert sl == 3710 + BACKUP_PTS                       # backup, not his SL
    assert lots == 0.15                                  # £100 to HIS SL (8.4 pts = £636 a lot)


def test_market_when_already_deeper_skip_past_his_sl(tmp_path):
    t, b = trader(tmp_path, 3703.0, 3703.3)
    t.on_message(1, SELL, NOW, None)
    assert b.calls[0][0] == "market"
    t2, b2 = trader(tmp_path / "x", 3710.5, 3710.8)
    t2.on_message(1, SELL, NOW, None)
    assert b2.calls == []


def test_skips_risky_and_old(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL + " Risky", NOW, None)
    t.on_message(2, SELL, NOW - timedelta(minutes=30), None)
    assert b.calls == []


def _bars(o, c):
    idx = pd.to_datetime([1000, 1300, 1600], unit="s", utc=True)
    return pd.DataFrame({"open": [0, o, 0], "close": [0, c, 0]}, index=idx)


def test_m5_rule_needs_open_and_close_past_his_sl(tmp_path):
    t, b = trader(tmp_path, 3703.0, 3703.3)
    t.on_message(1, SELL, NOW, None)
    b.bars = _bars(3709.0, 3711.0)                       # opened inside, closed past
    t.tick(NOW)
    assert not any(c[0] == "close" for c in b.calls)
    b.bars = _bars(3711.0, 3712.0)
    b.bars.index = pd.to_datetime([1300, 1600, 1900], unit="s", utc=True)
    t.tick(NOW)
    assert ("close", 101) in b.calls and t.live[1].done


def test_first_message_be_if_in_profit(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    b.fill(); b.bid, b.ask = 3699.0, 3699.3
    t.on_message(2, "Running 25 pips", NOW, 1)
    assert ("modify", 101, 3701.6) in b.calls and t.live[1].be
    b.bars = _bars(3711.0, 3712.0)                       # after BE the M5 rule is off
    t.tick(NOW)
    assert not any(c[0] == "close" for c in b.calls)


def test_first_message_in_loss_keeps_his_sl_and_risk_hit_closes(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    b.fill(); b.bid, b.ask = 3704.0, 3704.3
    t.on_message(2, "Running", NOW, 1)
    assert not any(c[0] == "modify" for c in b.calls) and not t.live[1].be
    t2, b2 = trader(tmp_path / "y", 3695.0, 3695.3)
    t2.on_message(1, SELL, NOW, None)
    b2.fill()
    t2.on_message(2, "SL risk hit", NOW, 1)
    assert ("close", 101) in b2.calls


def test_unfilled_cancelled_at_message_or_4h(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, SELL, NOW, None)
    t.on_message(2, "Running", NOW, 1)
    assert ("cancel", 101) in b.calls
    t2, b2 = trader(tmp_path / "z", 3695.0, 3695.3)
    t2.on_message(1, SELL, NOW, None)
    t2.tick(NOW + timedelta(hours=4, minutes=1))
    assert ("cancel", 101) in b2.calls


def test_state_survives_restart(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(5, SELL, NOW, None)
    t2 = FendiTrader(b, tmp_path / "state.json")
    t2.load()
    assert t2.last_msg_id == 5 and t2.live[5].backup == 3720
    t2.on_message(5, SELL, NOW, None)                    # same message again: ignored
    assert len([c for c in b.calls if c[0] == "limit"]) == 1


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
