"""Phone notifications for closed trades (Tommy, 29 Nov 2026)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from bot.notify.push import TradeNotifier, message

START = datetime(2026, 11, 30, 8, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("profit, day, text", [
    (34.12, 104.0, "🟢 TP: £34.12\n🟢 Total daily balance: £104.00"),
    (-49.0, 55.0, "🔴 SL: -£49.00\n🟢 Total daily balance: £55.00"),
    (-49.0, -20.5, "🔴 SL: -£49.00\n🔴 Total daily balance: -£20.50"),
    (0.0, 0.0, "⚪ BE: £0.00\n⚪ Total daily balance: £0.00"),
    (0.39, 50.22, "🟢 TP: £0.39\n🟢 Total daily balance: £50.22"),
    (-0.12, None, "🔴 SL: -£0.12"),
])
def test_message(profit, day, text) -> None:
    assert message(profit, day) == text


class FakeSB:
    def __init__(self):
        self.config, self.deleted = [], []
        self.subs = [{"endpoint": "https://push.example/1", "p256dh": "k", "auth": "a"},
                     {"endpoint": "https://push.example/gone", "p256dh": "k", "auth": "a"}]

    def select_rows(self, table, cols):
        return list(self.subs)

    def delete_rows(self, table, col, value):
        self.deleted.append(value)

    def upsert_rows(self, table, rows, *, on_conflict):
        self.config.extend(rows)


def _rows(key, minutes, *profits):
    t = (START + timedelta(minutes=minutes)).isoformat()
    return [{"setup_key": key, "position_id": i, "close_time": t, "profit": p} for i, p in enumerate(profits)]


@pytest.fixture
def sent(mocker, tmp_path):
    from pywebpush import WebPushException
    calls = []

    def fake(info, payload, **kw):
        if info["endpoint"].endswith("gone"):
            resp = mocker.Mock(status_code=410)
            raise WebPushException("gone", response=resp)
        calls.append((info["endpoint"], json.loads(payload)))
    mocker.patch("pywebpush.webpush", side_effect=fake)
    return calls


def _wait(n):
    n._pool.shutdown(wait=True)


def test_sends_once_when_fully_closed(sent, tmp_path) -> None:
    sb = FakeSB()
    n = TradeNotifier(sb, title="Claude FTMO", started=START, key_path=tmp_path / "k.pem")
    rows = _rows("aaaa1111", 5, 1.29, 0.14) + _rows("bbbb2222", 6, -49.0)
    # Runner of aaaa1111 still open: only bbbb2222 goes.
    assert n.note(rows, {"aaaa1111"}, 55.0) == ["bbbb2222"]
    assert n.note(rows, {"aaaa1111"}, 55.0) == []
    rows += _rows("aaaa1111", 9, 18.18)
    assert n.note(rows, set(), 73.61) == ["aaaa1111"]
    assert n.note(rows, set(), 73.61) == []
    _wait(n)
    bodies = [p["body"] for _, p in sent]
    assert bodies == ["🔴 SL: -£49.00\n🟢 Total daily balance: £55.00",
                      "🟢 TP: £19.61\n🟢 Total daily balance: £73.61"]
    assert all(p["title"] == "Claude FTMO" for _, p in sent)
    assert sb.deleted == ["https://push.example/gone", "https://push.example/gone"]  # dead phone removed
    assert sb.config[0]["id"] == "vapid" and len(sb.config[0]["public_key"]) > 80
    assert (tmp_path / "k.pem").exists()


def test_trades_closed_before_start_are_never_sent(sent, tmp_path) -> None:
    n = TradeNotifier(FakeSB(), title="Claude FTMO", started=START, key_path=tmp_path / "k.pem")
    assert n.note(_rows("old00000", -30, 20.0), set(), 20.0) == []
    _wait(n)
    assert sent == []


def test_key_is_kept_between_restarts(tmp_path) -> None:
    a, b = FakeSB(), FakeSB()
    TradeNotifier(a, title="x", started=START, key_path=tmp_path / "k.pem")._ensure_key()
    TradeNotifier(b, title="x", started=START, key_path=tmp_path / "k.pem")._ensure_key()
    assert a.config[0]["public_key"] == b.config[0]["public_key"]


def test_only_claude_ftmo_has_it() -> None:
    from bot.profiles import build_profile
    assert build_profile("m1", plan=True)[0].push_title == "Claude FTMO"
    assert build_profile("m5")[0].push_title is None


# ---- 30 Nov 2026: the day total left out the layer that just closed ------

def test_day_total_function_is_read_only_when_sending(sent, tmp_path) -> None:
    n = TradeNotifier(FakeSB(), title="Claude FTMO", started=START, key_path=tmp_path / "k.pem")
    reads = []

    def total():
        reads.append(1)
        return 85.51

    rows = _rows("cccc3333", 5, 27.73, 6.62)
    assert n.note(rows, {"cccc3333"}, total) == []          # L2 still open
    assert reads == []
    assert n.note(rows + _rows("cccc3333", 12, 47.99), set(), total) == ["cccc3333"]
    assert reads == [1]

    def broken():
        raise RuntimeError("MT5 busy")
    assert n.note(_rows("dddd4444", 20, -10.0), set(), broken) == ["dddd4444"]
    _wait(n)
    assert [p["body"] for _, p in sent] == [
        "🟢 TP: £82.34\n🟢 Total daily balance: £85.51",
        "🔴 SL: -£10.00",                                   # sent without a total
    ]


class _MT5:
    """Claude FTMO's deals on 30 Nov 2026 (broker clock UTC+2)."""
    magic = 7

    def __init__(self, now):
        self.now = now
        self.deals: list[dict] = []

    def add(self, pos, vol, opened, closed, profit, *, close=True):
        day = datetime(2026, 11, 30, tzinfo=timezone.utc)
        com = -round(vol * 2, 2)                            # FTMO: £2 a lot each side
        self.deals.append({"position_id": pos, "entry": 0, "time": (day + opened).timestamp(),
                           "profit": 0.0, "commission": com, "swap": 0.0, "magic": self.magic,
                           "comment": f"bot:L1:s={pos:08x}", "volume": vol})
        if close:
            self.close(pos, vol, closed, profit)

    def close(self, pos, vol, closed, profit):
        day = datetime(2026, 11, 30, tzinfo=timezone.utc)
        self.deals.append({"position_id": pos, "entry": 1, "time": (day + closed).timestamp(),
                           "profit": profit, "commission": -round(vol * 2, 2), "swap": 0.0,
                           "magic": 0, "comment": "", "volume": vol})

    def get_deals(self, a, b):
        return list(self.deals)

    def get_open_positions(self, symbol=None):
        return []

    def get_current_price(self, symbol):
        return {"time": self.now + timedelta(hours=2)}


def test_day_total_is_read_fresh_not_from_the_last_risk_check() -> None:
    from types import SimpleNamespace

    from bot.main import Bot
    from bot.risk.xautism_risk import DailyRiskTracker, RiskConfig

    h = lambda hh, mm, ss=0: timedelta(hours=hh, minutes=mm, seconds=ss)  # noqa: E731
    now = datetime(2026, 11, 30, 5, 24, tzinfo=timezone.utc)
    mt5 = _MT5(now)
    mt5.add(1, 0.01, h(1, 0), h(1, 5, 1), -0.42)
    mt5.add(2, 0.02, h(4, 10), h(4, 16, 55), 2.38)
    mt5.add(3, 0.03, h(4, 10), h(4, 17, 14), 1.09)
    mt5.add(4, 0.01, h(4, 10), h(4, 16, 55), 0.88)
    mt5.add(5, 0.05, h(7, 10), h(7, 15, 58), 27.73)
    mt5.add(6, 0.06, h(7, 10), None, 0.0, close=False)      # L2 still open
    mt5.add(7, 0.01, h(7, 10), h(7, 16), 6.62)
    risk = RiskConfig(day_reset="ftmo", max_losses_per_day=50)
    tracker = DailyRiskTracker(mt5, symbol="XAUUSD")
    tracker.check(now, risk)
    assert tracker.last.daily.realised == 37.64              # what the phone said
    mt5.close(6, 0.06, h(7, 23, 34), 47.99)                  # L2 closes, trade done
    bot = SimpleNamespace(daily_risk=tracker, _risk_now=lambda: risk)
    assert Bot._day_total_now(bot, now) == 85.51             # what MT5 says
