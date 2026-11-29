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
