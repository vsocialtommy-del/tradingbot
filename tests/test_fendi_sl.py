"""22 Dec 2026 (Tommy): a plain SL is a hard stop on his number; "M5 close"
(in the signal, or edited in later) is the M5 rule with a 10 pt backup."""
import pytest
from bot.fendi.parse import levels_only, parse_signal
from tests.test_fendi import NOW, _bars, trader


@pytest.fixture(autouse=True)
def _two_entries(monkeypatch):
    """These tests are for the 0.01 edge + 20% entries (before the 23 Dec ladder)."""
    monkeypatch.setattr("bot.fendi.trader.LADDER", False)


PLAIN = "Gold Sell 3700 - 3708 SL 3710 TP1 3696"


def broker_sls(b):
    return [c[4] for c in b.calls if c[0] in ("limit", "market")]


def test_parse_m5_close():
    assert parse_signal(PLAIN + " (M5 Close)").m5_close
    assert parse_signal("Gold Sell 3700 - 3708 SL 3710 M5 close TP1 3696").m5_close
    assert not parse_signal(PLAIN).m5_close
    assert levels_only("SL 3712 (M5 Close)")
    for words in ("M5", "(M5 Close)", "M5 Close below", "M5 Break and Close", "(SL M5 Close)", "M5 break"):
        assert parse_signal(f"Gold Buy 4064 - 4056 SL 4055 {words} TP1 4067").m5_close, words
    assert levels_only("SL 4055 M5 Break and Close")


def test_plain_sl_is_a_hard_stop(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, PLAIN, NOW, None)
    assert broker_sls(b) == [3710, 3710]


def test_m5_close_keeps_the_backup(tmp_path):
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, PLAIN + " (M5 Close)", NOW, None)
    assert broker_sls(b) == [3720, 3720]


def test_edit_to_m5_close_while_in_moves_to_the_backup(tmp_path):
    t, b = trader(tmp_path, 3703.0, 3703.3)                    # both filled at market
    t.on_message(1, PLAIN, NOW, None)
    t.on_edit(1, "Gold Sell 3700 - 3708 SL 3710 (M5 close) TP1 3696", NOW, None)
    assert ("modify", 101, 3720) in b.calls and ("modify", 102, 3720) in b.calls
    b.bars = _bars([(3709, 3711), (3711.0, 3712.0), (3712, 3712)])
    t.tick(NOW)                                                # M5 rule now runs
    assert ("close", 101) in b.calls


def test_hard_stop_bot_does_not_use_m5_rule(tmp_path):
    t, b = trader(tmp_path, 3703.0, 3703.3)
    t.on_message(1, PLAIN, NOW, None)
    b.bars = _bars([(3709, 3711), (3711.0, 3712.0), (3712, 3712)])
    t.tick(NOW)
    assert not [c for c in b.calls if c[0] == "close"]          # the broker's stop does it


def test_todays_3594_sell_would_stop_at_3604(tmp_path):
    t, b = trader(tmp_path, 3591.5, 3591.8)
    t.on_message(1, "GOLD SELL 3594 SL 3604 TP 3590", NOW, None)
    assert broker_sls(b) == [3604]


# --- 23 Dec 2026: his risky signals traded live at half the risk ---------------
def test_risky_signal_traded_live_at_half_risk(tmp_path):
    from tests.test_fendi import orders
    t, b = trader(tmp_path, 3695.0, 3695.3)
    t.on_message(1, PLAIN + " Risky", NOW, None)
    t2, b2 = trader(tmp_path / "n", 3695.0, 3695.3)
    t2.on_message(1, PLAIN, NOW, None)
    risky, normal = orders(b), orders(b2)
    assert len(risky) == 2 and t.live[1].risky and not t.paper.has(1)
    assert risky[0][2] == normal[0][2] == 0.01                   # the top 0.01 stays
    assert abs(risky[1][2] - normal[1][2] / 2) <= 0.011          # the 20% entry is half size
