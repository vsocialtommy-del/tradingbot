"""23 Dec 2026: Fendi claimed vs reality."""
from datetime import datetime, timedelta, timezone
import pandas as pd
from bot.fendi.scorecard import Scorecard, verdict
from tests.test_fendi import NOW, trader

ZONE = "GOLD SELL 3605 - 3614 SL 3616 TP1 3601"


def _m1(rows, start, offset=timedelta(hours=2)):
    idx = pd.date_range(start + offset, periods=len(rows), freq="1min", tz="UTC")
    return pd.DataFrame({"high": [r[0] for r in rows], "low": [r[1] for r in rows]}, index=idx)


def test_claim_in_zone_then_sl_is_flagged(tmp_path):
    t, b = trader(tmp_path, 3600.0, 3600.3)
    t.on_message(1, ZONE, NOW, None)
    assert 1 in t.card.rows
    t.on_message(2, "💵💵", NOW + timedelta(minutes=20), 1)
    t.on_message(3, "Gold Sell Running +70pips", NOW + timedelta(minutes=30), 99)   # reply to another msg
    r = t.card.rows[1]
    assert [m["kind"] for m in r["msgs"]] == ["claim", "claim"] and r["msgs"][1]["pips"] == 70
    bars = _m1([(3603, 3602)] * 10 + [(3607, 3604)] * 10 + [(3617, 3608)], NOW)
    t.card.market(bars, timedelta(hours=2), NOW + timedelta(hours=1))
    assert r["market"] == "SL first" and verdict(r) == "CLAIMED but hit SL"


def test_real_win_and_admitted_loss(tmp_path):
    c = Scorecard(tmp_path)
    t, b = trader(tmp_path / "t", 3600.0, 3600.3)
    t.on_message(1, ZONE, NOW, None)
    c.signal(1, t.live[1]); c.signal(2, t.live[1])
    c.rows[2]["posted"] = (NOW + timedelta(minutes=1)).isoformat()
    c.message(5, "SL risk hit sorry", NOW + timedelta(minutes=50), 2)
    bars = _m1([(3606, 3603)] * 3 + [(3604, 3600)], NOW)
    c.market(bars, timedelta(hours=2), NOW + timedelta(hours=1))
    assert c.rows[1]["market"] == "TP first" and verdict(c.rows[1]) == "real win"
    c.rows[2]["market"] = "SL first"
    assert verdict(c.rows[2]) == "loss, he admitted it"


def test_never_reached_zone_after_24h(tmp_path):
    c = Scorecard(tmp_path)
    t, b = trader(tmp_path / "t", 3590.0, 3590.3)
    t.on_message(1, ZONE, NOW, None)
    c.signal(1, t.live[1])
    bars = _m1([(3603, 3602)] * (25 * 60), NOW)
    c.market(bars, timedelta(hours=2), NOW + timedelta(hours=25))
    assert c.rows[1]["market"] == "never reached zone"


def test_csv_written_and_survives_restart(tmp_path):
    t, b = trader(tmp_path, 3600.0, 3600.3)
    t.on_message(1, ZONE, NOW, None)
    t.on_message(2, "💵", NOW, 1)
    assert (tmp_path / "scorecard.csv").exists()
    c2 = Scorecard(tmp_path)
    assert c2.rows[1]["msgs"][0]["kind"] == "claim"
    t.card.our_results({1: -12.5}, set(), set())
    assert t.card.rows[1]["our_pl"] == -12.5 and t.card.rows[1]["our_status"] == "closed"


def test_signal_open_before_a_restart_still_gets_on_the_scorecard(tmp_path):
    import json
    from bot.fendi.trader import FendiTrader
    t, b = trader(tmp_path, 3600.0, 3600.3)
    t.on_message(1, ZONE, NOW, None)
    (tmp_path / "scorecard.json").unlink()                 # as if the scorecard came in later
    t2 = FendiTrader(b, tmp_path / "state.json")
    t2.load()
    assert 1 in t2.card.rows


def test_finished_signal_still_recorded(tmp_path):
    t, b = trader(tmp_path, 3600.0, 3600.3)
    t.on_message(1, ZONE, NOW, None)
    t.card.rows.clear()
    t.live[1].done = True
    t.save()
    assert 1 in t.card.rows
