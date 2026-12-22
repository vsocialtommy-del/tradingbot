"""Claude FTMO watches (logs only) M5 zones price charges into (22 Dec 2026)."""
import pandas as pd

import csv
from types import SimpleNamespace

from bot.main import BotLoopConfig, log_steep_watch, steep_approach_count
from bot.profiles import build_profile


def _df(bodies):
    """One candle per body (+ up, - down), then the forming candle."""
    o = [100.0] * (len(bodies) + 1)
    c = [100.0 + b for b in bodies] + [100.0]
    idx = pd.date_range("2026-12-22", periods=len(o), freq="5min", tz="UTC")
    return pd.DataFrame({"open": o, "high": [x + 1 for x in o], "low": [x - 1 for x in o], "close": c}, index=idx)


def test_counts_candles_moving_into_the_zone_closed_only():
    df = _df([1] * 3 + [-1] * 9)                     # 9 down candles: steep into a BUY zone
    assert steep_approach_count(df, "BUY") == 9
    assert steep_approach_count(df, "SELL") == 3
    assert steep_approach_count(_df([-1] * 11), "BUY") is None     # not enough closed candles


def test_doji_counts_for_neither_side():
    assert steep_approach_count(_df([0] * 12), "BUY") == 0


def test_only_the_last_12_closed_candles():
    df = _df([-1] * 20 + [1] * 12)
    assert steep_approach_count(df, "BUY") == 0 and steep_approach_count(df, "SELL") == 12


def test_watch_on_for_claude_ftmo_off_elsewhere():
    assert build_profile("m1", plan=True)[0].m5_steep_watch == 9
    assert BotLoopConfig().m5_steep_watch is None
    assert not hasattr(BotLoopConfig(), "m5_steep_skip")          # watch only: nothing is skipped


def test_watch_writes_one_csv_line(tmp_path):
    p = tmp_path / "steep_watch.csv"
    cfg = SimpleNamespace(bot_name="CLAUDE FTMO")
    z = SimpleNamespace(direction="BUY", bottom=3600.0, top=3608.5)
    log_steep_watch(cfg, z, "abc", 10, 3608.1, 3608.4, path=p)
    log_steep_watch(cfg, z, "def", 9, 3608.0, 3608.3, path=p)
    rows = list(csv.DictReader(p.open()))
    assert len(rows) == 2 and rows[0]["candles_into_zone_of_12"] == "10" and rows[0]["zone_top"] == "3608.50"
