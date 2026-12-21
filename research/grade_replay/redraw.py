"""Redraw the 71 replay blind pictures with the bot's current blind-picture
code (21 Dec 2026: zoomed out to 120 candles before the zone, line chart half).

Research only: needs the FTMO M5 candles (bt_ftmo/m5.pkl, broker time) and
the replay setups (bt_ftmo/bos_*.pkl), which are not in the repo.

    python research/grade_replay/redraw.py
"""
from __future__ import annotations

import json
import pickle
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bot.backtest.replay.replay import broker_offset  # noqa: E402
from bot.journal.journal import blind_window, h1_trend_at  # noqa: E402
from bot.journal.trade_chart import ChartTrade, Layer, render_blind  # noqa: E402

HERE = Path(__file__).resolve().parent
BT = ROOT / "bt_ftmo"


def m5_utc() -> pd.DataFrame:
    m5 = pd.read_pickle(BT / "m5.pkl")
    off = pd.Series([broker_offset(t) for t in m5.index.normalize().unique()],
                    index=m5.index.normalize().unique())
    m5 = m5.copy()
    m5.index = m5.index - pd.to_timedelta(off.reindex(m5.index.normalize()).to_numpy())
    return m5


def zone_formed(m5: pd.DataFrame, opened: pd.Timestamp, s: dict) -> pd.Timestamp | None:
    """The candle that made the zone's far edge (the bottom of a W / top of an M)."""
    back = m5[(m5.index < opened) & (m5.index >= opened - timedelta(hours=22))]
    if s["direction"] == "BUY":
        hit = back[(back["low"] - float(s["zone_bottom"])).abs() < 0.005]
    else:
        hit = back[(back["high"] - float(s["zone_top"])).abs() < 0.005]
    if len(hit):
        return hit.index[-1]
    near = back.tail(60)               # edge not an exact candle price: nearest candle to it
    if not len(near):
        return None
    if s["direction"] == "BUY":
        return (near["low"] - float(s["zone_bottom"])).abs().idxmin()
    return (near["high"] - float(s["zone_top"])).abs().idxmin()


def main() -> None:
    m5 = m5_utc()
    answers = {a["key"]: a["replay_key"] for a in json.loads((BT / "grade_replay_answers.json").read_text())}
    setups: dict[str, dict] = {}
    for z in json.loads((HERE / "zones.json").read_text()):
        start, k = answers[z["key"]].split(":")
        if start not in setups:
            setups[start] = pickle.load(open(BT / f"bos_{start}.pkl", "rb"))["setups"]
        s = setups[start][k]
        opened = pd.Timestamp(z["opened_at"])
        zf = zone_formed(m5, opened, s)
        window = blind_window(m5, opened.to_pydatetime(), zf.to_pydatetime() if zf is not None else None, "M5")
        _, _, _, ema = h1_trend_at(m5[(m5.index > opened - timedelta(days=5)) & (m5.index <= opened)],
                                   opened.to_pydatetime(), 50)
        e = float(s["entry"])
        lay = Layer("L1", 0.0, opened.to_pydatetime(), e, opened.to_pydatetime(), e, 0.0)
        t = ChartTrade("CLAUDE FTMO", 0, z["key"], s["direction"], "M5", s.get("kind") or "W/M", [lay],
                       float(s["zone_top"]), float(s["zone_bottom"]),
                       zf.to_pydatetime() if zf is not None else None, e, float(s["sl"]), float(s["tp"]))
        (HERE / z["file"]).write_bytes(render_blind(t, window, ema))
        print(z["key"], "ok" if zf is not None else "ok (zone time not found)")


if __name__ == "__main__":
    main()
