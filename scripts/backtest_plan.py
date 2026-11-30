"""Replay the live Claude FTMO bot over MT5-exported bars.

    # 1. once: the "can anything trade this minute" map for the period
    python scripts/backtest_plan.py prep M1.csv M5.csv --start 2025-11-14 --end 2026-11-14

    # 2. replay (split into pieces to run side by side; split on a weekend)
    python scripts/backtest_plan.py run --start 2025-11-14 --end 2026-02-14 --out q1.pkl

    # 3. the profit-lock versions side by side
    python scripts/backtest_plan.py report q1.pkl q2.pkl q3.pkl q4.pkl

    # proof the speed-ups change nothing: one day both ways
    python scripts/backtest_plan.py check --start 2026-01-13 --end 2026-01-14

M1.csv / M5.csv: MT5 "Export bars" files (XAUUSD). The M5 file needs
17 months before --start (the bot looks back 100,000 M5 candles); the M1
file a few days. Everything is saved in ``backtest_work/``. See
:mod:`bot.backtest.replay.replay` for what is and isn't simulated.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from loguru import logger

WORK = Path("backtest_work")


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def prep(a: argparse.Namespace) -> None:
    from bot.backtest.replay.market import load_mt5_bars
    from bot.backtest.replay.prefilter import build_near, fvg_touch_times, zone_spans
    from bot.profiles import build_profile

    WORK.mkdir(exist_ok=True)
    m1 = load_mt5_bars(a.m1)
    m5 = load_mt5_bars(a.m5)
    start, end = _ts(a.start), _ts(a.end)
    m1 = m1[m1.index >= start - pd.Timedelta(days=30)]
    cfg, p1 = build_profile("m1", plan=True)
    pc = cfg.plan
    s1 = zone_spans(m1, p1, "M1", window=cfg.ohlc_count, from_time=start)
    s5 = zone_spans(m5, pc.m5_pipeline, "M5", window=None, from_time=start)
    f1 = fvg_touch_times(m1, from_time=start, bar=pd.Timedelta(minutes=1))
    f5 = fvg_touch_times(m5, from_time=start, bar=pd.Timedelta(minutes=5))
    near = build_near(m1, s1, s5, f1, f5, start=start, end=end)
    m1.to_pickle(WORK / "m1.pkl")
    m5.to_pickle(WORK / "m5.pkl")
    with open(WORK / "near.pkl", "wb") as f:
        pickle.dump(near, f)
    any_ = near["m1z"] | near["fvg1"] | near["need_m5"]
    print(f"M1 zones {len(s1)}, M5 zones {len(s5)}, FVG gaps M1 {len(f1)} M5 {len(f5)}; "
          f"minutes in reach {int(any_.sum())} of {len(any_)}")


def _replay(start: str, end: str, every_minute: bool = False):
    from bot.backtest.replay.replay import Replay

    m1 = pd.read_pickle(WORK / "m1.pkl")
    m5 = pd.read_pickle(WORK / "m5.pkl")
    with open(WORK / "near.pkl", "rb") as f:
        near = pickle.load(f)
    r = Replay(m1, m5, near, start=_ts(start), end=_ts(end), every_minute=every_minute,
               state_dir=str(WORK / f"state_{start}"))
    res = r.run()
    return res, r.broker.deals


def run(a: argparse.Namespace) -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    logger.add(WORK / f"replay_{a.start}.log", level="INFO", rotation="200 MB", retention=2)
    res, deals = _replay(a.start, a.end)
    with open(a.out, "wb") as f:
        pickle.dump({"setups": res.setups, "deals": deals, "stats": res.stats,
                     "start": a.start, "end": a.end}, f)
    print(f"done: {res.stats}")


def check(a: argparse.Namespace) -> None:
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    fast, _ = _replay(a.start, a.end)
    full, _ = _replay(a.start, a.end, every_minute=True)

    def sig(r):
        return [(x.comment[-8:], x.direction, x.volume, x.open_price, x.close_price, x.reason)
                for x in r.legs]
    same = sig(fast) == sig(full)
    print(f"fast {len(fast.legs)} closes, balance {fast.stats['balance']}; "
          f"every minute {len(full.legs)} closes, balance {full.stats['balance']}; same: {same}")
    for x, y in zip(sig(fast), sig(full)):
        if x != y:
            print("  fast ", x)
            print("  every", y)


def report(a: argparse.Namespace) -> None:
    from bot.backtest.replay.report import (
        apply_rules,
        lock_half,
        lock_half_then_50,
        lock_none,
        summary,
        trades_from_deals,
    )
    deals: list = []
    setups: dict = {}
    for p in a.parts:
        with open(p, "rb") as f:
            d = pickle.load(f)
        deals += d["deals"]
        setups.update(d["setups"])
    trades = trades_from_deals(deals, setups)
    variants = {
        "No lock": lock_none,
        "Half of best (live, from +£80)": lock_half(80.0),
        "Half to +£100, then best - £50": lock_half_then_50(80.0, 100.0, 50.0),
    }
    rows = {}
    for name, rule in variants.items():
        t = apply_rules(trades, rule)
        rows[name] = summary(t)
        t.drop(columns=["events", "_ev"]).to_csv(WORK / f"trades_{name[:12].replace(' ', '_')}.csv",
                                                 index=False)
    print(pd.DataFrame(rows).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("m1")
    p.add_argument("m5")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    r = sub.add_parser("run")
    r.add_argument("--start", required=True)
    r.add_argument("--end", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--start", required=True)
    c.add_argument("--end", required=True)
    rep = sub.add_parser("report")
    rep.add_argument("parts", nargs="+")
    a = ap.parse_args()
    {"prep": prep, "run": run, "check": check, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
