"""Save MT5 candle history to the laptop, for backtests (Tommy, 14 Dec 2026).

Reads the M1 and M5 XAUUSD candles (with the spread) from each bot's own
MT5 terminal and saves them as MT5 "Export bars" files, the format the
backtest already reads (:func:`bot.backtest.replay.market.load_mt5_bars`):

    logs/candles/M1/<account>/XAUUSD_M1.csv    Claude FTMO's terminal
    logs/candles/M5/<account>/XAUUSD_M5.csv    the demo copy's terminal

    python -m bot.data.export_candles               # both, last 400 days
    python -m bot.data.export_candles --days 60 --bot m1

Read only: it attaches to the terminal that is already open (no log in, no
password used), reads candles and lets go. It places, changes and closes
nothing, and the bots keep running. Only ``MT5_PATH`` is read from the
.env files, and nothing from them is printed.

MT5 only hands out as many candles as its "Max bars in chart" setting
allows (Tools > Options > Charts). If the history comes back shorter than
asked, the script says so.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bot.execution.mt5_connector import mt5

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "logs" / "candles"
SYMBOL = "XAUUSD"
# bot slot -> (env file, folder name, label)
BOTS = {"m1": (".env.m1", "M1", "Claude FTMO"), "m5": (".env", "M5", "demo copy")}
CHUNK = timedelta(days=30)
HEADER = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>"


def to_mt5_export(rates: np.ndarray | pd.DataFrame, digits: int = 2) -> str:
    """MT5 rates (``time`` in broker seconds, ``spread`` in points) as the
    text of an MT5 "Export bars" file: tab separated, oldest first, one
    row per candle, duplicates dropped."""
    d = pd.DataFrame(rates)
    if d.empty:
        return HEADER + "\n"
    d = d.drop_duplicates("time").sort_values("time")
    t = pd.to_datetime(d["time"], unit="s")
    f = f"{{:.{digits}f}}"
    lines = [HEADER]
    for ts, o, h, lo, c, tv, rv, sp in zip(
        t, d["open"], d["high"], d["low"], d["close"], d["tick_volume"],
        d.get("real_volume", pd.Series(0, index=d.index)), d["spread"],
    ):
        lines.append("\t".join([
            ts.strftime("%Y.%m.%d"), ts.strftime("%H:%M:%S"),
            f.format(o), f.format(h), f.format(lo), f.format(c),
            str(int(tv)), str(int(rv)), str(int(sp)),
        ]))
    return "\n".join(lines) + "\n"


def read_rates(symbol: str, timeframe: int, start: datetime, end: datetime) -> np.ndarray:
    """All candles from ``start`` to ``end``, read a month at a time."""
    parts = []
    t = start
    while t < end:
        r = mt5.copy_rates_range(symbol, timeframe, t, min(t + CHUNK, end))
        if r is not None and len(r):
            parts.append(r)
        t += CHUNK
    return np.concatenate(parts) if parts else np.array([])


def export_slot(slot: str, days: int, timeframes: list[str], root: Path = ROOT,
                out_dir: Path = OUT_DIR, symbol: str = SYMBOL) -> list[str]:
    """Save one bot's candles. Returns the lines to print."""
    from dotenv import dotenv_values

    env_file, name, label = BOTS[slot]
    env_path = root / env_file
    if not env_path.exists():
        return [f"{name} ({label}): {env_file} not found, skipped"]
    path = dotenv_values(env_path).get("MT5_PATH")
    kwargs = {"path": path} if path else {}
    if not mt5.initialize(**kwargs):
        return [(f"{name} ({label}): couldn't reach its MT5 terminal ({mt5.last_error()}). "
                 "Is MT5 open?")]
    out = []
    try:
        info = mt5.account_info()
        if info is None:
            return [f"{name} ({label}): MT5 is open but not logged in"]
        if not mt5.symbol_select(symbol, True) or mt5.symbol_info(symbol) is None:
            like = [x.name for x in (mt5.symbols_get(f"*{symbol[:3]}*") or [])][:10]
            return [f"{name} ({label}): no symbol {symbol} in this MT5"
                    + (f" (similar: {', '.join(like)})" if like else "")]
        sym = mt5.symbol_info(symbol)
        digits = int(getattr(sym, "digits", 2) or 2)
        end = datetime.now(timezone.utc) + timedelta(days=1)
        start = end - timedelta(days=days + 1)
        folder = out_dir / name / str(info.login)
        folder.mkdir(parents=True, exist_ok=True)
        for tf in timeframes:
            rates = read_rates(symbol, getattr(mt5, f"TIMEFRAME_{tf}"), start, end)
            file = folder / f"{symbol}_{tf}.csv"
            file.write_text(to_mt5_export(rates, digits), encoding="utf-8")
            if not len(rates):
                out.append(f"{name} ({label}) {tf}: no candles came back from MT5")
                continue
            first = datetime.fromtimestamp(int(rates["time"].min()), timezone.utc)
            last = datetime.fromtimestamp(int(rates["time"].max()), timezone.utc)
            line = (f"{name} ({label}) {tf}: {len(np.unique(rates['time'])):,} candles, "
                    f"{first:%d %b %Y} to {last:%d %b %Y %H:%M} -> {file.relative_to(root)}")
            if first > start + timedelta(days=7):
                line += ("\n   shorter than asked: raise Tools > Options > Charts > "
                         "Max bars in chart in this MT5, restart it, and run again")
            out.append(line)
    finally:
        mt5.shutdown()   # lets go of the terminal; the terminal stays open
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=400)
    ap.add_argument("--bot", choices=["m1", "m5", "both"], default="both")
    ap.add_argument("--tf", nargs="+", default=["M1", "M5"], choices=["M1", "M5", "M15", "H1"])
    ap.add_argument("--symbol", default=SYMBOL, help="e.g. BTCUSD (default XAUUSD)")
    args = ap.parse_args()
    for slot in (["m1", "m5"] if args.bot == "both" else [args.bot]):
        for line in export_slot(slot, args.days, args.tf, symbol=args.symbol):
            print(line)


if __name__ == "__main__":
    main()
