"""Turn a replay's broker deals into trades, then apply the profit lock and
the drawdown breaker afterwards (so one replay gives every lock version).

The replay runs with the profit lock and the drawdown breaker OFF. Here,
trade by trade in the order they opened:

* **Profit lock**: at the moment a trade opened, the day's closed P&L
  (FTMO day, 00:00 Prague = 23:00 UK, commission included, the same sum
  as :func:`bot.risk.xautism_risk.summarise_day`) and the day's best so
  far decide whether the bot would have been allowed to open it. If not,
  the trade is dropped and its money never happens.
* **Drawdown breaker**: half risk once the balance is £400 below its
  peak, a quarter at £600 (Claude FTMO's live rule); a trade's money is
  scaled by the multiplier at the time it opened.

What this can't see: a trade the lock stopped might have left a zone
fresh for a later day, and an open trade closing in profit after the lock
can lift the day back above the line (the bot would start again). Both
are rare and small.
"""

from __future__ import annotations

import re
from typing import Any, Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PRAGUE = ZoneInfo("Europe/Prague")
UK = ZoneInfo("Europe/London")
_TAG = re.compile(r"s=([0-9a-f]{8})")

LockRule = Callable[[float], "float | None"]


def lock_none(_peak: float) -> float | None:
    return None


def lock_half(after: float = 80.0) -> LockRule:
    """Live rule: once the day's best reaches ``after``, stop at half of it."""
    def rule(peak: float) -> float | None:
        return 0.5 * peak if peak >= after else None
    return rule


def lock_half_then_50(after: float = 80.0, switch: float = 100.0, give: float = 50.0) -> LockRule:
    """Half of the day's best until it reaches ``switch``, then never give
    back more than ``give``: best 80 stops at 40, 100 at 50, 150 at 100."""
    def rule(peak: float) -> float | None:
        if peak < after:
            return None
        return 0.5 * peak if peak < switch else peak - give
    return rule


def _utc(broker_ts: float) -> pd.Timestamp:
    from bot.backtest.replay.replay import broker_offset
    t = pd.Timestamp(broker_ts, unit="s", tz="UTC")
    return t - broker_offset(t)


def trades_from_deals(deals: list[dict[str, Any]], setups: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """One row per setup: its positions' deals summed."""
    by: dict[str, dict[str, Any]] = {}
    pos_key: dict[int, str] = {}
    for d in deals:
        if d["entry"] == 0:
            m = _TAG.search(d.get("comment") or "")
            if not m:
                continue
            pos_key[d["position_id"]] = m.group(1)
    for d in sorted(deals, key=lambda x: x["time"]):
        key = pos_key.get(d["position_id"])
        if key is None:
            continue
        r = by.setdefault(key, {"key": key, "events": [], "lots": 0.0, "open": None, "close": None,
                                "in_price": None, "direction": None})
        amt = float(d["profit"]) + float(d["commission"]) + float(d.get("swap", 0.0))
        t = _utc(d["time"])
        r["events"].append((t, amt, d["entry"], ftmo_day(t)))
        if d["entry"] == 0:
            r["lots"] += float(d["volume"])
            r["open"] = t if r["open"] is None else min(r["open"], t)
            if r["in_price"] is None:
                r["in_price"] = float(d["price"])
                r["direction"] = "BUY" if d["type"] == 0 else "SELL"
        else:
            r["close"] = t if r["close"] is None else max(r["close"], t)
    rows = []
    for key, r in by.items():
        s = setups.get(key, {})
        rows.append({
            "key": key, "opened": r["open"], "closed": r["close"],
            "direction": r["direction"], "tf": s.get("tf"), "kind": s.get("kind"),
            "entry": r["in_price"], "lots": round(r["lots"], 2),
            "pnl": round(sum(e[1] for e in r["events"]), 2),
            "events": r["events"],
        })
    df = pd.DataFrame(rows).sort_values("opened").reset_index(drop=True)
    return df


def trades_from_parts(parts: list[tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]]
                      ) -> pd.DataFrame:
    """Trades from several replays (e.g. the four quarters). Each replay
    numbers its tickets and setups from the start, so they're kept apart
    (key ``"<part>:<setup>"``)."""
    frames = []
    for i, (deals, setups) in enumerate(parts):
        t = trades_from_deals(deals, setups)
        t["key"] = f"{i}:" + t["key"]
        frames.append(t)
    return pd.concat(frames).sort_values("opened").reset_index(drop=True)


def ftmo_day(t: pd.Timestamp) -> str:
    return str(t.tz_convert(PRAGUE).date())


def apply_rules(trades: pd.DataFrame, lock: LockRule, *, breaker: bool = True,
                start_balance: float = 10_000.0,
                steps: tuple[tuple[float, float], ...] = ((600.0, 0.25), (400.0, 0.5)),
                ) -> pd.DataFrame:
    """Which trades happen under ``lock`` (+ the breaker), and their money."""
    taken: list[dict[str, Any]] = []
    by_day: dict[str, list[tuple]] = {}
    events: list[tuple[pd.Timestamp, float]] = []   # (time, amount) of taken trades
    for _, tr in trades.iterrows():
        t0 = tr["opened"]
        day = ftmo_day(t0)
        # The day's closed P&L and best so far, from the trades taken.
        realised = peak = 0.0
        for t, amt, entry, _d in sorted(e for e in by_day.get(day, []) if e[0] < t0):
            realised += amt
            if entry != 0:
                peak = max(peak, realised)
        line = lock(peak)
        if line is not None and realised <= line:
            continue
        mult = 1.0
        if breaker:
            bal = top = start_balance
            for t, amt in sorted(e for e in events if e[0] < t0):
                bal += amt
                top = max(top, bal)
            for below, m in steps:
                if top - bal >= below:
                    mult = m
                    break
        ev = [(t, amt * mult, entry, d) for t, amt, entry, d in tr["events"]]
        row = tr.to_dict()
        row["mult"] = mult
        row["pnl"] = round(sum(e[1] for e in ev), 2)
        row["_ev"] = ev
        taken.append(row)
        for e in ev:
            by_day.setdefault(e[3], []).append(e)
            events.append((e[0], e[1]))
    out = pd.DataFrame(taken)
    if len(out):
        out["day"] = out["closed"].map(ftmo_day)
    return out


def summary(t: pd.DataFrame, start_balance: float = 10_000.0) -> dict[str, Any]:
    if t.empty:
        return {"trades": 0}
    pnl = t["pnl"]
    # Balance after each close, in close order.
    ev = sorted((e[0], e[1]) for evs in t["_ev"] for e in evs)
    bal = start_balance + np.cumsum([a for _, a in ev])
    peak = np.maximum.accumulate(np.concatenate([[start_balance], bal]))[1:]
    dd = float((bal - peak).min()) if len(bal) else 0.0
    days = t.groupby("day")["pnl"].sum()
    weeks = t.assign(w=pd.to_datetime(t["day"]).dt.to_period("W")).groupby("w")["pnl"].sum()
    months = t.assign(m=pd.to_datetime(t["day"]).dt.to_period("M")).groupby("m")["pnl"].sum()
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    return {
        "trades": int(len(t)),
        "win_rate": round(len(wins) / len(t) * 100, 1),
        "net": round(float(pnl.sum()), 2),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "max_drawdown": round(dd, 2),
        "best_day": round(float(days.max()), 2),
        "worst_day": round(float(days.min()), 2),
        "days_traded": int(len(days)),
        "green_days": int((days > 0).sum()),
        "red_days": int((days < 0).sum()),
        "red_weeks": f"{int((weeks < 0).sum())} of {len(weeks)}",
        "red_months": f"{int((months < 0).sum())} of {len(months)}",
        "days_over_100": int((days >= 100).sum()),
    }
