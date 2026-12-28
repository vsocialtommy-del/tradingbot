"""Fendi: what he claims vs what really happened (23 Dec 2026, Tommy).

He often posts 💵 / "Running +X pips" while price is still inside his zone
(he counts from the far side), then doesn't count it as a loss if it later
hits his SL. This keeps an honest record of every signal:

* what he posted (zone, SL, TP1, risky or not)
* every follow-up from him about it: claims (💵, Running, +pips, TP hit) and
  losses he admits (risk hit, SL hit, failed)
* what price actually did from his own levels: did it reach his zone, then
  his TP1 or his SL first
* what it did to our account (£, all entries of that signal)

Saved to logs/fendi/scorecard.json and written out as scorecard.csv.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CLAIM = re.compile(r"💵|💰|🤑|✅|\bRUNNING\b|\+\s*\d+\s*PIPS?|\bTP\s*\d?\s*(HIT|DONE|SMASHED)", re.I)
LOSS = re.compile(r"\bRISK\s*HIT|\bSL\s*HIT|\bSTOP(PED)?\s*OUT|\bFAILED|\bAPOLOG|❌|\bHIT\s*SL", re.I)
PIPS = re.compile(r"\+\s*(\d+)\s*PIPS?", re.I)
WINDOW = timedelta(hours=24)       # how long we follow price after he posts


def _kind(text: str) -> str | None:
    if LOSS.search(text or ""):
        return "loss"
    if CLAIM.search(text or ""):
        return "claim"
    return None


def verdict(r: dict) -> str:
    claimed = any(c["kind"] == "claim" for c in r.get("msgs", []))
    admitted = any(c["kind"] == "loss" for c in r.get("msgs", []))
    m = r.get("market") or ""
    if m == "SL first":
        if admitted:
            return "loss, he admitted it"
        return "CLAIMED but hit SL" if claimed else "loss, never mentioned"
    if m == "TP first":
        return "real win"
    if m in ("never reached zone", "ran to TP without entry"):
        return "no entry" + (" (he still claimed)" if claimed else "")
    if m == "neither in 24h":
        return "no result in 24h"
    return "still running"


class Scorecard:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.path = self.folder / "scorecard.json"
        self.rows: dict[int, dict] = {}
        try:
            self.rows = {int(k): v for k, v in json.loads(self.path.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError):
            pass

    # ---- from the trader -------------------------------------------------
    def signal(self, msg_id: int, lv: Any) -> None:
        """A signal we're tracking (also called again when his levels change)."""
        r = self.rows.setdefault(msg_id, {"msgs": [], "market": None, "our_pl": None,
                                          "our_status": "waiting", "touched_at": None})
        r.update(posted=lv.posted, direction=lv.direction, near=lv.near,
                 top=lv.top or lv.near, bottom=lv.bottom or lv.near,
                 sl=lv.sl, sl_given=lv.sl_given, tp=lv.tp, tp_given=lv.tp_given,
                 risky=bool(getattr(lv, "risky", False)))

    def message(self, msg_id: int, text: str, when: datetime, reply_to: int | None) -> int | None:
        """One of his messages that isn't a signal. Returns the signal it was
        put against (or None if it isn't a claim / loss)."""
        kind = _kind(text)
        if kind is None:
            return None
        key = reply_to if reply_to in self.rows else self._guess(text, when)
        if key is None:
            return None
        pips = [int(x) for x in PIPS.findall(text or "")]
        self.rows[key]["msgs"].append({"id": msg_id, "t": when.isoformat(), "kind": kind,
                                       "pips": max(pips) if pips else None,
                                       "text": (text or "").strip()[:80],
                                       "price_state": self.rows[key].get("market") or "open"})
        return key

    def _guess(self, text: str, when: datetime) -> int | None:
        """Not a reply to the signal: the most recent one in the direction he
        names (any direction if he names none), posted in the last 24 h."""
        u = (text or "").upper()
        dirs = {d for d in ("BUY", "SELL") if d in u} or {"BUY", "SELL"}
        best = None
        for k, r in self.rows.items():
            if r.get("direction") not in dirs:
                continue
            t = datetime.fromisoformat(r["posted"])
            if t <= when and when - t <= WINDOW and (best is None or k > best):
                best = k
        return best

    # ---- from the run loop -----------------------------------------------
    def our_results(self, pl: dict[int, float], open_ids: set[int], waiting_ids: set[int]) -> None:
        """pl: £ per signal from closed deals; open/waiting: signals with an
        open position / an order still waiting."""
        for k, r in self.rows.items():
            if k in pl:
                r["our_pl"] = round(pl[k], 2)
            if k in open_ids:
                r["our_status"] = "open"
            elif k in waiting_ids:
                r["our_status"] = "waiting"
            elif k in pl:
                r["our_status"] = "closed"
            elif r.get("our_status") in ("waiting", "open"):
                r["our_status"] = "never filled"

    def market(self, bars: Any, offset: timedelta, now: datetime) -> None:
        """What price did from his levels: reached his zone? then TP1 or SL
        first? ``bars``: M1 candles (broker time labelled UTC)."""
        if bars is None or len(bars) == 0:
            return
        idx = bars.index
        hi, lo = bars["high"].to_numpy(float), bars["low"].to_numpy(float)
        for r in self.rows.values():
            if r.get("market") in ("TP first", "SL first", "never reached zone",
                                   "ran to TP without entry", "neither in 24h"):
                continue
            t0 = datetime.fromisoformat(r["posted"])
            i = idx.searchsorted(t0 + offset)
            end = idx.searchsorted(t0 + offset + WINDOW)
            if i >= len(idx):
                continue
            buy = r["direction"] == "BUY"
            near, sl, tp = r["near"], r["sl"], r["tp"]
            touched = None
            result = None
            for j in range(i, min(end, len(idx))):
                if touched is None:
                    if (buy and lo[j] <= near) or (not buy and hi[j] >= near):
                        touched = j
                    elif (buy and hi[j] >= tp) or (not buy and lo[j] <= tp):
                        result = "ran to TP without entry"
                        break
                    else:
                        continue
                hit_sl = (buy and lo[j] <= sl) or (not buy and hi[j] >= sl)
                hit_tp = (buy and hi[j] >= tp) or (not buy and lo[j] <= tp)
                if hit_sl:                       # both in one candle: count it as SL
                    result = "SL first"
                    break
                if hit_tp and j > touched:
                    result = "TP first"
                    break
            if touched is not None and r.get("touched_at") is None:
                r["touched_at"] = (idx[touched] - offset).isoformat()
            if result is None and now - t0 >= WINDOW and end <= len(idx):
                result = "neither in 24h" if touched is not None else "never reached zone"
            if result is not None:
                r["market"] = result

    # ---- output ----------------------------------------------------------
    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.rows, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)
        with (self.folder / "scorecard.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["posted_utc", "msg_id", "risky", "direction", "zone", "his_sl", "his_tp1",
                        "his_claims", "max_pips_claimed", "losses_he_admitted", "price_did",
                        "verdict", "our_status", "our_gbp", "his_messages"])
            for k in sorted(self.rows):
                r = self.rows[k]
                cl = [m for m in r["msgs"] if m["kind"] == "claim"]
                ls = [m for m in r["msgs"] if m["kind"] == "loss"]
                pips = [m["pips"] for m in cl if m["pips"]]
                w.writerow([r.get("posted", "")[:16], k, "yes" if r.get("risky") else "",
                            r.get("direction"), f"{r.get('bottom'):g}-{r.get('top'):g}",
                            r.get("sl"), r.get("tp"), len(cl), max(pips) if pips else "",
                            len(ls), r.get("market") or "still running", verdict(r),
                            r.get("our_status"), "" if r.get("our_pl") is None else r["our_pl"],
                            " | ".join(m["text"] for m in r["msgs"])])

    def summary(self) -> dict:
        v = [verdict(r) for r in self.rows.values()]
        done = [r for r in self.rows.values() if r.get("market") in ("TP first", "SL first")]
        return {"signals": len(self.rows),
                "he_claimed": sum(1 for r in self.rows.values() if any(m["kind"] == "claim" for m in r["msgs"])),
                "real_wins": v.count("real win"),
                "real_losses": sum(1 for r in done if r["market"] == "SL first"),
                "claimed_but_sl": v.count("CLAIMED but hit SL"),
                "our_gbp": round(sum(r["our_pl"] or 0 for r in self.rows.values()), 2)}
