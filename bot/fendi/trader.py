"""Trading Fendi's signals on the CLAUDE DEMO account (18 Dec 2026).

Backtest (his non-risky signals, FTMO candles, £100 a signal, 6 months):
88 signals traded, 52% in profit, +£449, max drawdown -£224. Rules:

* his "Risky" / "High risk" signals are traded live too (23 Dec 2026, Tommy),
  same rules at half the risk (£50); before that they were tracked on paper
* after he posts (23 Dec 2026, Tommy): 5 layers spread evenly from his zone
  edge to 20% in, each double the one before (1-2-4-8-16), £100 in all at
  his SL (e.g. 0.01 / 0.02 / 0.04 / 0.08 / 0.16). A one-price signal stacks
  them all on his line. Backtest (his last 6 months): +£555 vs +£551 for the
  old two entries, average loss £41 vs £84. Before 23 Dec: 0.01 at the
  edge + the rest at 20% in (LADDER = False). Limit orders;
  any entry price has already passed goes in at market (not past his SL)
* no one-visit rule (23 Dec 2026, Tommy): the 20% order keeps waiting after
  price taps his zone and closes back out (backtest: +£622 vs +£273 with it);
  it's still cancelled by his first reply, "Running", his TP hit first, or 4 h
* his SL (22 Dec 2026, Tommy): a plain SL is a hard stop at the broker on
  his number. Only when he writes "M5 close" (in the signal, or edited in
  later while we're still in) is it the M5 rule: out when an M5 candle opens
  AND closes past his SL, with a backup broker SL 10 pts past it. While his
  SL isn't given yet, the stand-in SL works the M5 way too
* £100 risk is measured to his SL; TP at his TP1 (TP open: 4 pts past the
  zone edge)
* orders still waiting are cancelled at his first follow-up message or after 4 h
* one price on its own ("GOLD SELL SLOWLY 3610", 22 Dec 2026): the whole
  £100 goes on that line, stop 10 pts past it until his SL arrives; if he
  then edits it into a zone, orders not yet filled switch to the zone rules
* a price on its own ("3657", 24 Dec 2026, Tommy): he sometimes posts the
  number first and adds "Gold Sell" seconds later. Taken straight away as a
  one-price signal, the direction from where price is (above price = sell,
  below = buy), only within BARE_MAX_PTS of price. If his edit then says the
  other direction, everything from the guess is closed / cancelled and his
  edit is traded instead
* any "Running" message from him, whatever it replies to (22 Dec 2026),
  cancels every order still waiting in that direction: the move has gone
* his first follow-up (a reply to the signal): "risk hit" / "failed" closes
  everything; anything else (his 💵): the 2 filled layers nearest his zone
  edge are closed if in profit (1 if only 2 filled, so one is always left)
  (24 Dec 2026, Tommy); every layer left then shares ONE stop at the entry
  of the nearest layer left, so if price comes back that one closes at
  break even and the deeper ones close in profit. If price is not past that
  entry yet, each layer in profit gets its own break even instead; layers
  in a loss keep his SL
* 30 Dec 2026 (Tommy): the 5 layers now spread from his edge right to the far
  edge of his zone (still 1-2-4-8-16, £risk in all at his SL; the deepest stays
  at least MIN_SL_GAP pts off his SL). At his first message (not "risk hit"),
  straight away and whatever price is doing: orders still waiting are
  cancelled, every filled layer closes (profit or not) EXCEPT the deepest one,
  which stays with its SL moved to its own entry (break even). If the deepest
  is in a loss right then, it keeps his SL until price is back past its entry,
  then goes to break even. Test on his 13 signals 22-30 Dec (his account's M1
  candles, same £ risk): +£145 vs -£47 the old way. Old way: LADDER_FULL_ZONE /
  KEEP_DEEPEST = False
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from loguru import logger

from bot.fendi.paper import PaperBook
from bot.fendi.scorecard import Scorecard
from bot.fendi.parse import M5_CLOSE, Signal, levels_only, parse_bare_price, parse_levels, parse_signal, reply_kind

SYMBOL = "XAUUSD"
RISK_GBP = 100.0
BACKUP_PTS = 10.0             # broker SL this far past his SL (bot-down backup)
TOP_LOTS = 0.01               # the small entry at the top of his zone
RISKY_FRAC = 0.5              # his risky signals: half the risk (23 Dec 2026)
REPLY_TAKE = 0.25             # 23 Dec 2026: close 25% of an entry in profit at his first reply
LADDER = True                 # 23 Dec 2026 (Tommy): 5 layers edge -> 20% in, each double the one before
LADDER_N = 5                  # layers, evenly spaced; sizes 1-2-4-8-16 x a unit, £risk in all
BARE_MAX_PTS = 20.0           # 24 Dec 2026 (Tommy): a bare price is only a signal this close to price
LADDER_CLOSE_N = 2            # 24 Dec 2026 (Tommy): at his first reply close the 2 filled layers nearest the edge (always leave 1)
SHARED_BE = True              # 24 Dec 2026 (Tommy): the layers left share one SL at the nearest one's entry
LADDER_FULL_ZONE = True       # 30 Dec 2026 (Tommy): layers from his edge to the far edge (False: to 20% in)
MIN_SL_GAP = 2.0              # 30 Dec 2026: the deepest layer stays at least this far off his SL
KEEP_DEEPEST = True           # 30 Dec 2026 (Tommy): his first message closes all but the deepest, that one to BE
BE_ROOM = 0.5                 # 30 Dec 2026: price must be this far past an entry before its SL goes there
ONE_VISIT = False             # 23 Dec 2026: off (an M1 close back out no longer cancels)
_RUNNING = re.compile(r"\bRUNNING\b", re.I)
PENDING_FOR = timedelta(hours=4)
FENDI_MAGIC = 771100          # tags the demo's Fendi orders


class Broker(Protocol):       # the parts of MT5Connector used here
    def get_current_price(self, symbol: str) -> dict[str, Any]: ...
    def calc_loss_per_lot(self, symbol: str, direction: str, entry: float, sl: float) -> float | None: ...
    def place_limit_order(self, symbol, direction, lot_size, price, sl=None, tp=None, comment="") -> int: ...
    def get_ohlc(self, symbol: str, timeframe: str, count: int) -> Any: ...
    def place_market_order(self, symbol, direction, lot_size, sl=None, tp=None, comment="") -> int: ...
    def cancel_pending_order(self, ticket: int) -> None: ...
    def get_pending_orders(self, symbol: str | None = None) -> list[dict[str, Any]]: ...
    def get_open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]: ...
    def modify_order(self, ticket: int, sl: float | None = None, tp: float | None = None) -> None: ...
    def close_position(self, ticket: int, partial_lots: float | None = None) -> None: ...


@dataclass
class Leg:
    """One entry: 'top' (0.01 at his zone edge) or '20' (the rest, 20% in)."""
    name: str
    ticket: int               # order ticket (= position ticket once filled)
    entry: float
    lots: float
    be: bool = False          # SL moved to break even at his message
    done: bool = False


def _m5(text: str) -> bool:
    return bool(M5_CLOSE.search((text or "").upper()))


@dataclass
class Live:
    """One of his signals the demo is trading."""
    msg_id: int
    direction: str
    near: float               # his zone edge price reaches first
    entry: float              # 20% in
    sl: float                 # his SL (the M5 rule line)
    tp: float
    posted: str               # ISO UTC
    backup: float = 0.0       # broker SL (10 pts past his)
    legs: list[Leg] = field(default_factory=list)
    touched: bool = False     # price has been in his zone
    touch_bar: int = 0        # M1 candle (open time) when it first touched
    replied: bool = False
    done: bool = False
    last_bar: int = 0         # last M5 candle checked for the SL rule
    note: str = ""
    # 21 Dec 2026: he often posts the zone first and the SL / TP later
    top: float = 0.0
    bottom: float = 0.0
    sl_given: bool = True     # False: SL is the zone's far edge until his arrives
    tp_given: bool = True     # False: TP is 4 pts past the zone until his arrives
    line: bool = False        # 22 Dec 2026: one price only, the whole entry on that line
    tp_armed: bool = False    # price has been on the zone side of his TP since he posted
    m5_close: bool = False    # 22 Dec 2026: he wrote "M5 close" (else his SL is a hard stop)
    risky: bool = False       # 23 Dec 2026: his risky signal, traded at half the risk
    guessed: bool = False     # 24 Dec 2026: a bare price, direction worked out from where price was
    reply_wait: str = ""      # 28 Dec 2026: his first message came with price still in his zone;
                              # its reply kind, acted on once price is back out of the zone
    be_wait: bool = False     # 28 Dec 2026: edge layers closed; break even waits for price
                              # halfway from his edge to his TP
    deep_be: bool = False     # 30 Dec 2026: the deepest layer left waits for price to be back
                              # past its entry, then its SL goes to that entry

    @property
    def hard(self) -> bool:
        """His SL sits at the broker as a hard stop (a plain SL he gave)."""
        return self.sl_given and not self.m5_close

    def broker_sl(self) -> float:
        return round(self.sl if self.hard else self.sl - self.d * BACKUP_PTS, 2)

    def stop_text(self) -> str:
        return (f"hard SL {self.sl:g}" if self.hard
                else f"out on an M5 open+close past {self.sl:g}, backup SL {self.backup:g}")

    @property
    def d(self) -> int:
        return 1 if self.direction == "BUY" else -1


@dataclass
class FendiTrader:
    broker: Broker
    state_file: Path
    risk: float = RISK_GBP
    live: dict[int, Live] = field(default_factory=dict)
    last_msg_id: int = 0
    seen: set[int] = field(default_factory=set)   # messages already read as a signal
    paper: PaperBook | None = None                # his risky signals, traded on paper (21 Dec 2026)
    card: Scorecard | None = None                 # 23 Dec 2026: what he claims vs what happened

    def _risk(self, risky: bool) -> float:
        return self.risk * (RISKY_FRAC if risky else 1.0)

    def __post_init__(self) -> None:
        if self.paper is None and self.state_file is not None:
            self.paper = PaperBook(self.broker, Path(self.state_file).parent, self.risk)
        if self.card is None and self.state_file is not None:
            self.card = Scorecard(Path(self.state_file).parent)

    # ---- state -----------------------------------------------------------
    def load(self) -> None:
        try:
            raw = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            return
        self.last_msg_id = int(raw.get("last_msg_id", 0))
        if self.paper is not None:
            self.paper.from_state(raw.get("paper", {}))
        for k, v in raw.get("live", {}).items():
            legs = [Leg(**g) for g in v.pop("legs", [])]
            self.live[int(k)] = Live(**v, legs=legs)
        if self.card is not None:                 # signals already open go on the scorecard too
            for k, v in self.live.items():
                if k not in self.card.rows:
                    self.card.signal(k, v)

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        live = {k: asdict(v) for k, v in self.live.items() if not v.done}
        tmp = self.state_file.with_suffix(".tmp")
        paper = self.paper.to_state() if self.paper is not None else {}
        tmp.write_text(json.dumps({"last_msg_id": self.last_msg_id, "live": live, "paper": paper}, indent=1))
        tmp.replace(self.state_file)
        if self.card is not None:
            try:
                for k, v in self.live.items():        # finished ones too (23 Dec 2026)
                    if not v.done or k not in self.card.rows:
                        self.card.signal(k, v)
                self.card.save()
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: scorecard save failed ({exc})")

    # ---- messages --------------------------------------------------------
    def on_message(self, msg_id: int, text: str, when: datetime, reply_to: int | None) -> None:
        """Every new message in his group, oldest first."""
        if msg_id <= self.last_msg_id:
            return
        self.last_msg_id = msg_id
        try:
            if self.card is not None and parse_signal(text) is None:
                try:
                    self.card.message(msg_id, text, when, reply_to)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"fendi: scorecard note failed ({exc})")
            if _RUNNING.search(text) and parse_signal(text) is None:
                self._running_cancels(text, when)
            if reply_to is not None and reply_to in self.live:
                lv = self.live[reply_to]
                if levels_only(text):                     # "SL 3631 TP1 3645" as a reply
                    self._update_levels(lv, *parse_levels(text), "his reply", _m5(text))
                else:
                    self._on_reply(lv, text)
            elif reply_to is None:
                sig = parse_signal(text)
                same = self._same_zone(sig) if sig is not None else None
                psame = self._paper_same_zone(sig) if sig is not None and same is None else None
                lsame = self._line_for_zone(sig, when) if sig is not None and same is None and psame is None else None
                if lsame is not None:                     # his line, now posted as a zone
                    self.seen.add(msg_id)
                    self._line_to_zone(lsame, sig, "his repost")
                elif psame is not None:                     # a paper one posted again with levels
                    self.seen.add(msg_id)
                    self.paper.levels(psame, sig.sl if sig.sl_given else None, sig.tp1)
                elif same is not None:                      # the zone again, now with levels
                    self.seen.add(msg_id)
                    self._update_levels(same, sig.sl if sig.sl_given else None, sig.tp1, "his repost",
                                        sig.m5_close)
                elif sig is not None:
                    self.seen.add(msg_id)
                    self._on_signal(msg_id, sig, when)
                elif levels_only(text) and (lv := self._waiting_for_levels(when)) is not None:
                    self._update_levels(lv, *parse_levels(text), "his next message", _m5(text))
                elif (bare := parse_bare_price(text)) is not None and (bsig := self._bare_signal(bare)) is not None:
                    self.seen.add(msg_id)
                    self._on_signal(msg_id, bsig, when)
                    if msg_id in self.live:
                        self.live[msg_id].guessed = True
                else:
                    logger.info(f"fendi: message {msg_id} not a signal: {text[:70]!r}")
            elif self.paper is not None and self.paper.has(reply_to):   # a paper (risky) one
                if levels_only(text):
                    self.paper.levels(reply_to, *parse_levels(text))
                else:
                    self.paper.reply(reply_to, text, when)
            else:
                logger.info(f"fendi: message {msg_id} (a reply to {reply_to}) ignored: {text[:70]!r}")
        finally:
            self.save()

    def on_edit(self, msg_id: int, text: str, when: datetime, reply_to: int | None) -> None:
        """He edited a message (21 Dec 2026: he often adds the SL / TP later)."""
        try:
            if self.paper is not None and self.paper.has(msg_id):
                sig = parse_signal(text)
                sl, tp = parse_levels(text)
                if sig is not None:
                    sl, tp = (sig.sl if sig.sl_given else None), sig.tp1
                self.paper.levels(msg_id, sl, tp)
            elif msg_id in self.live and self.live[msg_id].guessed and (sig := parse_signal(text)) is not None \
                    and sig.direction != self.live[msg_id].direction:
                self._wrong_guess(self.live[msg_id], sig, when)
            elif msg_id in self.live and self.live[msg_id].line and (sig := parse_signal(text)) is not None \
                    and not sig.line and sig.direction == self.live[msg_id].direction:
                self._line_to_zone(self.live[msg_id], sig, "his edit")
            elif msg_id in self.live:
                sig = parse_signal(text)
                sl, tp = parse_levels(text)
                if sig is not None:
                    sl, tp = (sig.sl if sig.sl_given else None), sig.tp1
                self._update_levels(self.live[msg_id], sl, tp, "his edit", _m5(text))
            elif reply_to is None and msg_id not in self.seen:
                sig = parse_signal(text)
                if sig is not None:                       # became a signal when he edited it
                    self.seen.add(msg_id)
                    self._on_signal(msg_id, sig, when)
                else:
                    logger.info(f"fendi: edited message {msg_id} not a signal: {text[:70]!r}")
            elif reply_to is not None and reply_to in self.live and levels_only(text):
                self._update_levels(self.live[reply_to], *parse_levels(text), "his edited reply", _m5(text))
        finally:
            self.save()

    def _bare_signal(self, price: float) -> Signal | None:
        """A bare price as his one-price signal: above price = sell, below = buy."""
        px = self.broker.get_current_price(SYMBOL)
        mid = (float(px["bid"]) + float(px["ask"])) / 2
        gap = price - mid
        if abs(gap) > BARE_MAX_PTS or abs(gap) < 0.01:
            logger.info(f"fendi: bare price {price:g} is {gap:+.2f} from price {mid:.2f}: not taken")
            return None
        direction = "SELL" if gap > 0 else "BUY"
        logger.info(f"fendi: bare price {price:g}, price {mid:.2f}: read as Gold {direction} {price:g}")
        return parse_signal(f"Gold {direction} {price:g}")

    def _wrong_guess(self, lv: Live, sig: Signal, when: datetime) -> None:
        """His edit says the other direction: undo the guess, trade his edit."""
        for g in self._legs(lv):
            if self._pending(g) is not None:
                self._cancel(g, "his edit says the other direction")
            elif (pos := self._position(g)) is not None:
                self.broker.close_position(pos["ticket"])
                g.done = True
                logger.info(f"fendi: {lv.msg_id} {g.name} closed: his edit says {sig.direction}")
        lv.done = True
        del self.live[lv.msg_id]
        self._on_signal(lv.msg_id, sig, when)

    def _paper_same_zone(self, sig: Signal) -> int | None:
        if self.paper is None:
            return None
        for k, p in self.paper.trades.items():
            if (not p.done and p.direction == sig.direction
                    and abs(p.top - sig.top) < 0.01 and abs(p.bottom - sig.bottom) < 0.01):
                return k
        return None

    def _same_zone(self, sig: Signal) -> Live | None:
        for lv in self.live.values():
            if (not lv.done and lv.direction == sig.direction
                    and abs(lv.top - sig.top) < 0.01 and abs(lv.bottom - sig.bottom) < 0.01):
                return lv
        return None

    def _line_for_zone(self, sig: Signal, when: datetime) -> Live | None:
        """A live one-price signal that this zone (posted within the hour) belongs to."""
        if sig.line:
            return None
        for lv in self.live.values():
            if (lv.line and not lv.done and not lv.replied and lv.direction == sig.direction
                    and sig.bottom - 0.01 <= lv.near <= sig.top + 0.01
                    and when - datetime.fromisoformat(lv.posted) <= timedelta(hours=1)):
                return lv
        return None

    def _line_to_zone(self, lv: Live, sig: Signal, how: str) -> None:
        """He turned his one-price line into a zone: orders not yet filled move
        to the zone rules (0.01 at the top + the rest 20% in); a filled line
        entry stays as it is, with his SL / TP if he gave them."""
        if lv.done:
            return
        filled = [(g, p) for g in self._legs(lv) if (p := self._position(g)) is not None]
        for g in self._legs(lv):
            if self._pending(g) is not None:
                self.broker.cancel_pending_order(g.ticket)
                g.done = True
        lv.line, lv.top, lv.bottom = False, sig.top, sig.bottom
        if filled:
            lv.note = "line filled before his zone"
            self._update_levels(lv, sig.sl if sig.sl_given else None, sig.tp1, how, sig.m5_close)
            logger.info(f"fendi: {lv.msg_id} became {sig.bottom:g}-{sig.top:g} ({how}); line entry already filled, kept")
            return
        lv.near, lv.entry = sig.near, sig.entry
        lv.sl, lv.sl_given = sig.sl, sig.sl_given
        lv.m5_close = lv.m5_close or sig.m5_close
        lv.tp, lv.tp_given = sig.tp, sig.tp1 is not None
        lv.backup = lv.broker_sl()
        bits = self._place_zone_legs(lv)
        logger.info(f"fendi: {lv.msg_id} line became zone {sig.bottom:g}-{sig.top:g} ({how}): "
                    f"{' + '.join(bits) or 'nothing placed'}; {lv.stop_text()}, TP {lv.tp:g}")

    def _place_zone_legs(self, lv: Live) -> list[str]:
        """0.01 at the zone edge + the rest of £risk 20% in (limit, or market
        if price is already there)."""
        d = lv.d
        px = self.broker.get_current_price(SYMBOL)
        here = px["ask"] if d == 1 else px["bid"]
        if (here - lv.sl) * d <= 0:
            lv.note = "price past his SL"
            return []
        top_loss = self.broker.calc_loss_per_lot(SYMBOL, lv.direction, lv.near, lv.sl)
        per_lot = self.broker.calc_loss_per_lot(SYMBOL, lv.direction, lv.entry, lv.sl)
        if not per_lot or not top_loss:
            return []
        if LADDER:
            bits = [self._place_ladder(lv, self._ladder(lv, self._risk(lv.risky), lv.near, self._ladder_end(lv)), here)]
            lv.touched = (here - lv.near) * d <= 0
            return bits
        lots = max(0.01, math.floor((self._risk(lv.risky) - TOP_LOTS * top_loss) / per_lot * 100) / 100)
        bits = []
        for name, price, size in (("top", lv.near, TOP_LOTS), ("20", lv.entry, lots)):
            bits.append(self._place_leg(lv, name, price, size, here))
        lv.touched = (here - lv.near) * d <= 0
        return bits

    def _ladder_end(self, lv: Live) -> float:
        """Where the deepest layer goes: the far edge of his zone (30 Dec 2026),
        kept MIN_SL_GAP pts off his SL so it isn't sized off a tiny stop; with
        LADDER_FULL_ZONE off (or a one-price line) it's 20% in as before."""
        if lv.line or not LADDER_FULL_ZONE or lv.top <= lv.bottom:
            return lv.entry
        d = lv.d
        end = lv.bottom if d == 1 else lv.top
        if (end - lv.sl) * d < MIN_SL_GAP:
            end = lv.sl + d * MIN_SL_GAP
        if (lv.near - end) * d < 0:          # SL too close to the edge for any depth
            end = lv.near
        return round(end, 2)

    def _place_leg(self, lv: Live, name: str, price: float, size: float, here: float) -> str:
        comment = f"fendi:{lv.msg_id}:{name}"
        if (here - price) * lv.d <= 0:                    # price already there: take it
            t = self.broker.place_market_order(SYMBOL, lv.direction, size, sl=lv.backup, tp=lv.tp, comment=comment)
            txt = f"{size:.2f} at market {here:.2f}"
        else:
            t = self.broker.place_limit_order(SYMBOL, lv.direction, size, price, sl=lv.backup, tp=lv.tp, comment=comment)
            txt = f"{size:.2f} limit {price:.2f}"
        lv.legs.append(Leg(name, t, price, size))
        return txt

    def _ladder(self, lv: Live, risk: float, start: float, end: float) -> list[tuple[float, float]]:
        """LADDER_N layers evenly from ``start`` (his edge) to ``end`` (the far edge,
        or 20% in with LADDER_FULL_ZONE off),
        sizes doubling with depth, £risk in all at his SL: [(price, lots)]."""
        n = LADDER_N
        prices = ([round(start, 2)] * n if abs(end - start) < 0.005
                  else [round(start + (end - start) * k / (n - 1), 2) for k in range(n)])
        w = [2 ** k for k in range(n)]
        per = [self.broker.calc_loss_per_lot(SYMBOL, lv.direction, p, lv.sl) or 0.0 for p in prices]
        denom = sum(wk * pk for wk, pk in zip(w, per))
        unit = risk / denom if denom > 0 else 0.01
        target = [wk * unit for wk in w]
        # every layer gets at least 0.01; then 0.01 steps go to whichever layer
        # is furthest below its share (deepest first on a tie) while £risk allows
        cents = [1] * n
        left = risk - sum(0.01 * pk for pk in per)
        while True:
            order = sorted(range(n), key=lambda k: (target[k] - cents[k] / 100, k), reverse=True)
            k = next((k for k in order if target[k] - cents[k] / 100 > 0.004 and 0.01 * per[k] <= left + 1e-9), None)
            if k is None:
                break
            cents[k] += 1
            left -= 0.01 * per[k]
        return [(p, c / 100) for p, c in zip(prices, cents)]

    def _place_ladder(self, lv: Live, layers: list[tuple[float, float]], here: float) -> str:
        n0 = len(lv.legs)
        for k, (price, lots) in enumerate(layers):
            self._place_leg(lv, f"L{n0 + k}", price, lots, here)
        if not layers:
            return "nothing placed"
        return " + ".join(f"{lots:.2f} @ {price:.2f}" for price, lots in layers)

    def _waiting_for_levels(self, when: datetime) -> Live | None:
        """The newest live signal still on the zone-edge SL / open TP, from the
        last hour."""
        best = None
        for lv in self.live.values():
            if lv.done or (lv.sl_given and lv.tp_given):
                continue
            if when - datetime.fromisoformat(lv.posted) > timedelta(hours=1):
                continue
            if best is None or lv.msg_id > best.msg_id:
                best = lv
        return best

    def _update_levels(self, lv: Live, sl: float | None, tp: float | None, how: str,
                       m5_close: bool = False) -> None:
        """His SL / TP arrived after the zone: move to them. Orders still
        waiting are re-placed sized to £risk at his SL; filled ones keep
        their size (so the risk to his SL can be a bit over £risk)."""
        if lv.done:
            return
        d = lv.d
        bits = []
        if m5_close and not lv.m5_close:            # he made it "M5 close"
            lv.m5_close = True
            bits.append("M5 close")
        if sl is not None and abs(sl - lv.sl) > 1e-9 and (sl - (lv.bottom if d == 1 else lv.top)) * d <= 0:
            lv.sl, lv.sl_given = sl, True
            bits.append(f"SL {sl:g}")
        lv.backup = lv.broker_sl()
        if tp is not None and abs(tp - lv.tp) > 1e-9 and (tp - lv.near) * d > 0:
            lv.tp, lv.tp_given = tp, True
            bits.append(f"TP {tp:g}")
        if not bits:
            return
        legs = self._legs(lv)
        filled = [(g, p) for g in legs if (p := self._position(g)) is not None]
        for g, p in filled:
            self.broker.modify_order(p["ticket"], sl=None if g.be else lv.backup, tp=lv.tp)
        waiting = [g for g in legs if self._pending(g) is not None]
        if waiting and LADDER and all(g.name.startswith("L") for g in waiting):
            px = self.broker.get_current_price(SYMBOL)
            here = px["ask"] if d == 1 else px["bid"]
            for g in waiting:
                self.broker.cancel_pending_order(g.ticket)
                g.done = True
            start, end = (lv.near, lv.near) if lv.line else (lv.near, self._ladder_end(lv))
            layers = self._ladder(lv, self._risk(lv.risky), start, end)
            taken = len(filled)                   # layers fill edge-first: skip that many
            self._place_ladder(lv, layers[taken:], here)
            waiting = []
            bits.append(f"{max(len(layers) - taken, 0)} waiting layers re-sized")
        if waiting:
            top_loss = self.broker.calc_loss_per_lot(SYMBOL, lv.direction, lv.near, lv.sl) or 0.0
            per_lot = self.broker.calc_loss_per_lot(SYMBOL, lv.direction, lv.entry, lv.sl)
            px = self.broker.get_current_price(SYMBOL)
            here = px["ask"] if d == 1 else px["bid"]
            for g in waiting:
                if g.name == "top":
                    size = TOP_LOTS
                elif not per_lot:
                    size = g.lots
                elif g.name == "line":                # the whole £risk on his line
                    size = max(0.01, math.floor(self._risk(lv.risky) / per_lot * 100) / 100)
                else:
                    size = max(0.01, math.floor((self._risk(lv.risky) - TOP_LOTS * top_loss) / per_lot * 100) / 100)
                self.broker.cancel_pending_order(g.ticket)
                comment = f"fendi:{lv.msg_id}:{g.name}"
                if (here - g.entry) * d <= 0:
                    g.ticket = self.broker.place_market_order(SYMBOL, lv.direction, size, sl=lv.backup,
                                                              tp=lv.tp, comment=comment)
                else:
                    g.ticket = self.broker.place_limit_order(SYMBOL, lv.direction, size, g.entry,
                                                             sl=lv.backup, tp=lv.tp, comment=comment)
                g.lots = size
        logger.info(f"fendi: {lv.msg_id} levels from {how}: {', '.join(bits)} ({lv.stop_text()}); "
                    f"{len(filled)} open, {len(waiting)} waiting re-placed")

    def _on_signal(self, msg_id: int, sig: Signal, when: datetime) -> None:
        where = f"{sig.top:g} (one price: his line)" if sig.line else f"{sig.bottom:g}-{sig.top:g}"
        tag = (f"{sig.direction} {where} SL {sig.sl:g}"
               f"{'' if sig.sl_given else (' (10 pts past his line, his SL not given yet)' if sig.line else ' (zone edge, his SL not given yet)')}")
        if datetime.now(timezone.utc) - when > timedelta(minutes=10):
            logger.info(f"fendi: skipped old signal {tag} (posted {when:%H:%M} UTC)")
            return
        risk = self._risk(sig.risky)
        if sig.risky:
            tag = f"RISKY (£{risk:g}) {tag}"
        d = 1 if sig.direction == "BUY" else -1
        px = self.broker.get_current_price(SYMBOL)
        here = px["ask"] if d == 1 else px["bid"]        # price we'd get now
        if (here - sig.sl) * d <= 0:
            logger.info(f"fendi: skipped {tag}: price {here:.2f} already past his SL")
            return
        if sig.line:                                      # 22 Dec 2026: the whole £risk on his line
            per_lot = self.broker.calc_loss_per_lot(SYMBOL, sig.direction, sig.near, sig.sl)
            if not per_lot:
                logger.warning(f"fendi: skipped {tag}: can't price the SL")
                return
            lots = max(0.01, math.floor(risk / per_lot * 100) / 100)
            lv = Live(msg_id, sig.direction, sig.near, sig.near, sig.sl, sig.tp, when.isoformat(),
                      top=sig.top, bottom=sig.bottom, sl_given=sig.sl_given,
                      tp_given=sig.tp1 is not None, line=True, m5_close=sig.m5_close, risky=sig.risky)
            lv.backup = lv.broker_sl()
            if LADDER:   # the layers all stacked on his line
                txt = self._place_ladder(lv, self._ladder(lv, risk, sig.near, sig.near), here)
            else:
                txt = self._place_leg(lv, "line", sig.near, lots, here)
            lv.touched = (here - sig.near) * d <= 0
            self.live[msg_id] = lv
            logger.info(f"fendi: {tag} TP {sig.tp:g}: {txt}; {lv.stop_text()}")
            return
        near, e20 = sig.near, sig.entry
        top_loss = self.broker.calc_loss_per_lot(SYMBOL, sig.direction, near, sig.sl)
        per_lot = self.broker.calc_loss_per_lot(SYMBOL, sig.direction, e20, sig.sl)
        if not per_lot or not top_loss:
            logger.warning(f"fendi: skipped {tag}: can't price the SL")
            return
        rest = risk - TOP_LOTS * top_loss
        lots = max(0.01, math.floor(rest / per_lot * 100) / 100)
        lv = Live(msg_id, sig.direction, near, e20, sig.sl, sig.tp, when.isoformat(),
                  top=sig.top, bottom=sig.bottom, sl_given=sig.sl_given, tp_given=sig.tp1 is not None,
                  m5_close=sig.m5_close, risky=sig.risky)
        backup = lv.backup = lv.broker_sl()
        if LADDER:
            txt = self._place_ladder(lv, self._ladder(lv, risk, near, self._ladder_end(lv)), here)
            lv.touched = (here - near) * d <= 0
            self.live[msg_id] = lv
            logger.info(f"fendi: {tag} TP {sig.tp:g}: {txt}; {lv.stop_text()}")
            return
        bits = []
        for name, price, size in (("top", near, TOP_LOTS), ("20", e20, lots)):
            comment = f"fendi:{msg_id}:{name}"
            if (here - price) * d <= 0:                  # price already there: take it
                t = self.broker.place_market_order(SYMBOL, sig.direction, size, sl=backup,
                                                   tp=sig.tp, comment=comment)
                bits.append(f"{size:.2f} at market {here:.2f}")
            else:
                t = self.broker.place_limit_order(SYMBOL, sig.direction, size, price,
                                                  sl=backup, tp=sig.tp, comment=comment)
                bits.append(f"{size:.2f} limit {price:.2f}")
            lv.legs.append(Leg(name, t, price, size))
        lv.touched = (here - near) * d <= 0
        self.live[msg_id] = lv
        logger.info(f"fendi: {tag} TP {sig.tp:g}: {' + '.join(bits)}; {lv.stop_text()}")

    def _running_cancels(self, text: str, when: datetime) -> None:
        """22 Dec 2026 (Tommy): "Gold Sell Running +100pips" as a reply to an
        older signal still means the move has gone, so every order still
        waiting in that direction (no direction named: every one) is
        cancelled. Filled trades are left as they are."""
        u = text.upper()
        dirs = {d for d in ("BUY", "SELL") if d in u} or {"BUY", "SELL"}
        for lv in self.live.values():
            if lv.done or lv.direction not in dirs or datetime.fromisoformat(lv.posted) > when:
                continue
            for g in self._legs(lv):
                if self._pending(g) is not None:
                    self._cancel(g, f"his \"{text.strip()[:40]}\" message: the move has gone")

    def _on_reply(self, lv: Live, text: str) -> None:
        if lv.replied or lv.done:
            return
        lv.replied = True
        kind = reply_kind(text)
        for g in self._legs(lv):
            if self._pending(g) is not None:
                self._cancel(g, "his first message came before it filled")
        if kind != "bad" and LADDER and KEEP_DEEPEST:
            self._keep_deepest(lv)
            return
        if kind != "bad" and not self._out_of_zone(lv):
            # 28 Dec 2026 (Tommy, signal 10292): he counts pips from the far
            # side of his zone, so his message can come with price still in
            # it. Closing / sharing the SL there put it 0.7 pts under price
            # and noise took the layers out before his TP. Wait until price
            # is back out of his zone (every layer green), then do it.
            lv.reply_wait = kind
            logger.info(f"fendi: {lv.msg_id} his message came with price still in his zone; "
                        f"closing / break even wait until price is back out past {lv.near:g}")
            return
        self._apply_reply(lv, kind, text)

    def _keep_deepest(self, lv: Live) -> None:
        """30 Dec 2026 (Tommy): his first message (not "risk hit"): every filled
        layer closes, profit or not, except the deepest, which stays on its own
        with its SL at its entry (break even). In a loss right now, it keeps his
        SL until price is back past its entry (deep_be, checked every tick)."""
        px = self.broker.get_current_price(SYMBOL)
        now = px["bid"] if lv.d == 1 else px["ask"]       # price we'd close at
        held = [g for g in self._legs(lv) if not g.done and self._position(g) is not None]
        if not held:
            logger.info(f"fendi: {lv.msg_id} his message came with nothing filled; waiting orders cancelled")
            return
        held.sort(key=lambda g: (abs(g.entry - lv.near), lv.legs.index(g)))  # deepest last
        deep = held[-1]
        for g in held[:-1]:
            pos = self._position(g)
            if pos is None:
                continue
            self.broker.close_position(pos["ticket"])
            g.done = True
            logger.info(f"fendi: {lv.msg_id} {g.name} closed at his message, {g.entry:.2f} -> {now:.2f} "
                        f"({(now - g.entry) * lv.d:+.2f} pts)")
        self._deep_to_be(lv, deep, now)

    def _deep_to_be(self, lv: Live, g: Leg, now: float) -> None:
        pos = self._position(g)
        if pos is None:
            lv.deep_be = False
            return
        if (now - g.entry) * lv.d >= BE_ROOM:
            self.broker.modify_order(pos["ticket"], sl=g.entry)
            g.be, lv.deep_be = True, False
            logger.info(f"fendi: {lv.msg_id} {g.name} (the deepest) kept, SL to break even {g.entry:.2f}")
        else:
            lv.deep_be = True
            logger.info(f"fendi: {lv.msg_id} {g.name} (the deepest) kept; price {now:.2f} not past its entry "
                        f"{g.entry:.2f} yet, so his SL stays until it is, then break even")

    def _out_of_zone(self, lv: Live) -> bool:
        """Price (the side we'd close at) is past his zone edge, out of the zone."""
        px = self.broker.get_current_price(SYMBOL)
        now = px["bid"] if lv.d == 1 else px["ask"]
        return (now - lv.near) * lv.d > 0

    def _apply_reply(self, lv: Live, kind: str, text: str) -> None:
        """His first message, price out of his zone (or a 'risk hit' one):
        the 2 filled layers nearest the edge close; the rest go to break even
        once price is halfway to his TP (28 Dec 2026)."""
        px = self.broker.get_current_price(SYMBOL)
        now = px["bid"] if lv.d == 1 else px["ask"]       # price we'd close at
        if kind == "bad":
            for g in self._legs(lv):
                pos = self._position(g)
                if pos is None:
                    continue
                self.broker.close_position(pos["ticket"])
                g.done = True
                logger.info(f"fendi: {lv.msg_id} {g.name} closed: \"{text[:40]}\"")
            return
        if LADDER:
            held = [g for g in self._legs(lv) if g.name.startswith("L") and self._position(g) is not None]
            held.sort(key=lambda g: abs(g.entry - lv.near))          # nearest his edge first
            k = max(min(LADDER_CLOSE_N, len(held) - 1), 0)            # 5 filled -> 2, 2 -> 1, 1 -> 0
            take = held[:k]
            for g in take:
                pos = self._position(g)
                if pos is not None and (now - g.entry) * lv.d > 0:
                    self.broker.close_position(pos["ticket"])
                    g.done = True
                    logger.info(f"fendi: {lv.msg_id} {g.name} closed at his message (one of the {len(take)} "
                                f"nearest the edge), {g.entry:.2f} -> {now:.2f}")
        if self._halfway(lv):
            self._break_even(lv)
        else:
            lv.be_wait = True
            logger.info(f"fendi: {lv.msg_id} break even waits for price halfway to his TP "
                        f"({self._half_price(lv):.2f})")

    def _half_price(self, lv: Live) -> float:
        return lv.near + (lv.tp - lv.near) / 2

    def _halfway(self, lv: Live) -> bool:
        """28 Dec 2026 (Tommy): price is at least halfway from his zone edge to
        his TP, so a break even stop has room (at the edge it sat 0.8 pts under
        price, and his TP is often only ~4 pts out)."""
        px = self.broker.get_current_price(SYMBOL)
        now = px["bid"] if lv.d == 1 else px["ask"]
        return (now - self._half_price(lv)) * lv.d >= 0

    def _break_even(self, lv: Live) -> None:
        lv.be_wait = False
        px = self.broker.get_current_price(SYMBOL)
        now = px["bid"] if lv.d == 1 else px["ask"]
        held = [g for g in self._legs(lv) if not g.done and self._position(g) is not None]
        held.sort(key=lambda g: abs(g.entry - lv.near))
        shared: float | None = None
        if LADDER and SHARED_BE and held and (now - held[0].entry) * lv.d > 0:
            shared = held[0].entry                                    # the nearest one left
        for g in held:
            pos = self._position(g)
            if pos is None:
                continue
            if shared is not None and (now - g.entry) * lv.d > 0:
                self.broker.modify_order(pos["ticket"], sl=shared)
                g.be = True
                logger.info(f"fendi: {lv.msg_id} {g.name} SL to the shared break even {shared:.2f} "
                            f"(entry {g.entry:.2f}, {(g.entry - shared) * lv.d:+.2f} pts locked)")
            elif (now - g.entry) * lv.d > 0:
                lots = float(pos.get("volume") or g.lots)
                part = 0.0 if LADDER else math.floor(lots * REPLY_TAKE * 100 + 1e-9) / 100
                took = ""
                if part >= 0.01 and lots - part >= 0.01:
                    self.broker.close_position(pos["ticket"], partial_lots=part)
                    took = f"{part:.2f} of {lots:.2f} closed at {now:.2f}, "
                self.broker.modify_order(pos["ticket"], sl=g.entry)
                g.be = True
                logger.info(f"fendi: {lv.msg_id} {g.name} {took}SL to break even {g.entry:.2f}")
            else:
                logger.info(f"fendi: {lv.msg_id} {g.name} in a loss at break even time; his SL stays")

    # ---- housekeeping (every few seconds) ---------------------------------
    def tick(self, now: datetime) -> None:
        changed = False
        m1 = m5 = None
        for lv in list(self.live.values()):
            if lv.done:
                continue
            expired = now - datetime.fromisoformat(lv.posted) > PENDING_FOR
            waiting = [g for g in self._legs(lv) if self._pending(g) is not None]
            filled = [(g, p) for g in self._legs(lv) if (p := self._position(g)) is not None]
            if waiting:
                changed |= self._tp_before_fill(lv)
                waiting = [g for g in waiting if not g.done]
            if waiting:
                if m1 is None:
                    m1 = self.broker.get_ohlc(SYMBOL, "M1", 3)
                changed |= self._one_visit(lv, m1, bool(filled))
                for g in waiting:
                    if g.done:
                        continue
                    if expired:
                        self._cancel(g, "not filled within 4 hours"); changed = True
            if lv.reply_wait and filled and self._out_of_zone(lv):
                kind, lv.reply_wait = lv.reply_wait, ""
                logger.info(f"fendi: {lv.msg_id} price is back out of his zone: acting on his message now")
                self._apply_reply(lv, kind, "")
                changed = True
                filled = [(g, p) for g in self._legs(lv) if (p := self._position(g)) is not None]
            if lv.deep_be and filled:
                held = [g for g, _ in filled if not g.done]
                if held:
                    px = self.broker.get_current_price(SYMBOL)
                    now_px = px["bid"] if lv.d == 1 else px["ask"]
                    deep = max(held, key=lambda g: (abs(g.entry - lv.near), lv.legs.index(g)))
                    if (now_px - deep.entry) * lv.d >= BE_ROOM:
                        self._deep_to_be(lv, deep, now_px)
                        changed = True
            if lv.be_wait and filled and self._halfway(lv):
                logger.info(f"fendi: {lv.msg_id} price is halfway to his TP: break even now")
                self._break_even(lv)
                changed = True
            for g, pos in filled:
                if not g.be and not lv.hard:              # a hard SL sits at the broker
                    if m5 is None:
                        m5 = self.broker.get_ohlc(SYMBOL, "M5", 3)
                    changed |= self._m5_rule(lv, g, pos, m5)
            for g in self._legs(lv):
                if self._pending(g) is None and self._position(g) is None:
                    g.done = True
            if all(g.done for g in lv.legs):
                lv.done, lv.note = True, lv.note or "finished"
                changed = True
                logger.info(f"fendi: {lv.msg_id} finished")
        if self.paper is not None and any(not p.done for p in self.paper.trades.values()):
            self.paper.tick(now,
                            m1 if m1 is not None else self.broker.get_ohlc(SYMBOL, "M1", 3),
                            m5 if m5 is not None else self.broker.get_ohlc(SYMBOL, "M5", 3))
            changed = True          # keep paper fills in the state file too
        if changed:
            self.save()

    def _tp_before_fill(self, lv: Live) -> bool:
        """22 Dec 2026: price reached his TP while orders were still waiting:
        the move has gone without us, so they're cancelled. Only counts once
        price has been on the zone side of his TP since he posted. 28 Dec 2026
        (Tommy, signal 10296): the 4-pt stand-in counts too while his TP is
        still missing; price went through it and the layers were left waiting."""
        px = self.broker.get_current_price(SYMBOL)
        here = px["bid"] if lv.d == 1 else px["ask"]          # price his TP fills at
        if (lv.tp - here) * lv.d > 0:                         # zone side of his TP
            if not lv.tp_armed:
                lv.tp_armed = True
                return True
            return False
        if not lv.tp_armed:
            return False
        for g in self._legs(lv):
            if self._pending(g) is not None:
                self._cancel(g, f"price reached his TP {lv.tp:g} before it filled")
        return True

    def _one_visit(self, lv: Live, m1: Any, top_filled: bool) -> bool:
        """Once price has been in his zone, an M1 candle closing back out of it
        cancels the orders still waiting: we never wait for it to come back."""
        if m1 is None or len(m1) < 2:
            return False
        if not lv.touched:
            px = self.broker.get_current_price(SYMBOL)
            here = px["ask"] if lv.d == 1 else px["bid"]
            if top_filled or (here - lv.near) * lv.d <= 0:
                lv.touched = True
                lv.touch_bar = int(m1.index[-1].timestamp())   # the candle forming now
                return True
            return False
        if not ONE_VISIT:
            return False
        if not lv.touch_bar:
            lv.touch_bar = int(m1.index[-1].timestamp())
        t = int(m1.index[-2].timestamp())                  # last closed M1 candle
        c = float(m1.iloc[-2]["close"])
        if t >= lv.touch_bar and (c - lv.near) * lv.d > 0:
            for g in self._legs(lv):
                if self._pending(g) is not None:
                    self._cancel(g, "price left his zone without reaching it")
            return True
        return False

    def _m5_rule(self, lv: Live, g: Leg, pos: dict[str, Any], bars: Any) -> bool:
        """His SL: out when a closed M5 candle opened AND closed past it.
        ``bars``: the last few M5 candles, the forming one last."""
        if bars is None or len(bars) < 2:
            return False
        bar = bars.iloc[-2]                               # last closed candle
        t = int(bars.index[-2].timestamp())
        if t + 300 <= int(pos.get("time", 0)):            # closed before we were in
            return False
        o, c = float(bar["open"]), float(bar["close"])
        if (lv.sl - o) * lv.d > 0 and (lv.sl - c) * lv.d > 0:
            self.broker.close_position(pos["ticket"])
            g.done = True
            logger.info(f"fendi: {lv.msg_id} {g.name} closed: M5 candle {o:.2f} -> {c:.2f} "
                        f"past his SL {lv.sl:g}")
            return True
        return False

    def _legs(self, lv: Live) -> list[Leg]:
        return [g for g in lv.legs if not g.done]

    def _pending(self, g: Leg) -> dict[str, Any] | None:
        return next((o for o in self.broker.get_pending_orders(SYMBOL) if int(o["ticket"]) == g.ticket), None)

    def _position(self, g: Leg) -> dict[str, Any] | None:
        for p in self.broker.get_open_positions(SYMBOL):
            if int(p["ticket"]) == g.ticket or int(p.get("identifier", 0)) == g.ticket:
                return p
        return None

    def _cancel(self, g: Leg, why: str) -> None:
        try:
            self.broker.cancel_pending_order(g.ticket)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"fendi: cancel {g.ticket} failed ({exc})")
        g.done = True
        logger.info(f"fendi: {g.name} order {g.ticket} cancelled: {why}")
