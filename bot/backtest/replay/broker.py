"""Simulated MT5 account for the replay (FTMO costs).

Implements the :class:`bot.execution.mt5_connector.MT5Connector` methods
the bot calls, with an MT5-like broker behind them:

* Prices: the candles are BID; ASK = BID + spread. The FTMO spread is
  ``max(candle spread, ftmo_spread)`` (Claude FTMO's own log, London
  hours, 30 Nov 2026: median 0.44, range 0.39 - 0.52).
* Market orders fill at the ask (buy) / bid (sell). A buy stop fills
  once the ask reaches it, a sell stop once the bid does (at that
  price, or worse on a gap); limits the other way round.
* SL / TP are held by the broker and checked on every price step: a buy
  closes at the bid, a sell at the ask (a gap fills at the gap price).
* Stops must sit on the right side of the market (MT5 rejects a buy SL
  at or above the bid, etc.), as on the live account.
* Money: the account is GBP. Gold moves $100 per point per lot,
  converted at ``gbpusd``. FTMO commission £2.00 a lot on the way in and
  £2.00 on the way out (checked on Claude FTMO's 30 Nov 2026 trades:
  £0.76 for 0.19 lots). No swap (overnight holds are rare).

Deal and tick times are the broker clock (UTC+2 / +3), as MT5 gives them.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from bot.execution.mt5_connector import MT5Error

BUY, SELL = 0, 1
BUY_LIMIT, SELL_LIMIT, BUY_STOP, SELL_STOP = 2, 3, 4, 5
DEAL_IN, DEAL_OUT = 0, 1
LOT_USD_PER_POINT = 100.0


@dataclass
class BrokerCosts:
    ftmo_spread: float = 0.44
    commission_per_lot_side: float = 2.0
    gbpusd: float = 1.32


@dataclass
class _Pos:
    ticket: int
    type: int
    volume: float
    price_open: float
    sl: float
    tp: float
    comment: str
    time: float
    magic: int


@dataclass
class _Order:
    ticket: int
    type: int
    volume: float
    price_open: float
    sl: float
    tp: float
    comment: str
    magic: int


@dataclass
class ClosedLeg:
    """One closing deal, for the results."""
    ticket: int
    comment: str
    direction: str
    volume: float
    open_time: datetime
    open_price: float
    close_time: datetime
    close_price: float
    profit: float
    commission: float
    reason: str


@dataclass
class SimBroker:
    ohlc: Callable[[str, int], pd.DataFrame]
    costs: BrokerCosts = field(default_factory=BrokerCosts)
    login: int = 540334604
    balance: float = 10_000.0
    symbol: str = "XAUUSD"
    _magic: int = 20260101
    bid: float = 0.0
    ask: float = 0.0
    broker_time: datetime = datetime(2000, 1, 1, tzinfo=timezone.utc)
    positions: dict[int, _Pos] = field(default_factory=dict)
    orders: dict[int, _Order] = field(default_factory=dict)
    deals: list[dict[str, Any]] = field(default_factory=list)
    deal_times: list[float] = field(default_factory=list)
    history: dict[int, str] = field(default_factory=dict)
    legs: list[ClosedLeg] = field(default_factory=list)
    open_info: dict[int, tuple[datetime, float, str, int]] = field(default_factory=dict)
    _next_ticket: int = 100_000_000
    _next_deal: int = 500_000_000

    # ---- MT5Connector surface ------------------------------------------------
    @property
    def _login(self) -> int:  # read by the dashboard code
        return self.login

    @property
    def magic(self) -> int:
        return self._magic

    def connect(self, *_a: Any, **_k: Any) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def get_balance(self) -> float:
        return round(self.balance, 2)

    def get_account_info(self) -> dict[str, Any]:
        return {"login": self.login, "balance": round(self.balance, 2),
                "equity": round(self.balance + self._floating(), 2), "currency": "GBP",
                "server": "SIM-FTMO"}

    def get_current_price(self, symbol: str) -> dict[str, Any]:
        return {"bid": self.bid, "ask": self.ask, "time": self.broker_time,
                "time_msc": int(self.broker_time.timestamp() * 1000)}

    def get_ohlc(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        return self.ohlc(timeframe, count)

    def calc_loss_per_lot(self, symbol: str, direction: str, entry: float, sl: float) -> float:
        return abs(float(entry) - float(sl)) * LOT_USD_PER_POINT / self.costs.gbpusd

    def get_min_stop_distance(self, symbol: str) -> float:
        return 0.0

    def place_market_order(self, symbol: str, direction: str, lot_size: float,
                           sl: float | None = None, tp: float | None = None,
                           comment: str = "") -> int:
        typ = BUY if direction == "BUY" else SELL
        price = self.ask if typ == BUY else self.bid
        self._check_stops(typ, sl, tp, price)
        t = self._ticket()
        self._open(t, typ, float(lot_size), price, sl or 0.0, tp or 0.0, comment or "bot:market")
        return t

    def place_stop_order(self, symbol: str, direction: str, lot_size: float, price: float,
                         sl: float | None = None, tp: float | None = None,
                         comment: str = "") -> int:
        typ = BUY_STOP if direction == "BUY" else SELL_STOP
        if (typ == BUY_STOP and price <= self.ask) or (typ == SELL_STOP and price >= self.bid):
            raise MT5Error("order_send rejected: retcode=10015 comment='Invalid price'", code=10015)
        return self._pending(typ, lot_size, price, sl, tp, comment or "bot:stop")

    def place_limit_order(self, symbol: str, direction: str, lot_size: float, price: float,
                          sl: float | None = None, tp: float | None = None,
                          comment: str = "") -> int:
        typ = BUY_LIMIT if direction == "BUY" else SELL_LIMIT
        if (typ == BUY_LIMIT and price >= self.ask) or (typ == SELL_LIMIT and price <= self.bid):
            raise MT5Error("order_send rejected: retcode=10015 comment='Invalid price'", code=10015)
        return self._pending(typ, lot_size, price, sl, tp, comment or "bot:limit")

    def cancel_pending_order(self, ticket: int) -> None:
        if int(ticket) not in self.orders:
            raise MT5Error(f"order {ticket} not found", code=10013)
        self.orders.pop(int(ticket))
        self.history[int(ticket)] = "CANCELED"

    def get_pending_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return [{"ticket": o.ticket, "type": o.type, "volume_initial": o.volume,
                 "volume_current": o.volume, "price_open": o.price_open, "sl": o.sl,
                 "tp": o.tp, "magic": o.magic, "comment": o.comment, "symbol": self.symbol}
                for o in self.orders.values()]

    def get_order_history_state(self, ticket: int) -> str | None:
        return self.history.get(int(ticket))

    def get_deals(self, since: datetime, until: datetime) -> list[dict[str, Any]]:
        a = bisect_left(self.deal_times, since.timestamp())
        b = bisect_right(self.deal_times, until.timestamp())
        return [dict(d) for d in self.deals[a:b]]

    def get_position_deals(self, position_id: int) -> list[dict[str, Any]]:
        return [dict(d) for d in self.deals if d["position_id"] == int(position_id)]

    def modify_order(self, ticket: int, sl: float | None = None, tp: float | None = None) -> None:
        p = self.positions.get(int(ticket))
        if p is None:
            raise MT5Error(f"position {ticket} not found", code=10013)
        new_sl = float(sl) if sl is not None else p.sl
        new_tp = float(tp) if tp is not None else p.tp
        self._check_stops(p.type, new_sl, new_tp, None)
        p.sl, p.tp = new_sl, new_tp

    def close_position(self, ticket: int, partial_lots: float | None = None) -> None:
        p = self.positions.get(int(ticket))
        if p is None:
            raise MT5Error(f"position {ticket} not found", code=10013)
        vol = float(partial_lots) if partial_lots is not None else p.volume
        if vol <= 0 or vol > p.volume + 1e-9:
            raise MT5Error(f"invalid close volume {vol}")
        price = self.bid if p.type == BUY else self.ask
        self._close(p, vol, price, "MANUAL")

    def get_open_positions(self, symbol: str | None = None) -> list[dict[str, Any]]:
        return [{"ticket": p.ticket, "type": p.type, "volume": p.volume,
                 "price_open": p.price_open, "sl": p.sl, "tp": p.tp, "magic": p.magic,
                 "comment": p.comment, "symbol": self.symbol, "time": p.time,
                 "profit": self._profit(p, p.volume, self.bid if p.type == BUY else self.ask),
                 "swap": 0.0, "identifier": p.ticket}
                for p in self.positions.values()]

    # ---- the market moving -----------------------------------------------------
    def tick(self, when: datetime, bid: float, spread: float) -> None:
        """New price: fill pending orders, then broker SL / TP."""
        self.broker_time = when
        self.bid = round(bid, 2)
        self.ask = round(bid + max(spread, self.costs.ftmo_spread), 2)
        for o in list(self.orders.values()):
            hit = ((o.type == BUY_STOP and self.ask >= o.price_open)
                   or (o.type == SELL_STOP and self.bid <= o.price_open)
                   or (o.type == BUY_LIMIT and self.ask <= o.price_open)
                   or (o.type == SELL_LIMIT and self.bid >= o.price_open))
            if not hit:
                continue
            buy = o.type in (BUY_STOP, BUY_LIMIT)
            # Filled at the market price that triggered it (the order price
            # or past it on a jump).
            fill = self.ask if buy else self.bid
            self.orders.pop(o.ticket)
            self.history[o.ticket] = "FILLED"
            self._open(o.ticket, BUY if buy else SELL, o.volume, fill, o.sl, o.tp, o.comment)
        for p in list(self.positions.values()):
            if p.type == BUY:
                if p.sl and self.bid <= p.sl:
                    self._close(p, p.volume, self.bid, "SL")
                elif p.tp and self.bid >= p.tp:
                    self._close(p, p.volume, self.bid, "TP")
            else:
                if p.sl and self.ask >= p.sl:
                    self._close(p, p.volume, self.ask, "SL")
                elif p.tp and self.ask <= p.tp:
                    self._close(p, p.volume, self.ask, "TP")

    def busy(self) -> bool:
        return bool(self.positions or self.orders)

    # ---- internals -------------------------------------------------------------
    def _ticket(self) -> int:
        self._next_ticket += 1
        return self._next_ticket

    def _check_stops(self, typ: int, sl: float | None, tp: float | None,
                     at: float | None) -> None:
        bid, ask = self.bid, self.ask
        if typ == BUY:
            if sl and sl >= bid:
                raise MT5Error("order_send rejected: retcode=10016 comment='Invalid stops'", code=10016)
            if tp and tp <= bid:
                raise MT5Error("order_send rejected: retcode=10016 comment='Invalid stops'", code=10016)
        else:
            if sl and sl <= ask:
                raise MT5Error("order_send rejected: retcode=10016 comment='Invalid stops'", code=10016)
            if tp and tp >= ask:
                raise MT5Error("order_send rejected: retcode=10016 comment='Invalid stops'", code=10016)

    def _pending(self, typ: int, lots: float, price: float, sl: float | None,
                 tp: float | None, comment: str) -> int:
        t = self._ticket()
        self.orders[t] = _Order(t, typ, float(lots), round(float(price), 2), float(sl or 0.0),
                                float(tp or 0.0), comment, self._magic)
        return t

    def _commission(self, lots: float) -> float:
        return -round(lots * self.costs.commission_per_lot_side, 2)

    def _deal(self, **d: Any) -> None:
        self._next_deal += 1
        d.setdefault("ticket", self._next_deal)
        d.setdefault("fee", 0.0)
        d.setdefault("swap", 0.0)
        d["symbol"] = self.symbol
        t = self.broker_time.timestamp()
        d["time"] = t
        self.deals.append(d)
        self.deal_times.append(t)

    def _open(self, ticket: int, typ: int, lots: float, price: float, sl: float, tp: float,
              comment: str) -> None:
        price = round(float(price), 2)
        self.positions[ticket] = _Pos(ticket, typ, round(lots, 2), price, float(sl or 0.0),
                                      float(tp or 0.0), comment, self.broker_time.timestamp(),
                                      self._magic)
        com = self._commission(lots)
        self.balance += com
        self._deal(order=ticket, position_id=ticket, entry=DEAL_IN, type=typ, price=price,
                   volume=round(lots, 2), profit=0.0, commission=com, magic=self._magic,
                   comment=comment)
        self.open_info[ticket] = (self.broker_time, price, comment, typ)

    def _profit(self, p: _Pos, vol: float, price: float) -> float:
        move = price - p.price_open if p.type == BUY else p.price_open - price
        return round(move * vol * LOT_USD_PER_POINT / self.costs.gbpusd, 2)

    def _floating(self) -> float:
        return sum(self._profit(p, p.volume, self.bid if p.type == BUY else self.ask)
                   for p in self.positions.values())

    def _close(self, p: _Pos, vol: float, price: float, reason: str) -> None:
        price = round(float(price), 2)
        vol = round(vol, 2)
        profit = self._profit(p, vol, price)
        com = self._commission(vol)
        self.balance += profit + com
        self._deal(order=self._ticket(), position_id=p.ticket, entry=DEAL_OUT,
                   type=SELL if p.type == BUY else BUY, price=price, volume=vol,
                   profit=profit, commission=com, magic=0, comment=f"[{reason.lower()}]")
        ot, op, oc, _ = self.open_info[p.ticket]
        self.legs.append(ClosedLeg(p.ticket, p.comment, "BUY" if p.type == BUY else "SELL",
                                   vol, ot, op, self.broker_time, price, profit, com, reason))
        p.volume = round(p.volume - vol, 2)
        if p.volume <= 1e-9:
            self.positions.pop(p.ticket, None)
