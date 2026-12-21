"""Trade photo journal runner (Tommy, 26 Nov 2026).

Every closed trade gets a picture (``trade_chart.render``) 30 minutes after
its last position closed, so the picture also shows what price did next.
The picture goes to the Supabase storage bucket ``trade-charts`` and a row
in ``trade_charts`` holds its path plus the trade's numbers (``summary``)
for analysis later. The dashboard shows it when you tap the trade.

Never affects trading: candles are read from MT5 in the bot's loop (cheap),
everything else (Supabase lookups, drawing, upload) runs on one background
thread, one trade at a time. Anything that fails is logged and retried a
few times, then left.

Needs ``migrations/018_trade_charts.sql``; until it's run the journal
switches itself off with one warning.

14 Dec 2026 (Tommy): each picture and its numbers are also saved on the
laptop, ``logs/journal/<bot>/<account>/<day>/<key>.png`` + ``.json``, so
Claude can read them through the linked folder (the Supabase keys stay in
.env). Older pictures: ``python -m bot.journal.fetch``.

16 Dec 2026 (Tommy): his dashboard trade reviews (would he have taken it:
yes / no / unknown, reasons, note; SQL 020) are copied every 5 minutes to
``logs/journal/<bot>/<account>/reviews.json`` for the same reason.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from bot.journal.trade_chart import ChartTrade, Layer, classify_exit, render, render_blind, summary

BUCKET = "trade-charts"
VERSION = 5
"""Picture version. Pictures saved with an older version are redrawn
(v2, 27 Nov 2026: zone formed time fixed to real UTC; v3, 17 Dec 2026: a
second, blind picture cut at the entry for zone grading; v5, 21 Dec 2026:
blind pictures zoomed out to 120 candles before the zone, line chart half
the picture)."""
AFTER_CLOSE = timedelta(minutes=30)
REVIEW_SECONDS = 300.0
"""How often the dashboard trade reviews are copied to the laptop."""
MAX_TRIES = 3
# How much chart before the entry, at most (the zone may be older).
LOOKBACK = {"M1": timedelta(hours=3), "M5": timedelta(hours=12)}
LEAD_BARS = 20            # candles shown before the zone formed (18 Dec 2026: was 25)
BLIND_LEAD_BARS = 120     # blind pictures: candles before the zone formed (21 Dec 2026, Tommy: see the market's direction)
TAIL_BARS = 15            # candles shown after the close (the 30 min after-close stats still use all of it)
LOCAL_DIR = Path(__file__).resolve().parents[2] / "logs" / "journal"
"""Where the laptop copies go (logs/ is git-ignored)."""


def blind_window(candles: pd.DataFrame, first: datetime, zone_formed: datetime | None,
                 tf: str) -> pd.DataFrame:
    """Candles for the blind picture: BLIND_LEAD_BARS candles before the zone
    formed, up to the entry. Counted in candles, not hours, so a weekend gap
    can't leave the picture empty (21 Dec 2026)."""
    c = candles.sort_index()
    upto = int(c.index.searchsorted(pd.Timestamp(first), side="right"))
    zf = int(c.index.searchsorted(pd.Timestamp(zone_formed))) if zone_formed is not None else upto
    bar = timedelta(minutes=1 if tf == "M1" else 5)
    most = int(TradeJournal._blind_back(tf) / bar)
    start = max(0, min(zf, upto) - BLIND_LEAD_BARS, upto - most)
    start = min(start, max(0, upto - 10))
    return c.iloc[start:upto]


def save_local(root: Path, path: str, png: bytes, info: dict[str, Any]) -> Path:
    """Write ``<root>/<path>`` (the PNG) and the same name with ``.json``."""
    out = root / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png)
    out.with_suffix(".json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    return out


def _ts(v: Any) -> datetime:
    t = pd.Timestamp(v)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC").to_pydatetime()


def layers_from_rows(rows: list[dict[str, Any]]) -> list[Layer]:
    """closed_trades rows of one setup -> named layers, oldest first. The
    last of three is the runner."""
    rows = sorted(rows, key=lambda r: (str(r["open_time"]), int(r["position_id"])))
    n = len(rows)
    out: list[Layer] = []
    for i, r in enumerate(rows):
        name = f"L{i + 1}" + (" runner" if n >= 3 and i == n - 1 else "")
        out.append(Layer(name, float(r["volume"]), _ts(r["open_time"]), float(r["open_price"]),
                         _ts(r["close_time"]), float(r["close_price"]), float(r["profit"])))
    return out


def h1_trend_at(m5: pd.DataFrame, when: datetime, period: int = 50
                ) -> tuple[str | None, float | None, float | None, pd.Series]:
    """H1 trend at ``when`` from M5 candles (UTC index), the bot's rule:
    last CLOSED H1 close vs the 50 EMA of H1 closes. Also returns the EMA
    as a series indexed by when each H1 candle closed (for drawing)."""
    if m5 is None or len(m5) == 0:
        return None, None, None, pd.Series(dtype=float)
    h1 = m5["close"].astype(float).resample("1h").last().dropna()
    ema = h1.ewm(span=period, adjust=False).mean()
    ema_closed = pd.Series(ema.to_numpy(), index=ema.index + pd.Timedelta(hours=1))
    done = h1[h1.index + pd.Timedelta(hours=1) <= pd.Timestamp(when)]
    if len(done) < period:
        return None, None, None, ema_closed
    e = float(ema.loc[done.index[-1]])
    c = float(done.iloc[-1])
    return ("UPTREND" if c > e else "DOWNTREND"), round(c, 2), round(e, 2), ema_closed


class TradeJournal:
    def __init__(
        self, supabase: Any, *, bot: str, bot_label: str, symbol: str,
        since: datetime, default_tf: str, ema_period: int = 50,
        local_dir: Path | None = None,
    ) -> None:
        self._sb = supabase
        self.local_dir = local_dir
        self.bot = bot
        self.bot_label = bot_label
        self.symbol = symbol
        self.since = since
        self.default_tf = default_tf
        self.ema_period = ema_period
        self._pending: dict[str, list[dict[str, Any]]] = {}
        self._done: set[str] | None = None
        self._account: int | None = None
        self._tries: dict[str, int] = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="journal")
        self._job: tuple[str, Future] | None = None
        self._off_until = 0.0
        self._warned = False
        self._reviews_next = 0.0
        self._reviews_warned = False
        self._grades_warned = False

    # ---- called from the bot loop ----------------------------------------

    def sync_reviews(self) -> int:
        """Copy Tommy's dashboard trade reviews to
        ``<local_dir>/<bot>/<account>/reviews.json`` (one file per account),
        at most every 5 minutes. Returns how many reviews were written.
        Never raises; until SQL 020 is run it warns once and retries every
        30 minutes."""
        if self.local_dir is None or time.monotonic() < self._reviews_next:
            return 0
        self._reviews_next = time.monotonic() + REVIEW_SECONDS
        try:
            rows = self._sb.trade_reviews(self.bot)
        except Exception as exc:  # noqa: BLE001
            if "trade_reviews" in str(exc).lower() or "does not exist" in str(exc).lower():
                if not self._reviews_warned:
                    logger.warning("journal: trade reviews not copied, run migrations/020_trade_reviews.sql "
                                   "in Supabase to turn them on. Trading not affected.")
                    self._reviews_warned = True
                self._reviews_next = time.monotonic() + 1800
            else:
                logger.warning(f"journal: reading trade reviews failed ({exc}); trading not affected")
            return 0
        self._sync_grades()
        by_acct: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_acct.setdefault(str(r.get("account") or "acct"), []).append(r)
        n = 0
        for acct, lst in by_acct.items():
            lst.sort(key=lambda r: str(r.get("setup_key")))
            out = self.local_dir / self.bot / acct / "reviews.json"
            text = json.dumps({r["setup_key"]: {k: r.get(k) for k in ("verdict", "reasons", "note", "updated_at")}
                               for r in lst}, indent=1, default=str)
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists() or out.read_text(encoding="utf-8") != text:
                    out.write_text(text, encoding="utf-8")
                n += len(lst)
            except OSError as exc:
                logger.warning(f"journal: reviews.json not saved ({exc})")
        return n

    def _sync_grades(self) -> int:
        """Copy Tommy's blind zone grades (SQL 021, 17 Dec 2026) to
        ``<local_dir>/<bot>/<account>/grades.json``. Never raises; until SQL
        021 is run it warns once."""
        if self.local_dir is None:
            return 0
        try:
            rows = self._sb.zone_grades(self.bot)
        except Exception as exc:  # noqa: BLE001
            if not self._grades_warned:
                logger.warning(f"journal: zone grades not copied ({exc}); run migrations/021_zone_grades.sql "
                               "in Supabase to turn them on. Trading not affected.")
                self._grades_warned = True
            return 0
        # 21 Dec 2026 (SQL 023): Tommy's grades -> grades.json, his friend's
        # (the watch-only PIN) -> grades_friend.json, so they never mix.
        by_acct: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            who = str(r.get("grader") or "tommy")
            by_acct.setdefault((str(r.get("account") or "acct"), who), {})[str(r["setup_key"])] = {
                k: r.get(k) for k in ("grade", "note", "updated_at")}
        for (acct, who), d in by_acct.items():
            name = "grades.json" if who == "tommy" else f"grades_{who}.json"
            out = self.local_dir / self.bot / acct / name
            text = json.dumps(dict(sorted(d.items())), indent=1, default=str)
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists() or out.read_text(encoding="utf-8") != text:
                    out.write_text(text, encoding="utf-8")
            except OSError as exc:
                logger.warning(f"journal: grades.json not saved ({exc})")
        return sum(len(d) for d in by_acct.values())

    def note_rows(self, rows: list[dict[str, Any]], account: int | None) -> None:
        """closed_trades rows from the dashboard sync (every position the bot
        closed in the window)."""
        if account != self._account:
            self._account = account
            self._done = None
            self._pending.clear()
        for r in rows:
            if _ts(r["open_time"]) < self.since:
                continue
            self._pending.setdefault(str(r["setup_key"]), [])
            lst = self._pending[str(r["setup_key"])]
            if all(x["position_id"] != r["position_id"] for x in lst):
                lst.append(r)

    def due(self, now: datetime) -> list[str]:
        """Setups whose last position closed 30+ min ago, not drawn yet."""
        out = []
        for key, rows in self._pending.items():
            if self._done is not None and key in self._done:
                continue
            if self._tries.get(key, 0) >= MAX_TRIES:
                continue
            first = min(_ts(r["open_time"]) for r in rows)
            last = max(_ts(r["close_time"]) for r in rows)
            if first < self.since or now - last < AFTER_CLOSE:
                continue
            out.append((last, key))
        return [k for _, k in sorted(out)]

    def step(self, now: datetime, get_ohlc: Callable[[str, int], pd.DataFrame],
             offset: timedelta | None) -> None:
        """Collect a finished job, then start the next one. ``get_ohlc(tf,
        count)`` reads MT5 (main thread only); ``offset`` = broker clock
        minus UTC."""
        if offset is None or time.monotonic() < self._off_until:
            return
        if self._job is not None:
            key, fut = self._job
            if not fut.done():
                return
            self._job = None
            self._finish(key, fut)
        if self._done is None:
            try:
                self._done = set(self._sb.trade_chart_keys(self.bot, self._account or 0, VERSION))
            except Exception as exc:  # noqa: BLE001
                self._failed("reading trade_charts", exc)
                return
        keys = self.due(now)
        if not keys:
            return
        key = keys[0]
        rows = self._pending[key]
        first = min(_ts(r["open_time"]) for r in rows)
        try:
            m1 = self._utc(get_ohlc("M1", self._count(now, first, self._blind_back("M1"), 1)), offset)
            m5 = self._utc(get_ohlc("M5", self._count(now, first, max(timedelta(days=5), self._blind_back("M5")), 5)), offset)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"journal: reading candles for {key} failed ({exc}); will retry")
            self._tries[key] = self._tries.get(key, 0) + 1
            return
        self._job = (key, self._pool.submit(self._make, key, list(rows), m1, m5, self._account,
                                            offset))

    # ---- background thread ------------------------------------------------

    def _make(self, key: str, rows: list[dict[str, Any]], m1: pd.DataFrame,
              m5: pd.DataFrame, account: int | None, offset: timedelta = timedelta(0)) -> str:
        trade = self.build_trade(key, rows, account, m5, offset)
        candles = m1 if trade.tf == "M1" else m5
        first, last = trade.opened, trade.closed
        bar = timedelta(minutes=1 if trade.tf == "M1" else 5)
        start = first - LOOKBACK.get(trade.tf, LOOKBACK["M5"])
        if trade.zone_formed is not None:
            start = max(start, trade.zone_formed - LEAD_BARS * bar)
        start = min(start, first - 10 * bar)          # always some chart before the entry
        window = candles[(candles.index >= pd.Timestamp(start)) &
                         (candles.index <= pd.Timestamp(last + AFTER_CLOSE))]
        if len(window) < 5:
            raise ValueError(f"only {len(window)} candles for the chart")
        _, _, _, ema = h1_trend_at(m5, first, self.ema_period)
        shown = window[window.index <= pd.Timestamp(last + TAIL_BARS * bar)]
        png = render(trade, shown, ema)
        info = summary(trade, window)
        info["v"] = VERSION
        day = pd.Timestamp(first).tz_convert("Europe/London").strftime("%Y-%m-%d")
        path = f"{self.bot}/{account or 'acct'}/{day}/{key}.png"
        # Blind copy for zone grading (17 Dec 2026): cut at the entry. A
        # failure here never stops the normal picture.
        blind = None
        try:
            blind = render_blind(trade, blind_window(candles, first, trade.zone_formed, trade.tf), ema)
            bpath = path[:-4] + "_blind.png"
            self._sb.upload_file(BUCKET, bpath, blind, "image/png")
            info["blind_path"] = bpath
        except Exception as exc:  # noqa: BLE001
            blind = None
            logger.warning(f"journal: blind picture for {key} not made ({exc})")
        self._sb.upload_file(BUCKET, path, png, "image/png")
        self._sb.upsert_rows("trade_charts", [{
            "bot": self.bot, "account": account or 0, "setup_key": key, "path": path,
            "opened_at": first.isoformat(), "closed_at": last.isoformat(), "data": info,
        }], on_conflict="bot,account,setup_key")
        if self.local_dir is not None:
            try:
                save_local(self.local_dir, path, png, info)
                if blind is not None:
                    (self.local_dir / info["blind_path"]).write_bytes(blind)
            except OSError as exc:
                logger.warning(f"journal: laptop copy of {key} not saved ({exc})")
        return path

    def build_trade(self, key: str, rows: list[dict[str, Any]], account: int | None,
                    m5: pd.DataFrame, offset: timedelta = timedelta(0)) -> ChartTrade:
        layers = layers_from_rows(rows)
        setup = zone = None
        notes: list[str] = []
        if len(key) == 8:
            try:
                setup = self._sb.find_setup_by_key(key, layers[0].open_time)
                if setup and setup.get("zone_id"):
                    zone = self._sb.get_zone_row(setup["zone_id"])
            except Exception as exc:  # noqa: BLE001
                notes.append("zone details not found")
                logger.debug(f"journal: setup lookup for {key} failed ({exc})")
        ev = (zone or {}).get("last_evaluation_result") or {}
        tf = str(ev.get("timeframe") or self.default_tf)
        kind = "FVG" if str(ev.get("kind") or "").upper() == "FVG" else "W/M"
        state, h1c, h1e, _ = h1_trend_at(m5, layers[0].open_time, self.ema_period)
        f = (lambda k: float(setup[k]) if setup and setup.get(k) is not None else None)
        t = ChartTrade(
            bot_label=self.bot_label, account=account, setup_key=key,
            direction=str(rows[0]["direction"]), tf=tf, kind=kind, layers=layers,
            zone_top=float(zone["top"]) if zone else None,
            zone_bottom=float(zone["bottom"]) if zone else None,
            # zones.formed_at is a candle time, stamped in the broker's clock
            # (UTC+2); the trades are real UTC.
            zone_formed=(_ts(zone["formed_at"]) - offset) if zone and zone.get("formed_at") else None,
            entry=f("planned_layer1_price"), sl=f("planned_sl_price"), tp1=f("planned_tp1_price"),
            h1_state=state, h1_close=h1c, h1_ema=h1e, notes=notes,
        )
        if setup is None and not notes:
            t.notes.append("zone details not found")
        for ly in t.layers:
            ly.how = classify_exit(t, ly)
        return t

    # ---- helpers ------------------------------------------------------------

    def _finish(self, key: str, fut: Future) -> None:
        try:
            path = fut.result()
        except Exception as exc:  # noqa: BLE001
            if _missing(exc):
                self._failed("saving a trade picture", exc)
                return
            self._tries[key] = self._tries.get(key, 0) + 1
            logger.warning(f"journal: picture for trade {key} failed ({exc}); "
                           f"try {self._tries[key]} of {MAX_TRIES}")
            return
        if self._done is not None:
            self._done.add(key)
        self._pending.pop(key, None)
        logger.info(f"journal: trade picture saved for {key} ({path})")

    def _failed(self, what: str, exc: Exception) -> None:
        if _missing(exc):
            if not self._warned:
                logger.warning(f"journal: {what} skipped, run migrations/018_trade_charts.sql in "
                               "Supabase to turn on trade pictures. Trading not affected.")
                self._warned = True
            self._off_until = time.monotonic() + 600
        else:
            logger.warning(f"journal: {what} failed ({exc}); trading not affected")
            self._off_until = time.monotonic() + 120

    @staticmethod
    def _blind_back(tf: str) -> timedelta:
        """How far before the entry the blind picture may reach: the normal
        look-back plus BLIND_LEAD_BARS candles (the zone can form earlier)."""
        bar = timedelta(minutes=1 if tf == "M1" else 5)
        return LOOKBACK.get(tf, LOOKBACK["M5"]) + BLIND_LEAD_BARS * bar

    @staticmethod
    def _count(now: datetime, first: datetime, back: timedelta, minutes: int) -> int:
        span = (now - (first - back)).total_seconds() / 60 / minutes
        return int(min(max(span + 30, 100), 60000))

    @staticmethod
    def _utc(df: pd.DataFrame, offset: timedelta) -> pd.DataFrame:
        """MT5 candles are stamped in broker time; shift to real UTC."""
        out = df.copy()
        out.index = out.index - offset
        return out

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _missing(exc: Exception) -> bool:
    s = str(exc).lower()
    return ("trade_charts" in s and ("does not exist" in s or "not find" in s or "42p01" in s)) \
        or ("bucket not found" in s)
