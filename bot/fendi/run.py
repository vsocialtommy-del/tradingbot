"""The CLAUDE DEMO slot in Fendi mode (``python -m bot.main --bot m5`` when
M5_MODE is fendi, the default since 18 Dec 2026)."""
from __future__ import annotations

import os
import queue
import signal
import threading
import time
from datetime import datetime, timezone

from loguru import logger

from bot.execution.mt5_connector import MT5Connector
from bot.fendi.telegram import FOLDER, Listener
from bot.fendi.trader import FENDI_MAGIC, RISK_GBP, FendiTrader


def run() -> None:
    stop = threading.Event()

    def _stop(signum, frame) -> None:
        logger.info(f"signal {signum} received; stopping Fendi mode")
        stop.set()

    for s in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), _stop)

    mt5 = MT5Connector.from_env(magic=FENDI_MAGIC)
    mt5.connect()
    risk = float(os.environ.get("FENDI_RISK", RISK_GBP))
    trader = FendiTrader(mt5, FOLDER / "state.json", risk=risk)
    trader.load()
    logger.info(f"Fendi mode on {os.environ.get('MT5_LOGIN', '?')}: his non-risky signals, "
                f"0.01 at his zone top + the rest of £{risk:g} 20% in (one visit only), "
                f"out on an M5 open+close past his SL (backup SL 10 pts past it), "
                f"TP his TP1 (TP open: 4 pts), SL to BE at his first message if in profit")
    events: queue.Queue = queue.Queue()
    listener: Listener | None = None
    retry_at = 0.0
    last_tick = 0.0
    last_beat = 0.0
    while not stop.is_set():
        now = time.monotonic()
        if (listener is None or not listener.is_alive()) and now >= retry_at:
            listener = Listener(events, trader.last_msg_id)
            listener.start()
            retry_at = now + 60
        try:
            while True:
                ev = events.get_nowait()
                if ev[0] == "msg":
                    _, mid, text, when, reply_to = ev
                    trader.on_message(mid, text, when.astimezone(timezone.utc), reply_to)
                elif ev[0] == "ready":
                    logger.info(f"fendi: reading {ev[1]}")
                else:
                    logger.error(f"fendi: {ev[1]}")
        except queue.Empty:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"fendi: message handling failed ({exc})")
        if now - last_tick >= 5:
            last_tick = now
            try:
                trader.tick(datetime.now(timezone.utc))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"fendi: check failed ({exc}); reconnecting MT5")
                try:
                    mt5.connect()
                except Exception:  # noqa: BLE001
                    pass
        if now - last_beat >= 600:
            last_beat = now
            open_ = sum(1 for v in trader.live.values() if not v.done)
            logger.info(f"fendi heartbeat: telegram {'on' if listener and listener.is_alive() else 'OFF'}, "
                        f"{open_} signal(s) live, last message {trader.last_msg_id}")
        time.sleep(1)
    try:
        mt5.disconnect()
    except Exception:  # noqa: BLE001
        pass
