# Claude FTMO replay backtest

Added 30 Nov 2026. Replays the **live bot code** (`bot.main.Bot`, the
same code that trades Claude FTMO) over MT5-exported candles. Nothing in
the strategy is re-written for the test: zone scans, the human FVG,
M5 priority, the room check, the -£200 dead stop, layer 2 stops, the
runners and their trail, the spread checks and the Friday flat all run
as they do live. Only the outside world is simulated.

## How to run it

```
python scripts/backtest_plan.py prep XAUUSD_M1.csv XAUUSD_M5.csv --start 2025-11-14 --end 2026-11-14
python scripts/backtest_plan.py run --start 2025-11-14 --end 2026-02-14 --out backtest_work/q1.pkl
python scripts/backtest_plan.py run --start 2026-02-14 --end 2026-05-16 --out backtest_work/q2.pkl
python scripts/backtest_plan.py run --start 2026-05-16 --end 2026-08-15 --out backtest_work/q3.pkl
python scripts/backtest_plan.py run --start 2026-08-15 --end 2026-11-14 --out backtest_work/q4.pkl
python scripts/backtest_plan.py report backtest_work/q1.pkl backtest_work/q2.pkl backtest_work/q3.pkl backtest_work/q4.pkl
```

The pieces can run side by side (one per CPU). Split on a Saturday: the
bot is flat over the weekend, so nothing is open across the split. Each
quarter takes about an hour.

`check` replays a stretch twice, once with the speed-ups and once
scanning every minute, and compares every close.

## What's simulated (`bot/backtest/replay/`)

| Part | How |
|---|---|
| Prices | Each M1 candle walked open → low → high → close (green) or open → high → low → close (red) in 0.05 steps over its 60 seconds. Candles are the bid. |
| Spread | `max(candle spread, 0.44)`: 0.44 is Claude FTMO's median spread in its own log (London hours, 30 Nov 2026, 0.39 - 0.52). |
| Bot loop | One `run_iteration` per simulated second, like the live 1 Hz loop. The clock (`datetime.now`, `time.monotonic`) is the replay's, so every cache and time rule (30 s candle cache, FTMO day at 23:00 UK, Friday 20:00 / 21:45) works as live. |
| Broker | `broker.SimBroker`: market orders at the ask / bid, stop and limit orders fill when the ask / bid reaches them, SL / TP held by the broker and checked on every step, MT5's "invalid stops" rejections. |
| Money | GBP account, $100 a point a lot at GBPUSD 1.32, FTMO commission £2 a lot in and £2 out (matches the live account's deals). |
| Database | `fake_supabase`: the bot's own `SupabaseLogger` on an in-memory store. |
| Candles | `market.Market`: what `copy_rates_from_pos` gives live, the last row the candle still forming. M1 from the M1 export, M5 from the M5 export. |

## Not simulated

* **News**: there's no history of the Forex Factory calendar, so the
  15-minute blackouts and the close-before-news don't happen.
* **Swap** on trades held overnight.
* **Profit lock and drawdown breaker** are off in the replay and applied
  afterwards to the trade list (`report.py`), so one replay gives every
  lock version. A trade the lock stops can't leave a zone fresh for later
  there, and the bot restarting after an open trade lifts the day back
  over the line isn't seen; both are rare and small.

## Speed-ups (same trades)

A straight replay scans the zones every minute: about half a second a
minute, several days of computing for a year. These cut it to about an
hour a quarter without changing a decision:

* `prefilter.py` works out, once, every minute where price can reach a
  live zone or FVG setup (a superset). Only those minutes run the zone
  scan; the bot is skipped entirely on minutes with nothing open and
  nothing in reach.
* `fastvertex.py` remembers each candle's vertex candidate (it only
  depends on the candles around it), and does three loops (`_swings`,
  the BOS close scan, re-indexing patterns) with numpy. `check()` and
  `tests/test_replay_backtest.py` compare them with the real functions.
* Zone lifecycle rows, the dashboard, signals, heartbeat and the chart
  snapshot are switched off (nothing in trading reads them).

Checked on 13 Jan 2026 (`check`): same 31 closes both ways; one entry 0.6
seconds apart (the 1 Hz loop ticks at a different moment), £0.04 different.
