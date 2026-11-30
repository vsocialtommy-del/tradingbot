"""Claude FTMO replay backtest (30 Nov 2026).

Runs the LIVE bot (:class:`bot.main.Bot`, the same code that trades on
the laptop) over historical M1 / M5 bars. Only the outside world is
faked: MT5 (a simulated broker, :mod:`.broker`), Supabase (an in-memory
copy, :mod:`.fake_supabase`) and the clock (:mod:`.clock`). Every trading
decision is the bot's own.

See ``scripts/backtest_plan.py`` for how to run it and
``docs/backtest_replay.md`` for what is and isn't simulated.
"""
