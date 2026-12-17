-- 021: blind zone grades (Tommy, 17 Dec 2026)
--
-- Run once in the M1 bot's Supabase project (Claude FTMO). Safe to run
-- again.
--
--   zone_grades   one row per trade Tommy has graded from its blind picture
--                 (the chart cut at the entry, result hidden): strong, weak,
--                 no (wouldn't take it) or cant_see. The bot copies them to
--                 logs/journal/<bot>/<account>/grades.json on the laptop so
--                 Claude can compare them with the results.

CREATE TABLE IF NOT EXISTS zone_grades (
  bot TEXT NOT NULL,
  account BIGINT NOT NULL DEFAULT 0,
  setup_key TEXT NOT NULL,
  grade TEXT NOT NULL CHECK (grade IN ('strong', 'weak', 'no', 'cant_see')),
  note TEXT NOT NULL DEFAULT '',
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (bot, account, setup_key)
);
ALTER TABLE zone_grades ENABLE ROW LEVEL SECURITY;   -- no policies: service role only
