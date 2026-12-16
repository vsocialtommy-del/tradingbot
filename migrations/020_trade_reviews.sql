-- 020: trade review (Tommy, 16 Dec 2026)
--
-- Run once in the M1 bot's Supabase project (Claude FTMO). Safe to run
-- again.
--
--   trade_reviews   one row per trade Tommy has reviewed on the dashboard:
--                   would he have taken it (yes / no / unknown), quick
--                   reasons for a no, and a short note. The bot copies them
--                   to logs/journal/<bot>/<account>/reviews.json on the
--                   laptop so Claude can compare them with the results.

CREATE TABLE IF NOT EXISTS trade_reviews (
  bot TEXT NOT NULL,
  account BIGINT NOT NULL DEFAULT 0,
  setup_key TEXT NOT NULL,
  verdict TEXT NOT NULL CHECK (verdict IN ('yes', 'no', 'unknown')),
  reasons TEXT[] NOT NULL DEFAULT '{}',
  note TEXT NOT NULL DEFAULT '',
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (bot, account, setup_key)
);
ALTER TABLE trade_reviews ENABLE ROW LEVEL SECURITY;   -- no policies: service role only
