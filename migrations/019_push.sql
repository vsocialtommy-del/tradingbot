-- 019: phone notifications for closed trades (29 Nov 2026)
--
-- Run once in the M1 BOT's Supabase project (Claude FTMO). Safe to run
-- again.
--
--   push_config         the bot's PUBLIC notification key (the private half
--                       stays on the laptop in keys/)
--   push_subscriptions  each phone that turned notifications on in the
--                       dashboard (main PIN only)

CREATE TABLE IF NOT EXISTS push_config (id TEXT PRIMARY KEY, public_key TEXT NOT NULL, updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW());
CREATE TABLE IF NOT EXISTS push_subscriptions (endpoint TEXT PRIMARY KEY, p256dh TEXT NOT NULL, auth TEXT NOT NULL, user_agent TEXT, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW());
ALTER TABLE push_config ENABLE ROW LEVEL SECURITY;
ALTER TABLE push_subscriptions ENABLE ROW LEVEL SECURITY;
