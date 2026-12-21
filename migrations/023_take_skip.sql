-- 023: TAKE / SKIP grading, a second grader, and the scorecard (Tommy, 21 Dec 2026)
--
-- Run once in the M1 bot's Supabase project (Claude FTMO), after 021 and 022.
-- Safe to run again.
--
--   zone_grades.grader   who graded it: 'tommy' (main PIN) or 'friend' (the
--                        watch-only PIN). Existing grades are Tommy's.
--   grade                now also 'take' / 'skip' (the old strong/ok count as
--                        take, weak/no as skip on the scorecard)
--   zone_results         results of the replay zones (the live ones come from
--                        closed_trades), only shown on the scorecard once a
--                        grader has done every zone

ALTER TABLE zone_grades ADD COLUMN IF NOT EXISTS grader TEXT NOT NULL DEFAULT 'tommy';
ALTER TABLE zone_grades DROP CONSTRAINT IF EXISTS zone_grades_pkey;
ALTER TABLE zone_grades ADD PRIMARY KEY (bot, account, setup_key, grader);
ALTER TABLE zone_grades DROP CONSTRAINT IF EXISTS zone_grades_grade_check;
ALTER TABLE zone_grades ADD CONSTRAINT zone_grades_grade_check
  CHECK (grade IN ('strong', 'ok', 'weak', 'no', 'cant_see', 'take', 'skip'));

CREATE TABLE IF NOT EXISTS zone_results (
  bot TEXT NOT NULL,
  account BIGINT NOT NULL DEFAULT 0,
  setup_key TEXT NOT NULL,
  pnl NUMERIC NOT NULL,
  PRIMARY KEY (bot, account, setup_key)
);
ALTER TABLE zone_results ENABLE ROW LEVEL SECURITY;   -- no policies: service role only
