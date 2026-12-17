-- 022: adds "ok" (the middle ground between strong and weak) to the blind
-- zone grades (Tommy, 17 Dec 2026). Run once in the M1 bot's Supabase
-- project (Claude FTMO), after 021. Safe to run again.

ALTER TABLE zone_grades DROP CONSTRAINT IF EXISTS zone_grades_grade_check;
ALTER TABLE zone_grades ADD CONSTRAINT zone_grades_grade_check
  CHECK (grade IN ('strong', 'ok', 'weak', 'no', 'cant_see'));
