// Trade review (16 Dec 2026, SQL 020): would Tommy have taken this trade?
export const VERDICTS = ["yes", "no", "unknown"] as const;
export type Verdict = (typeof VERDICTS)[number];
export const REASONS = [
  "Flat W/M", "Not an M/W", "No clear BOS", "Messy base", "Against trend", "Stacked zone",
] as const;
export type Review = { verdict: Verdict; reasons: string[]; note: string; updated_at?: string };
