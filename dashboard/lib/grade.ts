// Blind zone grading (17 Dec 2026, SQL 021): grade each Claude FTMO zone from
// a picture cut at the entry, with the result hidden. "ok" added 17 Dec (SQL
// 022). 21 Dec 2026 (SQL 023): just TAKE IT / SKIP IT, a second grader (the
// watch-only PIN = Tommy's friend), and a scorecard once every zone is done.
export const GRADES = ["take", "skip", "cant_see"] as const;
export const OLD_GRADES = ["strong", "ok", "weak", "no"] as const;
export type Grade = (typeof GRADES)[number];
export const GRADE_LABEL: Record<Grade, string> = { take: "TAKE IT", skip: "SKIP IT", cant_see: "CAN'T SEE" };
export const GRADER: Record<"full" | "view", string> = { full: "tommy", view: "friend" };

/** strong/ok count as take, weak/no as skip; cant_see is left out. */
export function takeOrSkip(g: string): "take" | "skip" | null {
  if (g === "take" || g === "strong" || g === "ok") return "take";
  if (g === "skip" || g === "weak" || g === "no") return "skip";
  return null;
}

export type ScoreSide = { zones: number; with_result: number; wins: number; win_pct: number | null;
  total: number; per_zone: number | null };
export type Scorecard = { take: ScoreSide; skip: ScoreSide };

export function scoreSide(results: (number | null)[]): ScoreSide {
  const r = results.filter((x): x is number => x !== null);
  const wins = r.filter((x) => x > 0).length;
  const total = Math.round(r.reduce((a, b) => a + b, 0) * 100) / 100;
  return { zones: results.length, with_result: r.length, wins,
    win_pct: r.length ? Math.round((wins / r.length) * 100) : null,
    total, per_zone: r.length ? Math.round((total / r.length) * 100) / 100 : null };
}
