// Blind zone grading (17 Dec 2026, SQL 021): Tommy grades each Claude FTMO
// trade's zone from a picture cut at the entry, with the result hidden.
// "ok" (the middle ground) added 17 Dec 2026, SQL 022.
export const GRADES = ["strong", "ok", "weak", "no", "cant_see"] as const;
export type Grade = (typeof GRADES)[number];
export const GRADE_LABEL: Record<Grade, string> = {
  strong: "STRONG", ok: "OK", weak: "WEAK", no: "WOULDN'T TAKE", cant_see: "CAN'T SEE",
};
