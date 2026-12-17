// Blind zone grading (17 Dec 2026, SQL 021): Tommy grades each Claude FTMO
// trade's zone from a picture cut at the entry, with the result hidden.
export const GRADES = ["strong", "weak", "no", "cant_see"] as const;
export type Grade = (typeof GRADES)[number];
export const GRADE_LABEL: Record<Grade, string> = {
  strong: "STRONG", weak: "WEAK", no: "WOULDN'T TAKE", cant_see: "CAN'T SEE",
};
