import { NextResponse, type NextRequest } from "next/server";

import { currentRole, db, fail } from "@/lib/db";
import { GRADER, GRADES, OLD_GRADES, scoreSide, takeOrSkip, type Scorecard } from "@/lib/grade";

export const dynamic = "force-dynamic";

// Blind zone grading (17 Dec 2026, SQL 021), Claude FTMO (the M1 slot) only.
// The pictures are cut at the entry, so the result can't be seen.
// 21 Dec 2026 (SQL 023): TAKE / SKIP, and the watch-only PIN grades too (as
// "friend", kept apart from Tommy's). Once a grader has done every zone the
// GET also returns their scorecard: TAKE vs SKIP with the real results.

type Chart = { setup_key: string; account: number; blind_path: string | null };
type GradeRow = { setup_key: string; account: number; grade: string };

const missingMsg = (m: string) =>
  /grader/i.test(m) ? "Run migrations/023_take_skip.sql in the M1 Supabase project first"
    : /zone_grades|does not exist|schema cache/i.test(m) ? "Run migrations/021_zone_grades.sql in the M1 Supabase project first"
    : null;

async function who(): Promise<string | NextResponse> {
  const role = await currentRole();
  if (!role) return NextResponse.json({ error: "Log in again" }, { status: 401 });
  return GRADER[role];
}

// GET ?skip=key1,key2 -> the next zone this grader hasn't done (random order,
// so the grades aren't biased by date), how many are done, and the scorecard
// once they're all done.
export async function GET(req: NextRequest) {
  const grader = await who();
  if (typeof grader !== "string") return grader;
  const sb = db("M1");
  if (!sb) return fail("M1 bot isn't set up in Vercel yet", 500);
  const skip = new Set((req.nextUrl.searchParams.get("skip") ?? "").split(",").filter(Boolean));
  const { data: charts, error } = await sb.from("trade_charts")
    .select("setup_key, account, blind_path:data->>blind_path")
    .eq("bot", "M1").not("data->>blind_path", "is", null).limit(5000);
  if (error) return fail(`Couldn't read the pictures: ${error.message}`, 500);
  const { data: grades, error: gerr } = await sb.from("zone_grades")
    .select("setup_key, account, grade").eq("bot", "M1").eq("grader", grader).limit(10000);
  if (gerr) return fail(missingMsg(gerr.message) ?? `Couldn't read the grades: ${gerr.message}`, 500);
  const mine = new Map(((grades ?? []) as GradeRow[]).map((g) => [`${g.account}|${g.setup_key}`, g.grade]));
  const all = ((charts ?? []) as Chart[]).filter((c) => c.blind_path);
  const todo = all.filter((c) => !mine.has(`${c.account}|${c.setup_key}`));
  const left = todo.filter((c) => !skip.has(c.setup_key));
  const graded = all.length - todo.length;
  if (!left.length) {
    const scorecard = todo.length ? null : await scorecardFor(sb, all, mine);
    return NextResponse.json({ grader, graded, total: all.length, next: null, scorecard },
      { headers: { "Cache-Control": "no-store" } });
  }
  const pick = left[Math.floor(Math.random() * left.length)];
  const { data: signed } = await sb.storage.from("trade-charts").createSignedUrl(pick.blind_path as string, 3600);
  return NextResponse.json({
    grader, graded, total: all.length,
    next: { key: pick.setup_key, account: Number(pick.account), url: signed?.signedUrl ?? null },
  }, { headers: { "Cache-Control": "no-store" } });
}

// TAKE vs SKIP with the real results: live zones from closed_trades (all the
// trade's rows added up), replay zones (account 0) from zone_results.
async function scorecardFor(sb: NonNullable<ReturnType<typeof db>>, all: Chart[],
  mine: Map<string, string>): Promise<Scorecard | null> {
  const keys = all.map((c) => c.setup_key);
  const res = new Map<string, number>();
  for (let i = 0; i < keys.length; i += 200) {
    const part = keys.slice(i, i + 200);
    const { data: live } = await sb.from("closed_trades").select("account, setup_key, profit")
      .eq("bot", "M1").in("setup_key", part);
    for (const r of (live ?? []) as { account: number | null; setup_key: string; profit: number }[]) {
      const k = `${r.account ?? 0}|${r.setup_key}`;
      res.set(k, (res.get(k) ?? 0) + Number(r.profit));
    }
    const { data: rep } = await sb.from("zone_results").select("account, setup_key, pnl")
      .eq("bot", "M1").in("setup_key", part);
    for (const r of (rep ?? []) as { account: number; setup_key: string; pnl: number }[])
      res.set(`${r.account}|${r.setup_key}`, Number(r.pnl));
  }
  const side: Record<"take" | "skip", (number | null)[]> = { take: [], skip: [] };
  for (const c of all) {
    const k = `${c.account}|${c.setup_key}`;
    const ts = takeOrSkip(mine.get(k) ?? "");
    if (ts) side[ts].push(res.has(k) ? (res.get(k) as number) : null);
  }
  return { take: scoreSide(side.take), skip: scoreSide(side.skip) };
}

// POST { key, account, grade: "take"|"skip"|"cant_see", note? }
export async function POST(req: NextRequest) {
  const grader = await who();
  if (typeof grader !== "string") return grader;
  const body = await req.json().catch(() => ({}));
  const key = String(body.key ?? "");
  if (!/^[0-9a-f]{8}$/.test(key)) return fail("Unknown trade");
  const account = Number(body.account ?? 0);
  if (!Number.isInteger(account) || account < 0) return fail("Unknown account");
  const ok = [...GRADES, ...OLD_GRADES] as readonly string[];
  if (!ok.includes(body.grade)) return fail("Grade must be take, skip or cant_see");
  const sb = db("M1");
  if (!sb) return fail("M1 bot isn't set up in Vercel yet", 500);
  const row = { bot: "M1", account, setup_key: key, grader, grade: body.grade,
    note: String(body.note ?? "").trim().slice(0, 60), updated_at: new Date().toISOString() };
  const { error } = await sb.from("zone_grades").upsert([row], { onConflict: "bot,account,setup_key,grader" });
  if (error) {
    if (/grade_check|check constraint|grader|no unique|ON CONFLICT/i.test(error.message))
      return fail("Run migrations/023_take_skip.sql in the M1 Supabase project first", 500);
    return fail(missingMsg(error.message) ?? `Couldn't save: ${error.message}`, 500);
  }
  return NextResponse.json({ ok: true });
}
