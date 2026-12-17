import { NextResponse, type NextRequest } from "next/server";

import { db, fail, needFull } from "@/lib/db";
import { GRADES } from "@/lib/grade";

export const dynamic = "force-dynamic";

// Blind zone grading (17 Dec 2026, SQL 021), Claude FTMO (the M1 slot) only.
// The pictures are cut at the entry, so the result can't be seen.

type Chart = { setup_key: string; account: number; blind_path: string | null };

// GET ?skip=key1,key2 -> the next ungraded zone (random order, so the grades
// aren't biased by date) plus how many are graded.
export async function GET(req: NextRequest) {
  const denied = await needFull();
  if (denied) return denied;
  const sb = db("M1");
  if (!sb) return fail("M1 bot isn't set up in Vercel yet", 500);
  const skip = new Set((req.nextUrl.searchParams.get("skip") ?? "").split(",").filter(Boolean));
  const { data: charts, error } = await sb.from("trade_charts")
    .select("setup_key, account, blind_path:data->>blind_path")
    .eq("bot", "M1").not("data->>blind_path", "is", null).limit(5000);
  if (error) return fail(`Couldn't read the pictures: ${error.message}`, 500);
  const { data: grades, error: gerr } = await sb.from("zone_grades").select("setup_key, account").eq("bot", "M1");
  if (gerr) {
    const missing = /zone_grades|does not exist|schema cache/i.test(gerr.message);
    return fail(missing ? "Run migrations/021_zone_grades.sql in the M1 Supabase project first"
      : `Couldn't read the grades: ${gerr.message}`, 500);
  }
  const done = new Set(((grades ?? []) as { setup_key: string; account: number }[])
    .map((g) => `${g.account}|${g.setup_key}`));
  const all = ((charts ?? []) as Chart[]).filter((c) => c.blind_path);
  const left = all.filter((c) => !done.has(`${c.account}|${c.setup_key}`) && !skip.has(c.setup_key));
  const graded = all.length - all.filter((c) => !done.has(`${c.account}|${c.setup_key}`)).length;
  if (!left.length) return NextResponse.json({ graded, total: all.length, next: null });
  const pick = left[Math.floor(Math.random() * left.length)];
  const { data: signed } = await sb.storage.from("trade-charts").createSignedUrl(pick.blind_path as string, 3600);
  return NextResponse.json({
    graded, total: all.length,
    next: { key: pick.setup_key, account: Number(pick.account), url: signed?.signedUrl ?? null },
  }, { headers: { "Cache-Control": "no-store" } });
}

// POST { key, account, grade: "strong"|"ok"|"weak"|"no"|"cant_see", note? }
export async function POST(req: NextRequest) {
  const denied = await needFull();
  if (denied) return denied;
  const body = await req.json().catch(() => ({}));
  const key = String(body.key ?? "");
  if (!/^[0-9a-f]{8}$/.test(key)) return fail("Unknown trade");
  const account = Number(body.account ?? 0);
  if (!Number.isInteger(account) || account < 0) return fail("Unknown account");
  if (!(GRADES as readonly string[]).includes(body.grade)) return fail("Grade must be strong, ok, weak, no or cant_see");
  const sb = db("M1");
  if (!sb) return fail("M1 bot isn't set up in Vercel yet", 500);
  const row = { bot: "M1", account, setup_key: key, grade: body.grade,
    note: String(body.note ?? "").trim().slice(0, 300), updated_at: new Date().toISOString() };
  const { error } = await sb.from("zone_grades").upsert([row], { onConflict: "bot,account,setup_key" });
  if (error) {
    const missing = /zone_grades|does not exist|schema cache/i.test(error.message);
    if (/grade_check|check constraint/i.test(error.message))
      return fail("Run migrations/022_zone_grades_ok.sql in the M1 Supabase project first", 500);
    return fail(missing ? "Run migrations/021_zone_grades.sql in the M1 Supabase project first"
      : `Couldn't save: ${error.message}`, 500);
  }
  return NextResponse.json({ ok: true });
}
