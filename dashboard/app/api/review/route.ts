import { NextResponse, type NextRequest } from "next/server";

import { db, fail, needFull } from "@/lib/db";
import { REASONS, VERDICTS } from "@/lib/review";

export const dynamic = "force-dynamic";

// Trade review (16 Dec 2026, SQL 020): would Tommy have taken this trade?
// Claude FTMO (the M1 slot) only.

// { bot: "M1", key, account, verdict: "yes"|"no"|"unknown"|null, reasons?: string[], note?: string }
// verdict null clears the answer.
export async function POST(req: NextRequest) {
  const denied = await needFull();   // watch-only PIN can't review
  if (denied) return denied;
  const body = await req.json().catch(() => ({}));
  if (body.bot !== "M1") return fail("Reviews are for Claude FTMO only");
  const key = String(body.key ?? "");
  if (!/^[0-9a-f]{8}$/.test(key)) return fail("Unknown trade");
  const account = Number(body.account ?? 0);
  if (!Number.isInteger(account) || account < 0) return fail("Unknown account");
  const sb = db("M1");
  if (!sb) return fail("M1 bot isn't set up in Vercel yet", 500);

  if (body.verdict === null) {
    const { error } = await sb.from("trade_reviews").delete()
      .eq("bot", "M1").eq("account", account).eq("setup_key", key);
    if (error) return fail(`Couldn't clear: ${error.message}`, 500);
    return NextResponse.json({ ok: true, review: null });
  }
  if (!(VERDICTS as readonly string[]).includes(body.verdict)) return fail("Answer must be yes, no or unknown");
  const reasons = body.verdict === "no" && Array.isArray(body.reasons)
    ? [...new Set((body.reasons as unknown[]).map((r) => String(r)))].filter((r) => (REASONS as readonly string[]).includes(r))
    : [];
  const note = String(body.note ?? "").trim().slice(0, 300);
  const review = { verdict: body.verdict, reasons, note, updated_at: new Date().toISOString() };
  const { error } = await sb.from("trade_reviews").upsert(
    [{ bot: "M1", account, setup_key: key, ...review }], { onConflict: "bot,account,setup_key" });
  if (error) {
    const missing = /trade_reviews|does not exist|schema cache/i.test(error.message);
    return fail(missing ? "Run migrations/020_trade_reviews.sql in the M1 Supabase project first"
      : `Couldn't save: ${error.message}`, 500);
  }
  return NextResponse.json({ ok: true, review });
}
