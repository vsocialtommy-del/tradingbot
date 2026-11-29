import { NextResponse, type NextRequest } from "next/server";

import { db, fail, needFull } from "@/lib/db";

export const dynamic = "force-dynamic";

// Phone notifications for Claude FTMO's closed trades (29 Nov 2026).
// Main PIN only. The bot (M1 project) made the key and sends them; this
// only hands the phone the public key and saves / removes its subscription.

export async function GET() {
  const denied = await needFull();
  if (denied) return denied;
  const sb = db("M1");
  if (!sb) return fail("Claude FTMO isn't set up in Vercel yet", 500);
  const { data, error } = await sb.from("push_config").select("public_key").eq("id", "vapid").maybeSingle();
  if (error) return fail("Run migrations/019_push.sql in the M1 bot's Supabase first", 500);
  if (!data?.public_key) return fail("The bot hasn't made its notification key yet. Press Update, then try again in a minute.", 503);
  return NextResponse.json({ publicKey: data.public_key });
}

export async function POST(req: NextRequest) {
  const denied = await needFull();
  if (denied) return denied;
  const body = await req.json().catch(() => ({}));
  const s = body.subscription ?? {};
  const endpoint = String(s.endpoint ?? "");
  const p256dh = String(s.keys?.p256dh ?? "");
  const auth = String(s.keys?.auth ?? "");
  if (!/^https:\/\//.test(endpoint) || endpoint.length > 1000 || !p256dh || !auth) return fail("Bad subscription");
  const sb = db("M1");
  if (!sb) return fail("Claude FTMO isn't set up in Vercel yet", 500);
  const { error } = await sb.from("push_subscriptions").upsert(
    { endpoint, p256dh, auth, user_agent: (req.headers.get("user-agent") ?? "").slice(0, 200) },
    { onConflict: "endpoint" });
  if (error) return fail("Couldn't save it. Run migrations/019_push.sql first.", 500);
  return NextResponse.json({ ok: true });
}

export async function DELETE(req: NextRequest) {
  const denied = await needFull();
  if (denied) return denied;
  const body = await req.json().catch(() => ({}));
  const endpoint = String(body.endpoint ?? "");
  const sb = db("M1");
  if (!sb || !endpoint) return fail("Nothing to remove");
  await sb.from("push_subscriptions").delete().eq("endpoint", endpoint);
  return NextResponse.json({ ok: true });
}
