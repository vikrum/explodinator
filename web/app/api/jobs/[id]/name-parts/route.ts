import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { nameParts } from "@/lib/claude";
import { db, getJob, updateJob } from "@/lib/db";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { stubNamesPath } from "@/lib/jobdata";
import { recordEvent } from "@/lib/jobs/runner";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_IMAGES_PER_CALL = 20;
const MAX_IMAGE_BYTES = 3 << 20;

/**
 * Body: { objectName?: string, parts: [{ id: "part_00", image: "data:image/webp;base64,..." }] }
 * Each image is a client-side composite (part highlighted in context | part alone), ≤1024 px.
 * One Claude call per 20 parts (normally exactly one call).
 */
export async function POST(req: Request, ctx: RouteContext<"/api/jobs/[id]/name-parts">) {
  const { id } = await ctx.params;
  const job = id === "stub" ? null : getJob(id);
  const started = Date.now();
  try {
    if (id !== "stub" && !job) throw new HttpError(404, `job ${id} not found`);
    const body = await readJson<{ objectName?: string; parts: { id: string; image: string }[] }>(req);
    if (!Array.isArray(body.parts) || !body.parts.length) throw new HttpError(400, "parts must be a non-empty array");
    if (body.parts.length > 60) throw new HttpError(400, "too many parts (max 60)");
    for (const p of body.parts) {
      if (typeof p.id !== "string" || typeof p.image !== "string") throw new HttpError(400, "each part needs id and image");
      if (!/^data:image\/(png|jpeg|webp|gif);base64,/.test(p.image)) throw new HttpError(400, `image for ${p.id} must be a base64 data URL (png/jpeg/webp)`);
      if (p.image.length * 0.75 > MAX_IMAGE_BYTES) throw new HttpError(413, `image for ${p.id} is too large; downscale to ≤1024px`);
    }
    const objectName = (body.objectName ?? job?.object_name ?? "object").slice(0, 80);
    if (job) recordEvent(id, "name", "running", { n_parts: body.parts.length });

    const names: Record<string, string> = {};
    for (let i = 0; i < body.parts.length; i += MAX_IMAGES_PER_CALL) {
      const batch = body.parts.slice(i, i + MAX_IMAGES_PER_CALL);
      const res = await nameParts(objectName, batch);
      const valid = new Set(batch.map((p) => p.id));
      for (const p of res.parts) if (valid.has(p.id) && p.name.trim()) names[p.id] = p.name.trim().slice(0, 60);
    }
    // Any part Claude skipped gets a fallback name.
    body.parts.forEach((p, i) => (names[p.id] ??= `Part ${i + 1}`));

    const json = JSON.stringify(names);
    if (job) {
      updateJob(id, { part_names_json: json });
      db().prepare("UPDATE views SET part_names_json = ? WHERE job_id = ?").run(json, id);
      recordEvent(id, "name", "done", { elapsed_s: (Date.now() - started) / 1000 });
    } else {
      fs.mkdirSync(path.dirname(stubNamesPath()), { recursive: true });
      fs.writeFileSync(stubNamesPath(), json);
    }
    return NextResponse.json({ names });
  } catch (err) {
    if (job) recordEvent(id, "name", "failed", { error: err instanceof Error ? err.message : String(err), elapsed_s: (Date.now() - started) / 1000 });
    return errorResponse(err);
  }
}
