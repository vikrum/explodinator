import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { getJob, insertView, listViews, updateJob } from "@/lib/db";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { requireJob } from "@/lib/jobdata";
import { fileUrl, jobDir, libraryDir, newId } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  return NextResponse.json({
    views: listViews().map((v) => ({
      id: v.id, name: v.name, createdAt: v.created_at, objectName: v.object_name,
      thumbUrl: fileUrl(v.thumb_path),
    })),
  });
}

/** Save a ready job into the library: copies data/jobs/<id> → data/library/<viewId>. */
export async function POST(req: Request) {
  try {
    const { jobId, name, thumbnail } = await readJson<{ jobId: string; name?: string; thumbnail?: string }>(req);
    const job = requireJob(jobId);
    if (job.status === "saved" && job.view_id) return NextResponse.json({ viewId: job.view_id });
    if (job.status !== "ready" || !job.glb_path) throw new HttpError(409, `Job is ${job.status}; only finished results can be saved`);

    const viewId = newId();
    const src = jobDir(jobId);
    const dst = libraryDir(viewId);
    fs.cpSync(src, dst, { recursive: true });
    const remap = (p: string | null) => (p && p.startsWith(src + path.sep) ? path.join(dst, path.relative(src, p)) : p);

    let thumbPath: string | null = null;
    const m = thumbnail ? /^data:image\/(webp|png|jpeg);base64,(.+)$/.exec(thumbnail) : null;
    if (m) {
      thumbPath = path.join(dst, `thumb.${m[1] === "jpeg" ? "jpg" : m[1]}`);
      fs.writeFileSync(thumbPath, Buffer.from(m[2], "base64"));
    }
    const viewName = (name ?? job.object_name ?? "Untitled object").trim().slice(0, 80) || "Untitled object";
    insertView({
      id: viewId,
      job_id: jobId,
      name: viewName,
      created_at: Date.now(),
      thumb_path: thumbPath,
      glb_path: remap(job.glb_path)!,
      parts_json_path: remap(job.parts_json_path),
      part_names_json: getJob(jobId)?.part_names_json ?? null,
      object_name: job.object_name,
      photo_path: remap(job.photo_path),
    });
    updateJob(jobId, { status: "saved", view_id: viewId });
    return NextResponse.json({ viewId });
  } catch (err) {
    return errorResponse(err);
  }
}
