import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { createJob, deleteJobRow } from "@/lib/db";
import { normalizeImage } from "@/lib/fgmask";
import { errorResponse, HttpError } from "@/lib/http";
import { jobPayload } from "@/lib/jobdata";
import { ensureDir, jobDir, newId } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

function extOf(f: File) {
  const e = path.extname(f.name || "").toLowerCase();
  return /^\.[a-z0-9]{1,5}$/.test(e) ? e : ".img";
}

/** multipart: `photo` (required), `extra` (0..n, stored but unused in M1). */
export async function POST(req: Request) {
  const id = newId();
  const dir = jobDir(id);
  try {
    const form = await req.formData().catch(() => {
      throw new HttpError(400, "Expected multipart/form-data");
    });
    const photo = form.get("photo");
    if (!(photo instanceof File) || photo.size === 0) throw new HttpError(400, "Missing `photo` file");
    if (photo.size > 60 << 20) throw new HttpError(413, "Photo is larger than 60 MB");
    ensureDir(dir);
    const original = path.join(dir, `original${extOf(photo)}`);
    fs.writeFileSync(original, Buffer.from(await photo.arrayBuffer()));

    // Upright (EXIF orientation baked in), long edge ≤ 2048; used by everything downstream.
    const photoPath = path.join(dir, "photo.png");
    let norm;
    try {
      norm = await normalizeImage(original, photoPath, 2048);
    } catch (err) {
      throw new HttpError(415, `Could not read that image: ${err instanceof Error ? err.message : err}`);
    }

    const extras: string[] = [];
    const extraFiles = form.getAll("extra").filter((f): f is File => f instanceof File && f.size > 0);
    if (extraFiles.length) {
      const exDir = ensureDir(path.join(dir, "extras"));
      for (const [i, f] of extraFiles.entries()) {
        const p = path.join(exDir, `extra_${i}${extOf(f)}`);
        fs.writeFileSync(p, Buffer.from(await f.arrayBuffer()));
        extras.push(p);
      }
    }
    const job = createJob(id, {
      photo_path: photoPath,
      photo_width: norm.width,
      photo_height: norm.height,
      extra_photos_json: JSON.stringify(extras),
    });
    return NextResponse.json({ jobId: id, job: jobPayload(job) });
  } catch (err) {
    fs.rmSync(dir, { recursive: true, force: true });
    try { deleteJobRow(id); } catch {}
    return errorResponse(err);
  }
}
