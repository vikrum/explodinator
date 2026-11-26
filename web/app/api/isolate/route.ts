import path from "node:path";
import { NextResponse } from "next/server";
import { updateJob } from "@/lib/db";
import { foregroundInstances, pickInstance, type FgResult } from "@/lib/fgmask";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { requireJob } from "@/lib/jobdata";
import { parts } from "@/lib/ml";
import { fileUrl, jobDir } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Kick off SAM image embedding in the background so later clicks are fast. */
function embedInBackground(jobId: string, photoPath: string) {
  parts
    .samEmbed(photoPath)
    .then((r) => updateJob(jobId, { sam_image_id: r.image_id }))
    .catch((err) => console.warn(`[isolate] SAM embed skipped for ${jobId}: ${err.message}`));
}

export async function POST(req: Request) {
  try {
    const { jobId } = await readJson<{ jobId: string }>(req);
    const job = requireJob(jobId);
    if (!job.photo_path) throw new HttpError(400, "job has no photo");
    const outDir = path.join(jobDir(jobId), "isolate");
    let result: FgResult = { instances: [], width: job.photo_width ?? 0, height: job.photo_height ?? 0 };
    let message: string | null = null;
    try {
      result = await foregroundInstances(job.photo_path, outDir);
    } catch (err) {
      if (err instanceof HttpError && err.status === 422) {
        message = "No obvious foreground object found. Click the object in the photo to select it.";
      } else throw err;
    }
    const chosen = pickInstance(result);
    updateJob(jobId, { mask_path: chosen?.path ?? null, sam_image_id: null, cutout_path: null });
    embedInBackground(jobId, job.photo_path);
    return NextResponse.json({
      width: result.width,
      height: result.height,
      chosen: chosen?.id ?? null,
      maskUrl: fileUrl(chosen?.path),
      instances: result.instances.map((i) => ({
        id: i.id, area: i.area, bbox: i.bbox, centroid: i.centroid, maskUrl: fileUrl(i.path),
      })),
      message,
    });
  } catch (err) {
    return errorResponse(err);
  }
}
