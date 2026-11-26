import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { updateJob } from "@/lib/db";
import { cutoutImage } from "@/lib/fgmask";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { requireJob } from "@/lib/jobdata";
import { MlUnavailableError, parts } from "@/lib/ml";
import { fileUrl, jobDir } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** RGBA cut-out of the selected mask. Uses the parts server; falls back to the local Swift tool. */
export async function POST(req: Request) {
  try {
    const { jobId } = await readJson<{ jobId: string }>(req);
    const job = requireJob(jobId);
    if (!job.photo_path || !job.mask_path || !fs.existsSync(job.mask_path)) {
      throw new HttpError(400, "Select an object first (no mask for this job)");
    }
    const out = path.join(jobDir(jobId), "cutout.png");
    let bbox: number[];
    let via: "parts" | "fgmask" = "parts";
    try {
      bbox = (await parts.cutout(job.photo_path, job.mask_path, out)).bbox;
    } catch (err) {
      // Parts server down or erroring: the local Swift tool does the same job.
      if (!(err instanceof MlUnavailableError)) console.warn(`[cutout] parts /cutout failed, using fgmask: ${err instanceof Error ? err.message : err}`);
      via = "fgmask";
      bbox = (await cutoutImage(job.photo_path, job.mask_path, out)).bbox;
    }
    updateJob(jobId, { cutout_path: out });
    return NextResponse.json({ cutoutUrl: fileUrl(out, Date.now()), bbox, via });
  } catch (err) {
    return errorResponse(err);
  }
}
