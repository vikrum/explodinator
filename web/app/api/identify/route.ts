import path from "node:path";
import { NextResponse } from "next/server";
import { identifyObject } from "@/lib/claude";
import { updateJob } from "@/lib/db";
import { normalizeImage } from "@/lib/fgmask";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { requireJob } from "@/lib/jobdata";
import { jobDir } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Claude: is this an object/person/animal, and what might it be called? */
export async function POST(req: Request) {
  try {
    const { jobId } = await readJson<{ jobId: string }>(req);
    const job = requireJob(jobId);
    if (!job.cutout_path) throw new HttpError(400, "Make the cut-out first");
    const small = path.join(jobDir(jobId), "identify.png");
    await normalizeImage(job.cutout_path, small, 1024, true);
    const result = await identifyObject(small);
    updateJob(jobId, { identify_json: JSON.stringify(result) });
    return NextResponse.json(result);
  } catch (err) {
    return errorResponse(err);
  }
}
