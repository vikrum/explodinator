import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";
import { updateJob } from "@/lib/db";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { requireJob } from "@/lib/jobdata";
import { fileUrl, jobDir } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Select one of the Vision foreground instances (fallback when SAM is unavailable). */
export async function POST(req: Request) {
  try {
    const { jobId, instanceId } = await readJson<{ jobId: string; instanceId: number }>(req);
    requireJob(jobId);
    const p = path.join(jobDir(jobId), "isolate", `instance_${Math.trunc(Number(instanceId))}.png`);
    if (!fs.existsSync(p)) throw new HttpError(404, "no such instance");
    updateJob(jobId, { mask_path: p, cutout_path: null });
    return NextResponse.json({ maskUrl: fileUrl(p) });
  } catch (err) {
    return errorResponse(err);
  }
}
