import fs from "node:fs";
import { NextResponse } from "next/server";
import { getJob, updateJob } from "@/lib/db";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { jobPayload, requireJob } from "@/lib/jobdata";
import { enqueue, queueInfo } from "@/lib/jobs/runner";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Start (or retry) generation for an uploaded + isolated job. */
export async function POST(req: Request) {
  try {
    const { jobId, objectName } = await readJson<{ jobId: string; objectName?: string }>(req);
    const job = requireJob(jobId);
    if (!job.cutout_path || !fs.existsSync(job.cutout_path)) throw new HttpError(400, "Make the cut-out first");
    if (job.status === "saved") throw new HttpError(409, "This job is already saved");
    const name = (objectName ?? job.object_name ?? "").trim().slice(0, 80);
    if (name) updateJob(jobId, { object_name: name });
    if (job.status !== "queued" && job.status !== "running") {
      updateJob(jobId, { glb_path: null, parts_json_path: null, part_names_json: null });
      enqueue(jobId);
    }
    return NextResponse.json({ job: jobPayload(getJob(jobId)!), queue: queueInfo(jobId) });
  } catch (err) {
    return errorResponse(err);
  }
}
