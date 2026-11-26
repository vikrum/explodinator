import fs from "node:fs";
import { NextResponse } from "next/server";
import { eventsSince, getJob, updateJob } from "@/lib/db";
import { errorResponse, HttpError } from "@/lib/http";
import { jobPayload, requireJob } from "@/lib/jobdata";
import { cancel, queueInfo, toJobEvent } from "@/lib/jobs/runner";
import { jobDir } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(_req: Request, ctx: RouteContext<"/api/jobs/[id]">) {
  try {
    const { id } = await ctx.params;
    const job = requireJob(id);
    return NextResponse.json({
      job: jobPayload(job),
      events: eventsSince(id).map(toJobEvent),
      queue: queueInfo(id),
    });
  } catch (err) {
    return errorResponse(err);
  }
}

/** Discard an unsaved result: cancels it if queued/running and deletes its files. */
export async function DELETE(_req: Request, ctx: RouteContext<"/api/jobs/[id]">) {
  try {
    const { id } = await ctx.params;
    const job = requireJob(id);
    if (job.status === "saved") throw new HttpError(409, "Saved views can't be deleted");
    cancel(id);
    updateJob(id, { status: "discarded" });
    fs.rmSync(jobDir(id), { recursive: true, force: true });
    return NextResponse.json({ ok: true, status: getJob(id)?.status });
  } catch (err) {
    return errorResponse(err);
  }
}
