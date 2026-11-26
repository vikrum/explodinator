import path from "node:path";
import { NextResponse } from "next/server";
import { getJob, updateJob } from "@/lib/db";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { requireJob } from "@/lib/jobdata";
import { MlRequestError, parts } from "@/lib/ml";
import { ensureDir, fileUrl, jobDir } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type Pt = [number, number, 0 | 1];

/** SAM 2.1 point prompt: points are [x, y, 1=positive|0=negative] in photo.png pixels. */
export async function POST(req: Request) {
  try {
    const { jobId, points } = await readJson<{ jobId: string; points: Pt[] }>(req);
    const job = requireJob(jobId);
    if (!job.photo_path) throw new HttpError(400, "job has no photo");
    if (!Array.isArray(points) || !points.length || points.length > 32) throw new HttpError(400, "points must be a non-empty array");
    const pts: Pt[] = points.map(([x, y, l]) => [Math.round(Number(x)), Math.round(Number(y)), l ? 1 : 0]);
    if (pts.some(([x, y]) => !Number.isFinite(x) || !Number.isFinite(y))) throw new HttpError(400, "bad point");

    const embed = async () => {
      const r = await parts.samEmbed(job.photo_path!);
      updateJob(jobId, { sam_image_id: r.image_id });
      return r.image_id;
    };
    let imageId = getJob(jobId)?.sam_image_id || (await embed());
    const out = path.join(ensureDir(path.join(jobDir(jobId), "isolate")), `sam_${Date.now()}.png`);
    let res;
    try {
      res = await parts.samClick(imageId, pts, out);
    } catch (err) {
      // Embedding cache may have been evicted (server restart): re-embed once.
      if (err instanceof MlRequestError && (err.httpStatus === 404 || err.httpStatus === 410 || err.httpStatus === 400)) {
        imageId = await embed();
        res = await parts.samClick(imageId, pts, out);
      } else throw err;
    }
    updateJob(jobId, { mask_path: res.mask_path, cutout_path: null });
    return NextResponse.json({ maskUrl: fileUrl(res.mask_path), score: res.score });
  } catch (err) {
    return errorResponse(err);
  }
}
