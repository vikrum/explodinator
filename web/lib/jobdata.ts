import "server-only";
import fs from "node:fs";
import path from "node:path";
import { getJob, getView, parseJson, type JobRow, type ViewRow } from "./db";
import { REPO_ROOT } from "./env";
import { HttpError } from "./http";
import { DATA_DIR, ensureDir, fileUrl } from "./paths";

export function requireJob(id: string): JobRow {
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) throw new HttpError(400, "invalid job id");
  const job = getJob(id);
  if (!job || job.status === "discarded") throw new HttpError(404, `job ${id} not found`);
  return job;
}

export type PartNameMap = Record<string, string>;

export function jobPayload(job: JobRow) {
  const v = job.updated_at;
  return {
    id: job.id,
    status: job.status,
    createdAt: job.created_at,
    objectName: job.object_name,
    photoUrl: fileUrl(job.photo_path),
    photoWidth: job.photo_width,
    photoHeight: job.photo_height,
    maskUrl: fileUrl(job.mask_path),
    cutoutUrl: fileUrl(job.cutout_path, v),
    identify: parseJson<{ subject: string; candidates: string[] } | null>(job.identify_json, null),
    glbUrl: fileUrl(job.glb_path),
    partsJsonUrl: fileUrl(job.parts_json_path),
    partNames: parseJson<PartNameMap | null>(job.part_names_json, null),
    segmentMethod: job.segment_method,
    timings: parseJson<Record<string, number> | null>(job.timings_json, null),
    error: job.error,
    viewId: job.view_id,
  };
}
export type JobPayload = ReturnType<typeof jobPayload>;

/** Everything the /view/[id] page needs, for a saved view, a job, or the dev stub. */
export interface ViewerData {
  kind: "view" | "job" | "stub";
  id: string;
  jobId: string;
  viewId: string | null;
  name: string;
  objectName: string;
  glbUrl: string | null;
  partsJsonUrl: string | null;
  partNames: PartNameMap | null;
  status: string;
  error: string | null;
  timings: Record<string, number> | null;
  photoUrl: string | null;
}

function fromView(v: ViewRow): ViewerData {
  return {
    kind: "view", id: v.id, jobId: v.job_id, viewId: v.id, name: v.name,
    objectName: v.object_name ?? v.name,
    glbUrl: fileUrl(v.glb_path), partsJsonUrl: fileUrl(v.parts_json_path),
    partNames: parseJson<PartNameMap | null>(v.part_names_json, null),
    status: "saved", error: null, timings: null, photoUrl: fileUrl(v.photo_path),
  };
}

/** Copy the parts-thread stub (ml/parts/outputs/stub) into data/stub so /api/files can serve it. */
function ensureStub(): { glb: string; json: string | null } | null {
  const srcDir = path.join(/*turbopackIgnore: true*/ REPO_ROOT, "ml", "parts", "outputs", "stub");
  const dst = ensureDir(path.join(DATA_DIR, "stub"));
  const candidates: [string, string][] = [
    [path.join(srcDir, "stub_parts.glb"), path.join(dst, "stub_parts.glb")],
    [path.join(srcDir, "stub_parts.json"), path.join(dst, "stub_parts.json")],
  ];
  for (const [src, out] of candidates) {
    if (fs.existsSync(/*turbopackIgnore: true*/ src)) {
      const s = fs.statSync(/*turbopackIgnore: true*/ src);
      if (!fs.existsSync(/*turbopackIgnore: true*/ out) || fs.statSync(/*turbopackIgnore: true*/ out).mtimeMs < s.mtimeMs) fs.copyFileSync(/*turbopackIgnore: true*/ src, out);
    }
  }
  const glb = path.join(dst, "stub_parts.glb");
  const json = path.join(dst, "stub_parts.json");
  if (!fs.existsSync(glb)) return null;
  return { glb, json: fs.existsSync(json) ? json : null };
}

export function stubNamesPath() {
  return path.join(DATA_DIR, "stub", "part_names.json");
}

export function resolveViewerData(id: string): ViewerData | null {
  if (id === "stub") {
    const stub = ensureStub();
    if (!stub) return null;
    const namesFile = stubNamesPath();
    return {
      kind: "stub", id: "stub", jobId: "stub", viewId: null, name: "Stub glasses (dev)",
      objectName: "eyeglasses", glbUrl: fileUrl(stub.glb), partsJsonUrl: fileUrl(stub.json),
      partNames: fs.existsSync(namesFile) ? parseJson<PartNameMap | null>(fs.readFileSync(namesFile, "utf8"), null) : null,
      status: "ready", error: null, timings: null, photoUrl: null,
    };
  }
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) return null;
  const view = getView(id);
  if (view) return fromView(view);
  const job = getJob(id);
  if (!job || job.status === "discarded") return null;
  if (job.status === "saved" && job.view_id) {
    const v = getView(job.view_id);
    if (v) return fromView(v);
  }
  return {
    kind: "job", id: job.id, jobId: job.id, viewId: null,
    name: job.object_name || "Untitled object", objectName: job.object_name || "object",
    glbUrl: fileUrl(job.glb_path), partsJsonUrl: fileUrl(job.parts_json_path),
    partNames: parseJson<PartNameMap | null>(job.part_names_json, null),
    status: job.status, error: job.error,
    timings: parseJson<Record<string, number> | null>(job.timings_json, null),
    photoUrl: fileUrl(job.photo_path),
  };
}
