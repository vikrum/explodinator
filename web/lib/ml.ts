import "server-only";
import http from "node:http";
import { config } from "./env";

/** Thrown when an ML server cannot be reached at all (not running). Map to HTTP 503. */
export class MlUnavailableError extends Error {
  status = 503;
  constructor(public service: "trellis" | "parts", public url: string, cause?: unknown) {
    super(
      `${service === "trellis" ? "TRELLIS mesh" : "Parts/SAM"} server is not reachable at ${url}. ` +
        `Start it with scripts/dev.sh (or ml/${service}/.venv/bin/python ml/${service}/server.py).`,
    );
    this.cause = cause;
  }
}

/** Thrown when an ML server answered with a non-2xx status. */
export class MlRequestError extends Error {
  status = 502;
  constructor(public service: string, public path: string, public httpStatus: number, public body: string) {
    super(`${service} ${path} failed (${httpStatus}): ${extractDetail(body)}`);
  }
}

function extractDetail(body: string): string {
  try {
    const j = JSON.parse(body);
    if (typeof j?.detail === "string") return j.detail;
    if (j?.detail) return JSON.stringify(j.detail);
    if (typeof j?.error === "string") return j.error;
  } catch {}
  return body.slice(0, 500);
}

/** JSON request over node:http with no header/body timeout cap beyond `timeoutMs` (mesh takes minutes). */
function requestJson<T>(
  service: "trellis" | "parts",
  base: string,
  method: "GET" | "POST",
  path: string,
  body?: unknown,
  timeoutMs = 30_000,
  signal?: AbortSignal,
): Promise<T> {
  const url = new URL(path, base);
  const payload = body === undefined ? undefined : Buffer.from(JSON.stringify(body));
  return new Promise<T>((resolve, reject) => {
    const req = http.request(
      url,
      {
        method,
        headers: payload
          ? { "content-type": "application/json", "content-length": payload.length }
          : undefined,
        signal,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on("data", (c: Buffer) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          const status = res.statusCode ?? 0;
          if (status < 200 || status >= 300) {
            reject(new MlRequestError(service, path, status, text));
            return;
          }
          try {
            resolve(JSON.parse(text) as T);
          } catch {
            reject(new MlRequestError(service, path, status, `invalid JSON: ${text.slice(0, 200)}`));
          }
        });
        res.on("error", reject);
      },
    );
    req.setTimeout(timeoutMs, () => {
      req.destroy(new Error(`${service} ${path} timed out after ${Math.round(timeoutMs / 1000)}s`));
    });
    req.on("error", (err: NodeJS.ErrnoException) => {
      if (err.code === "ECONNREFUSED" || err.code === "EHOSTUNREACH" || err.code === "ENOTFOUND") {
        reject(new MlUnavailableError(service, base, err));
      } else {
        reject(err);
      }
    });
    if (payload) req.write(payload);
    req.end();
  });
}

// ---------------- TRELLIS (:8101) ----------------

export interface MeshRequest {
  job_id: string;
  image_path: string;
  out_dir: string;
  seed: number;
  pipeline_type: "512" | "1024" | "1024_cascade";
  steps: number;
  texture_size: number;
}
export interface MeshResponse {
  glb_path: string;
  timings: Record<string, number>;
  total_s: number;
  faces: number;
  peak_driver_gb: number;
}
export interface MeshProgress {
  stage: string | null;
  stage_index: number;
  stage_count: number;
  elapsed_s: number;
  done: boolean;
  error: string | null;
}

export const trellis = {
  health: () => requestJson<Record<string, unknown>>("trellis", config.trellisUrl, "GET", "/health", undefined, 3_000),
  mesh: (req: MeshRequest, signal?: AbortSignal) =>
    requestJson<MeshResponse>("trellis", config.trellisUrl, "POST", "/mesh", req, 30 * 60_000, signal),
  progress: (jobId: string) =>
    requestJson<MeshProgress>("trellis", config.trellisUrl, "GET", `/progress/${encodeURIComponent(jobId)}`, undefined, 3_000),
};

// ---------------- Parts / SAM (:8102) ----------------

export interface SamEmbedResponse { image_id: string; width: number; height: number }
export interface SamClickResponse { mask_path: string; score: number }
export interface CutoutResponse { out_path: string; bbox: number[] }
export interface SegmentRequest { glb_path: string; method: string; k?: number; out_dir: string }
export interface SegmentResponse { labels_path: string; n_parts: number; timings: Record<string, number> }
export interface PartsRequest { glb_path: string; labels_path: string; out_dir: string; min_area_frac: number }
export interface PartsResponse { glb_path: string; parts_json_path: string; n_parts: number }

export const parts = {
  health: () => requestJson<Record<string, unknown>>("parts", config.partsUrl, "GET", "/health", undefined, 3_000),
  samEmbed: (image_path: string) =>
    requestJson<SamEmbedResponse>("parts", config.partsUrl, "POST", "/sam/embed", { image_path }, 120_000),
  samClick: (image_id: string, points: [number, number, 0 | 1][], out_path: string) =>
    requestJson<SamClickResponse>("parts", config.partsUrl, "POST", "/sam/click", { image_id, points, out_path }, 60_000),
  cutout: (image_path: string, mask_path: string, out_path: string) =>
    requestJson<CutoutResponse>("parts", config.partsUrl, "POST", "/cutout", { image_path, mask_path, out_path }, 60_000),
  segment: (req: SegmentRequest, signal?: AbortSignal) =>
    requestJson<SegmentResponse>("parts", config.partsUrl, "POST", "/segment", req, 30 * 60_000, signal),
  parts: (req: PartsRequest, signal?: AbortSignal) =>
    requestJson<PartsResponse>("parts", config.partsUrl, "POST", "/parts", req, 15 * 60_000, signal),
};

export async function mlHealth() {
  const check = async (fn: () => Promise<Record<string, unknown>>) => {
    try {
      return { ok: true as const, info: await fn() };
    } catch (e) {
      return { ok: false as const, error: e instanceof Error ? e.message : String(e) };
    }
  };
  const [t, p] = await Promise.all([check(trellis.health), check(parts.health)]);
  return { trellis: { url: config.trellisUrl, ...t }, parts: { url: config.partsUrl, ...p } };
}
