import "server-only";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import path from "node:path";
import {
  getJob, insertEvent, jobsWithStatus, parseJson, updateJob, type JobEventRow,
} from "../db";
import { config } from "../env";
import { parts, trellis, MlUnavailableError } from "../ml";
import { ensureDir, jobDir } from "../paths";

/**
 * In-process job queue. Exactly one GPU job runs at a time.
 * State lives on globalThis so it survives Next dev HMR module reloads.
 */

export type Stage = "mesh" | "segment" | "parts" | "name" | "job";
export const PIPELINE_STAGES: { id: Stage; label: string }[] = [
  { id: "mesh", label: "Build 3D mesh (TRELLIS)" },
  { id: "segment", label: "Split into parts" },
  { id: "parts", label: "Assemble part meshes" },
  { id: "name", label: "Name parts (Claude)" },
];

/** Event shape sent to SSE clients. `id` is null for transient progress ticks. */
export interface JobEvent {
  id: number | null;
  job_id: string;
  ts: number;
  stage: string;
  status: string; // queued | running | progress | done | failed | ready | cancelled
  detail: Record<string, unknown> | null;
}

interface RunnerState {
  queue: string[];
  running: string | null;
  cancelled: Set<string>;
  emitter: EventEmitter;
  recovered: boolean;
}

const g = globalThis as unknown as { __explodinatorRunner?: RunnerState };
function state(): RunnerState {
  if (!g.__explodinatorRunner) {
    const emitter = new EventEmitter();
    emitter.setMaxListeners(100);
    g.__explodinatorRunner = { queue: [], running: null, cancelled: new Set(), emitter, recovered: false };
  }
  const s = g.__explodinatorRunner;
  if (!s.recovered) {
    s.recovered = true;
    recover(s);
  }
  return s;
}

export function toJobEvent(row: JobEventRow): JobEvent {
  return {
    id: row.id, job_id: row.job_id, ts: row.ts, stage: row.stage, status: row.status,
    detail: parseJson<Record<string, unknown> | null>(row.detail_json, null),
  };
}

/** Persist an event and broadcast it. */
export function recordEvent(jobId: string, stage: string, status: string, detail?: Record<string, unknown>) {
  const row = insertEvent(jobId, stage, status, detail);
  const ev = toJobEvent(row);
  state().emitter.emit(`job:${jobId}`, ev);
  return ev;
}

/** Broadcast a transient (not persisted) event, e.g. per-second mesh progress. */
function emitTransient(jobId: string, stage: string, status: string, detail: Record<string, unknown>) {
  const ev: JobEvent = { id: null, job_id: jobId, ts: Date.now(), stage, status, detail };
  state().emitter.emit(`job:${jobId}`, ev);
}

export function subscribe(jobId: string, fn: (ev: JobEvent) => void) {
  const s = state();
  s.emitter.on(`job:${jobId}`, fn);
  return () => s.emitter.off(`job:${jobId}`, fn);
}

export function queueInfo(jobId: string) {
  const s = state();
  return { running: s.running, position: s.queue.indexOf(jobId) };
}

export function enqueue(jobId: string) {
  const s = state();
  if (s.running === jobId || s.queue.includes(jobId)) return;
  s.cancelled.delete(jobId);
  s.queue.push(jobId);
  updateJob(jobId, { status: "queued", error: null });
  recordEvent(jobId, "job", "queued", { position: s.queue.length - 1 + (s.running ? 1 : 0) });
  void pump();
}

export function cancel(jobId: string) {
  const s = state();
  s.queue = s.queue.filter((j) => j !== jobId);
  if (s.running === jobId) s.cancelled.add(jobId);
}

function recover(s: RunnerState) {
  // Jobs interrupted by a server restart: re-queue queued ones, fail running ones.
  try {
    for (const j of jobsWithStatus("running")) {
      updateJob(j.id, { status: "failed", error: "Interrupted by a server restart. Retry to run it again." });
      insertEvent(j.id, "job", "failed", { error: "Interrupted by a server restart" });
    }
    for (const j of jobsWithStatus("queued")) s.queue.push(j.id);
    if (s.queue.length) setTimeout(() => void pump(), 0);
  } catch (err) {
    console.error("[runner] recover failed", err);
  }
}

async function pump() {
  const s = state();
  if (s.running) return;
  const next = s.queue.shift();
  if (!next) return;
  s.running = next;
  try {
    await runJob(next);
  } catch (err) {
    console.error(`[runner] job ${next} crashed`, err);
  } finally {
    s.running = null;
    s.cancelled.delete(next);
    void pump();
  }
}

class CancelledError extends Error {}

async function runJob(jobId: string) {
  const s = state();
  const job = getJob(jobId);
  if (!job) return;
  const dir = jobDir(jobId);
  const timings: Record<string, number> = {};
  const t0 = Date.now();
  updateJob(jobId, { status: "running", error: null, timings_json: null });
  recordEvent(jobId, "job", "running");

  const checkCancel = () => {
    if (s.cancelled.has(jobId)) throw new CancelledError("cancelled");
  };

  async function stage<T>(name: Stage, fn: () => Promise<T>, detail?: (r: T) => Record<string, unknown>) {
    checkCancel();
    const start = Date.now();
    recordEvent(jobId, name, "running");
    try {
      const r = await fn();
      const elapsed = (Date.now() - start) / 1000;
      timings[name] = elapsed;
      updateJob(jobId, { timings_json: JSON.stringify(timings) });
      recordEvent(jobId, name, "done", { elapsed_s: elapsed, ...(detail ? detail(r) : {}) });
      return r;
    } catch (err) {
      const elapsed = (Date.now() - start) / 1000;
      const msg = err instanceof Error ? err.message : String(err);
      recordEvent(jobId, name, "failed", { elapsed_s: elapsed, error: msg });
      throw err;
    }
  }

  try {
    const cutout = job.cutout_path;
    if (!cutout || !fs.existsSync(cutout)) throw new Error("No cut-out image for this job; redo the Isolate step.");

    // ---- mesh ----
    const mesh = await stage(
      "mesh",
      async () => {
        await trellis.health(); // fail fast with a clear 'not running' message
        let polling = true;
        let lastStage: string | null = null;
        const poll = (async () => {
          while (polling) {
            await new Promise((r) => setTimeout(r, 1000));
            if (!polling) break;
            try {
              const p = await trellis.progress(jobId);
              if (p.stage && p.stage !== lastStage) {
                lastStage = p.stage;
                recordEvent(jobId, "mesh", "progress", { ...p }); // persisted on sub-stage change
              } else {
                emitTransient(jobId, "mesh", "progress", { ...p }); // per-second tick, live only
              }
            } catch {
              // progress endpoint hiccups are non-fatal
            }
          }
        })();
        try {
          return await trellis.mesh({
            job_id: jobId,
            image_path: cutout,
            out_dir: ensureDir(path.join(dir, "mesh")),
            seed: 42,
            pipeline_type: config.trellisPipeline,
            steps: 12,
            texture_size: 1024,
          });
        } finally {
          polling = false;
          await poll;
        }
      },
      (r) => ({ faces: r.faces, total_s: r.total_s, peak_driver_gb: r.peak_driver_gb, timings: r.timings }),
    );

    // ---- segment ----
    const method = job.segment_method || config.segmentMethod;
    const seg = await stage(
      "segment",
      async () => {
        await parts.health();
        return parts.segment({
          glb_path: mesh.glb_path,
          method,
          ...(config.segmentK ? { k: config.segmentK } : {}),
          out_dir: ensureDir(path.join(dir, "segment")),
        });
      },
      (r) => ({ method, n_parts: r.n_parts, timings: r.timings }),
    );

    // ---- parts ----
    const built = await stage(
      "parts",
      () =>
        parts.parts({
          glb_path: mesh.glb_path,
          labels_path: seg.labels_path,
          out_dir: ensureDir(path.join(dir, "parts")),
          min_area_frac: 0.005,
        }),
      (r) => ({ n_parts: r.n_parts }),
    );

    checkCancel();
    timings.total = (Date.now() - t0) / 1000;
    updateJob(jobId, {
      status: "ready",
      glb_path: built.glb_path,
      parts_json_path: built.parts_json_path,
      segment_method: method,
      timings_json: JSON.stringify(timings),
    });
    recordEvent(jobId, "job", "ready", { timings });
  } catch (err) {
    if (err instanceof CancelledError) {
      recordEvent(jobId, "job", "cancelled");
      return;
    }
    const msg = err instanceof Error ? err.message : String(err);
    timings.total = (Date.now() - t0) / 1000;
    updateJob(jobId, {
      status: "failed",
      error: msg,
      timings_json: JSON.stringify(timings),
    });
    recordEvent(jobId, "job", "failed", {
      error: msg,
      service: err instanceof MlUnavailableError ? err.service : undefined,
    });
  }
}
