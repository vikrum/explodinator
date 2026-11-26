import "server-only";
import { DatabaseSync } from "node:sqlite";
import path from "node:path";
import { DATA_DIR, ensureDir } from "./paths";

export type JobStatus =
  | "draft" // uploaded, wizard in progress
  | "queued"
  | "running"
  | "ready"
  | "failed"
  | "saved"
  | "discarded";

export interface JobRow {
  id: string;
  status: JobStatus;
  created_at: number;
  updated_at: number;
  object_name: string | null;
  photo_path: string | null;
  photo_width: number | null;
  photo_height: number | null;
  extra_photos_json: string | null;
  mask_path: string | null;
  cutout_path: string | null;
  sam_image_id: string | null;
  identify_json: string | null;
  glb_path: string | null;
  parts_json_path: string | null;
  part_names_json: string | null;
  segment_method: string | null;
  timings_json: string | null;
  error: string | null;
  view_id: string | null;
}

export interface JobEventRow {
  id: number;
  job_id: string;
  ts: number;
  stage: string;
  status: string;
  detail_json: string | null;
}

export interface ViewRow {
  id: string;
  job_id: string;
  name: string;
  created_at: number;
  thumb_path: string | null;
  glb_path: string;
  parts_json_path: string | null;
  part_names_json: string | null;
  object_name: string | null;
  photo_path: string | null;
}

const SCHEMA = `
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  object_name TEXT,
  photo_path TEXT,
  photo_width INTEGER,
  photo_height INTEGER,
  extra_photos_json TEXT,
  mask_path TEXT,
  cutout_path TEXT,
  sam_image_id TEXT,
  identify_json TEXT,
  glb_path TEXT,
  parts_json_path TEXT,
  part_names_json TEXT,
  segment_method TEXT,
  timings_json TEXT,
  error TEXT,
  view_id TEXT
);
CREATE TABLE IF NOT EXISTS job_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  ts INTEGER NOT NULL,
  stage TEXT NOT NULL,
  status TEXT NOT NULL,
  detail_json TEXT
);
CREATE INDEX IF NOT EXISTS job_events_job ON job_events(job_id, id);
CREATE TABLE IF NOT EXISTS views (
  id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL,
  name TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  thumb_path TEXT,
  glb_path TEXT NOT NULL,
  parts_json_path TEXT,
  part_names_json TEXT,
  object_name TEXT,
  photo_path TEXT
);
`;

const g = globalThis as unknown as { __explodinatorDb?: DatabaseSync };

export function db(): DatabaseSync {
  if (!g.__explodinatorDb) {
    ensureDir(DATA_DIR);
    const d = new DatabaseSync(path.join(DATA_DIR, "explodinator.db"));
    d.exec("PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 5000;");
    d.exec(SCHEMA);
    g.__explodinatorDb = d;
  }
  return g.__explodinatorDb;
}

// ---- jobs ----

export function createJob(id: string, fields: Partial<JobRow> = {}): JobRow {
  const now = Date.now();
  db()
    .prepare("INSERT INTO jobs (id, status, created_at, updated_at) VALUES (?, ?, ?, ?)")
    .run(id, "draft", now, now);
  if (Object.keys(fields).length) updateJob(id, fields);
  return getJob(id)!;
}

export function getJob(id: string): JobRow | undefined {
  return db().prepare("SELECT * FROM jobs WHERE id = ?").get(id) as JobRow | undefined;
}

const JOB_COLUMNS = new Set([
  "status", "object_name", "photo_path", "photo_width", "photo_height", "extra_photos_json",
  "mask_path", "cutout_path", "sam_image_id", "identify_json", "glb_path", "parts_json_path",
  "part_names_json", "segment_method", "timings_json", "error", "view_id",
]);

export function updateJob(id: string, fields: Partial<JobRow>) {
  const keys = Object.keys(fields).filter((k) => JOB_COLUMNS.has(k));
  if (!keys.length) return;
  const sets = keys.map((k) => `${k} = ?`).join(", ");
  const values = keys.map((k) => (fields as Record<string, unknown>)[k] ?? null) as (string | number | null)[];
  db()
    .prepare(`UPDATE jobs SET ${sets}, updated_at = ? WHERE id = ?`)
    .run(...values, Date.now(), id);
}

export function jobsWithStatus(...statuses: JobStatus[]): JobRow[] {
  const q = statuses.map(() => "?").join(",");
  return db()
    .prepare(`SELECT * FROM jobs WHERE status IN (${q}) ORDER BY created_at`)
    .all(...statuses) as unknown as JobRow[];
}

export function deleteJobRow(id: string) {
  db().prepare("DELETE FROM job_events WHERE job_id = ?").run(id);
  db().prepare("DELETE FROM jobs WHERE id = ?").run(id);
}

// ---- events ----

export function insertEvent(jobId: string, stage: string, status: string, detail?: unknown): JobEventRow {
  const ts = Date.now();
  const detailJson = detail === undefined ? null : JSON.stringify(detail);
  const res = db()
    .prepare("INSERT INTO job_events (job_id, ts, stage, status, detail_json) VALUES (?, ?, ?, ?, ?)")
    .run(jobId, ts, stage, status, detailJson);
  return { id: Number(res.lastInsertRowid), job_id: jobId, ts, stage, status, detail_json: detailJson };
}

export function eventsSince(jobId: string, afterId = 0): JobEventRow[] {
  return db()
    .prepare("SELECT * FROM job_events WHERE job_id = ? AND id > ? ORDER BY id")
    .all(jobId, afterId) as unknown as JobEventRow[];
}

// ---- views ----

export function insertView(v: ViewRow) {
  db()
    .prepare(
      `INSERT INTO views (id, job_id, name, created_at, thumb_path, glb_path, parts_json_path,
        part_names_json, object_name, photo_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    )
    .run(v.id, v.job_id, v.name, v.created_at, v.thumb_path, v.glb_path, v.parts_json_path,
      v.part_names_json, v.object_name, v.photo_path);
}

export function getView(id: string): ViewRow | undefined {
  return db().prepare("SELECT * FROM views WHERE id = ?").get(id) as ViewRow | undefined;
}

export function listViews(): ViewRow[] {
  return db().prepare("SELECT * FROM views ORDER BY created_at DESC").all() as unknown as ViewRow[];
}

export function renameView(id: string, name: string) {
  return db().prepare("UPDATE views SET name = ? WHERE id = ?").run(name, id).changes > 0;
}

export function setViewPartNames(id: string, namesJson: string) {
  db().prepare("UPDATE views SET part_names_json = ? WHERE id = ?").run(namesJson, id);
}

export function parseJson<T>(s: string | null | undefined, fallback: T): T {
  if (!s) return fallback;
  try {
    return JSON.parse(s) as T;
  } catch {
    return fallback;
  }
}
