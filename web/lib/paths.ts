import "server-only";
import fs from "node:fs";
import path from "node:path";
import { REPO_ROOT } from "./env";

export const DATA_DIR = path.join(REPO_ROOT, "data");
export const JOBS_DIR = path.join(DATA_DIR, "jobs");
export const LIBRARY_DIR = path.join(DATA_DIR, "library");

export function jobDir(id: string) {
  return path.join(JOBS_DIR, safeId(id));
}
export function libraryDir(id: string) {
  return path.join(LIBRARY_DIR, safeId(id));
}

export function ensureDir(dir: string) {
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

export function safeId(id: string) {
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) throw new Error(`invalid id: ${id}`);
  return id;
}

/** Absolute path under data/ → URL served by /api/files. Returns null if outside data/. */
export function fileUrl(abs: string | null | undefined, bust?: string | number): string | null {
  if (!abs) return null;
  const rel = path.relative(DATA_DIR, abs);
  if (rel.startsWith("..") || path.isAbsolute(rel)) return null;
  const url = "/api/files/" + rel.split(path.sep).map(encodeURIComponent).join("/");
  return bust !== undefined ? `${url}?v=${bust}` : url;
}

/** Resolve a /api/files path segment list to an absolute path inside data/, or null. */
export function resolveDataPath(segments: string[]): string | null {
  const abs = path.resolve(DATA_DIR, ...segments.map((s) => decodeURIComponent(s)));
  const rel = path.relative(DATA_DIR, abs);
  if (!rel || rel.startsWith("..") || path.isAbsolute(rel)) return null;
  return abs;
}

export function newId(): string {
  const t = Date.now().toString(36);
  const r = Math.random().toString(36).slice(2, 8);
  return `${t}${r}`;
}
