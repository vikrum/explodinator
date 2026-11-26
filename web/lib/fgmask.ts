import "server-only";
import { execFile } from "node:child_process";
import fs from "node:fs";
import { promisify } from "node:util";
import { config } from "./env";
import { HttpError } from "./http";

const execFileP = promisify(execFile);

export interface FgInstance {
  id: number;
  area: number;
  bbox: [number, number, number, number];
  centroid: [number, number];
  path: string;
}
export interface FgResult {
  instances: FgInstance[];
  width: number;
  height: number;
}

function bin() {
  const b = config.fgmaskBin;
  if (!fs.existsSync(b)) {
    throw new HttpError(
      503,
      `fgmask binary not found at ${b}. Build it: (cd ml/isolate-swift && swift build -c release)`,
    );
  }
  return b;
}

async function run<T>(args: string[]): Promise<T> {
  try {
    const { stdout } = await execFileP(bin(), args, { maxBuffer: 16 << 20, timeout: 120_000 });
    return JSON.parse(stdout) as T;
  } catch (err) {
    if (err instanceof HttpError) throw err;
    const e = err as { code?: number; stderr?: string; message?: string };
    const msg = (e.stderr || e.message || String(err)).trim().replace(/^error:\s*/, "");
    // exit code 2 = no foreground found / empty mask
    throw new HttpError(e.code === 2 ? 422 : 500, msg);
  }
}

/** Vision foreground instance masks → <outDir>/instance_<n>.png */
export function foregroundInstances(image: string, outDir: string) {
  return run<FgResult>([image, outDir]);
}

/** Upright (EXIF applied), long edge ≤ maxPx, PNG. Optionally flatten alpha onto white. */
export function normalizeImage(input: string, out: string, maxPx = 2048, white = false) {
  return run<{ out_path: string; width: number; height: number }>(
    ["normalize", input, out, String(maxPx), ...(white ? ["white"] : [])],
  );
}

/** RGBA cut-out, square crop around mask bbox with padding. */
export function cutoutImage(image: string, mask: string, out: string, padFrac = 0.08) {
  return run<{ out_path: string; bbox: number[] }>(["cutout", image, mask, out, String(padFrac)]);
}

/** Pick the "main object": largest area, discounted by distance from image centre. */
export function pickInstance(r: FgResult): FgInstance | undefined {
  const cx = r.width / 2;
  const cy = r.height / 2;
  const maxD = Math.hypot(cx, cy);
  let best: FgInstance | undefined;
  let bestScore = -Infinity;
  for (const inst of r.instances) {
    const d = Math.hypot(inst.centroid[0] - cx, inst.centroid[1] - cy) / maxD; // 0..1
    const score = inst.area * (1 - 0.6 * d);
    if (score > bestScore) {
      bestScore = score;
      best = inst;
    }
  }
  return best;
}
