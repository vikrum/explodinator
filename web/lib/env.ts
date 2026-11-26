import "server-only";
import fs from "node:fs";
import path from "node:path";

/** Repo root: the directory that contains `web/`. Next runs with cwd = web/. */
function findRepoRoot(): string {
  let dir = process.cwd();
  for (let i = 0; i < 5; i++) {
    if (fs.existsSync(path.join(dir, "web", "package.json"))) return dir;
    const parent = path.dirname(dir);
    if (parent === dir) break;
    dir = parent;
  }
  // Fallback: assume cwd is web/.
  return path.resolve(process.cwd(), "..");
}

export const REPO_ROOT = findRepoRoot();

// Load secrets/config from the repo-root .env (gitignored). Existing process env wins.
const g = globalThis as unknown as { __explodinatorEnvLoaded?: boolean };
if (!g.__explodinatorEnvLoaded) {
  g.__explodinatorEnvLoaded = true;
  const envFile = path.join(REPO_ROOT, ".env");
  if (fs.existsSync(envFile)) {
    try {
      process.loadEnvFile(envFile);
    } catch (err) {
      console.warn(`[env] failed to load ${envFile}:`, err);
    }
  }
}

function env(name: string): string | undefined {
  const v = process.env[name];
  return v && v.trim() ? v.trim() : undefined;
}

export const config = {
  get anthropicApiKey() {
    return env("EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY");
  },
  get trellisUrl() {
    return env("EXPLODINATOR_TRELLIS_URL") ?? "http://127.0.0.1:8101";
  },
  get partsUrl() {
    return env("EXPLODINATOR_PARTS_URL") ?? "http://127.0.0.1:8102";
  },
  get segmentMethod() {
    return env("EXPLODINATOR_SEGMENT_METHOD") ?? env("EXPLODE_SEGMENT_METHOD") ?? "p3sam";
  },
  // 1024 is ~50–60 s on the M5 Max (vs ~30 s at 512) but gives cleaner thin parts
  // (glasses temples) for P3-SAM; see spike/trellis_bench.md.
  get trellisPipeline(): "512" | "1024" | "1024_cascade" {
    const v = env("EXPLODINATOR_TRELLIS_PIPELINE");
    return v === "512" || v === "1024_cascade" ? v : "1024";
  },
  get segmentK(): number | undefined {
    const k = env("EXPLODINATOR_SEGMENT_K");
    return k ? Number(k) : undefined;
  },
  get fgmaskBin() {
    const p = env("EXPLODINATOR_FGMASK_BIN") ?? "ml/isolate-swift/.build/release/fgmask";
    return path.isAbsolute(p) ? p : path.join(/*turbopackIgnore: true*/ REPO_ROOT, p);
  },
  claudeModel: "claude-opus-5-5",
};
