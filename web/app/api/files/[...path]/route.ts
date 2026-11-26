import fs from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { resolveDataPath } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const TYPES: Record<string, string> = {
  ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
  ".gif": "image/gif", ".heic": "image/heic", ".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
  ".json": "application/json", ".txt": "text/plain; charset=utf-8",
};

export async function GET(_req: Request, ctx: RouteContext<"/api/files/[...path]">) {
  const { path: segments } = await ctx.params;
  const abs = resolveDataPath(segments);
  if (!abs) return new Response("forbidden", { status: 403 });
  let stat: fs.Stats;
  try {
    stat = fs.statSync(abs);
  } catch {
    return new Response("not found", { status: 404 });
  }
  if (!stat.isFile()) return new Response("not found", { status: 404 });
  const type = TYPES[path.extname(abs).toLowerCase()] ?? "application/octet-stream";
  const body = Readable.toWeb(fs.createReadStream(abs)) as ReadableStream;
  return new Response(body, {
    headers: {
      "content-type": type,
      "content-length": String(stat.size),
      "cache-control": "no-cache",
      "last-modified": stat.mtime.toUTCString(),
    },
  });
}
