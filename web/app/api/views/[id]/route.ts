import { NextResponse } from "next/server";
import { getView, renameView } from "@/lib/db";
import { errorResponse, HttpError, readJson } from "@/lib/http";
import { fileUrl } from "@/lib/paths";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(_req: Request, ctx: RouteContext<"/api/views/[id]">) {
  const { id } = await ctx.params;
  const v = getView(id);
  if (!v) return NextResponse.json({ error: "view not found" }, { status: 404 });
  return NextResponse.json({ id: v.id, name: v.name, objectName: v.object_name, thumbUrl: fileUrl(v.thumb_path), glbUrl: fileUrl(v.glb_path) });
}

/** Rename a saved view. Body: { name } */
export async function PATCH(req: Request, ctx: RouteContext<"/api/views/[id]">) {
  try {
    const { id } = await ctx.params;
    const { name } = await readJson<{ name: string }>(req);
    const clean = String(name ?? "").trim().slice(0, 80);
    if (!clean) throw new HttpError(400, "name must not be empty");
    if (!renameView(id, clean)) throw new HttpError(404, "view not found");
    return NextResponse.json({ id, name: clean });
  } catch (err) {
    return errorResponse(err);
  }
}
