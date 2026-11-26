import fs from "node:fs";
import { NextResponse } from "next/server";
import { claudeConfigured } from "@/lib/claude";
import { config } from "@/lib/env";
import { mlHealth } from "@/lib/ml";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET() {
  const ml = await mlHealth();
  return NextResponse.json({
    ...ml,
    claude: { configured: claudeConfigured(), model: config.claudeModel },
    fgmask: { path: config.fgmaskBin, built: fs.existsSync(config.fgmaskBin) },
    segmentMethod: config.segmentMethod,
  });
}
