"use client";

import { useEffect, useState } from "react";

interface Health {
  trellis: { ok: boolean; error?: string; url: string };
  parts: { ok: boolean; error?: string; url: string };
  claude: { configured: boolean };
  fgmask: { built: boolean };
}

/** Small row of dots showing which backends are up. */
export default function ServiceStatus() {
  const [h, setH] = useState<Health | null>(null);
  useEffect(() => {
    let alive = true;
    fetch("/api/health")
      .then((r) => r.json())
      .then((j) => alive && setH(j))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);
  if (!h) return null;
  const items: [string, boolean, string][] = [
    ["Mesh", h.trellis.ok, h.trellis.ok ? `TRELLIS up at ${h.trellis.url}` : h.trellis.error ?? "down"],
    ["Parts", h.parts.ok, h.parts.ok ? `Parts/SAM up at ${h.parts.url}` : h.parts.error ?? "down"],
    ["Claude", h.claude.configured, h.claude.configured ? "API key configured" : "EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY missing in .env"],
    ["Cut-out", h.fgmask.built, h.fgmask.built ? "fgmask built" : "fgmask not built"],
  ];
  return (
    <div className="flex items-center gap-3 text-xs text-zinc-500">
      {items.map(([label, ok, title]) => (
        <span key={label} title={title} className="flex items-center gap-1">
          <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-500" : "bg-red-400"}`} />
          {label}
        </span>
      ))}
    </div>
  );
}
