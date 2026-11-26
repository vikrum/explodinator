"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useRef, useState } from "react";
import GenerateProgress from "@/components/GenerateProgress";
import type { ViewerApi } from "@/components/ExplodedViewer";
import { apiJson, fmtSecs } from "@/lib/format";
import { useViewer, type PartInfo } from "@/lib/viewerStore";

const ExplodedViewer = dynamic(() => import("@/components/ExplodedViewer"), {
  ssr: false,
  loading: () => <div className="flex h-full items-center justify-center text-sm text-zinc-500">Loading viewer…</div>,
});

export interface ViewerShellData {
  kind: "view" | "job" | "stub";
  id: string;
  jobId: string;
  viewId: string | null;
  name: string;
  objectName: string;
  glbUrl: string | null;
  partsJsonUrl: string | null;
  partNames: Record<string, string> | null;
  status: string;
  error: string | null;
  timings: Record<string, number> | null;
}

type NamingState = "idle" | "naming" | "done" | "failed";

export default function ViewerShell({ data }: { data: ViewerShellData }) {
  const router = useRouter();
  const apiRef = useRef<ViewerApi | null>(null);
  const [names, setNames] = useState<Record<string, string>>(data.partNames ?? {});
  const [naming, setNaming] = useState<NamingState>(data.partNames ? "done" : "idle");
  const [namingError, setNamingError] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [name, setName] = useState(data.name);
  const [editing, setEditing] = useState<null | "rename" | "save">(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const parts = useViewer((s) => s.parts);
  const selected = useViewer((s) => s.selected);
  const explode = useViewer((s) => s.explode);

  const displayName = useCallback(
    (p: PartInfo) => names[p.id] ?? (naming === "naming" ? "…" : `Part ${p.index + 1}`),
    [names, naming],
  );

  const runNaming = useCallback(
    async (infos: PartInfo[]) => {
      const api = apiRef.current;
      if (!api || !infos.length) return;
      setNaming("naming");
      setNamingError(null);
      try {
        // Let textures/environment finish uploading before the offscreen renders.
        await new Promise((r) => setTimeout(r, 400));
        const images = api.renderPartImages(384);
        const res = await apiJson<{ names: Record<string, string> }>(`/api/jobs/${data.jobId}/name-parts`, {
          json: { objectName: data.objectName, parts: images },
        });
        setNames(res.names);
        setNaming("done");
      } catch (e) {
        setNames(Object.fromEntries(infos.map((p) => [p.id, `Part ${p.index + 1}`])));
        setNaming("failed");
        setNamingError(e instanceof Error ? e.message : String(e));
      }
    },
    [data.jobId, data.objectName],
  );

  // onParts fires again when OrbitControls registers (and twice under StrictMode);
  // name each job's parts only once so we make a single Claude call.
  const namingStarted = useRef<string | null>(null);
  const onParts = useCallback(
    (infos: PartInfo[]) => {
      const missing = infos.some((p) => !(data.partNames ?? {})[p.id]);
      if (!missing || namingStarted.current === data.jobId) return;
      namingStarted.current = data.jobId;
      void runNaming(infos);
    },
    [data.jobId, data.partNames, runNaming],
  );

  if (data.kind === "job" && data.status === "draft") {
    return (
      <div className="p-10 text-zinc-600">
        This photo hasn&apos;t been sent for generation yet.{" "}
        <Link href="/new" className="text-orange-600 hover:underline">Start a new one</Link>.
      </div>
    );
  }
  if (data.kind === "job" && data.status !== "ready") {
    return (
      <div className="flex flex-1 flex-col items-center px-6 py-12">
        <GenerateProgress jobId={data.jobId} onReady={() => router.refresh()} />
      </div>
    );
  }
  if (!data.glbUrl) {
    return <div className="p-10 text-zinc-500">This result has no 3D model.</div>;
  }

  const selectedPart = parts.find((p) => p.id === selected);
  const saved = data.kind === "view";

  async function save() {
    setBusy(true);
    setActionError(null);
    try {
      const thumbnail = apiRef.current?.captureThumbnail() ?? undefined;
      const res = await apiJson<{ viewId: string }>("/api/views", {
        json: { jobId: data.jobId, name: draft.trim() || name, thumbnail },
      });
      router.replace(`/view/${res.viewId}`);
      router.refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  async function rename() {
    const n = draft.trim();
    if (!n || !data.viewId) return setEditing(null);
    setBusy(true);
    try {
      await apiJson(`/api/views/${data.viewId}`, { method: "PATCH", json: { name: n } });
      setName(n);
      setEditing(null);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function discard() {
    if (!confirm("Discard this result? It will be deleted.")) return;
    setBusy(true);
    try {
      await apiJson(`/api/jobs/${data.jobId}`, { method: "DELETE" });
      router.push("/");
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-0 flex-1">
      <div className="relative min-w-0 flex-1">
        <ExplodedViewer glbUrl={data.glbUrl} partsJsonUrl={data.partsJsonUrl} apiRef={apiRef} onParts={onParts} onError={setLoadError} />
        {loadError && (
          <div className="absolute inset-x-6 top-6 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">{loadError}</div>
        )}
        <div className="pointer-events-none absolute bottom-4 left-4 text-xs text-zinc-500">
          Drag to rotate · scroll to zoom · right-drag to pan · click a part
        </div>
      </div>

      <aside className="flex w-80 shrink-0 flex-col gap-5 overflow-y-auto border-l border-zinc-200 bg-white p-5">
        <div>
          {editing === "rename" ? (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void rename();
              }}
              className="flex gap-2"
            >
              <input
                autoFocus
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => e.key === "Escape" && setEditing(null)}
                className="min-w-0 flex-1 rounded-md border border-zinc-300 px-2 py-1 text-lg font-semibold"
              />
              <button disabled={busy} className="rounded-md bg-zinc-900 px-3 text-sm text-white">Save</button>
            </form>
          ) : (
            <h1 className="flex items-start gap-2 text-xl font-semibold">
              <span className="break-words">{name}</span>
              {saved && (
                <button
                  onClick={() => {
                    setDraft(name);
                    setEditing("rename");
                  }}
                  className="mt-1 text-xs font-normal text-zinc-500 hover:text-zinc-900"
                  title="Rename"
                >
                  Rename
                </button>
              )}
            </h1>
          )}
          <p className="mt-1 text-xs text-zinc-500">
            {saved ? "Saved in library" : data.kind === "stub" ? "Dev stub model" : "Not saved yet"}
            {data.timings?.total ? ` · generated in ${fmtSecs(data.timings.total)}` : ""}
          </p>
        </div>

        <label className="block">
          <div className="mb-1 flex justify-between text-sm font-medium">
            <span>Explode</span>
            <span className="font-mono text-xs text-zinc-500">{Math.round(explode * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={explode}
            onChange={(e) => useViewer.getState().setExplode(Number(e.target.value))}
            className="w-full accent-orange-500"
          />
          <div className="flex justify-between text-xs text-zinc-400">
            <span>Assembled</span>
            <span>Exploded</span>
          </div>
        </label>

        <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3">
          <div className="text-xs tracking-wide text-zinc-500 uppercase">Selected part</div>
          <div className="mt-1 text-lg font-semibold">{selectedPart ? displayName(selectedPart) : <span className="text-zinc-400">Click a part</span>}</div>
          {selectedPart?.areaFrac != null && (
            <div className="text-xs text-zinc-500">{(selectedPart.areaFrac * 100).toFixed(1)}% of surface</div>
          )}
        </div>

        <div className="min-h-0">
          <div className="mb-2 flex items-center justify-between text-sm font-medium">
            <span>Parts ({parts.length})</span>
            {naming === "naming" && (
              <span className="flex items-center gap-1.5 text-xs text-zinc-500">
                <span className="h-3 w-3 animate-spin rounded-full border-2 border-orange-500 border-t-transparent" />
                Naming parts…
              </span>
            )}
            {naming === "failed" && (
              <button onClick={() => void runNaming(parts)} className="text-xs text-orange-600 hover:underline">
                Retry naming
              </button>
            )}
          </div>
          {namingError && <p className="mb-2 text-xs break-words text-amber-700">Naming failed: {namingError}</p>}
          <ul className="space-y-0.5">
            {parts.map((p) => (
              <li key={p.id}>
                <button
                  onClick={() => useViewer.getState().select(selected === p.id ? null : p.id)}
                  onMouseEnter={() => useViewer.getState().hover(p.id)}
                  onMouseLeave={() => useViewer.getState().hover(null)}
                  className={`flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-sm ${
                    selected === p.id ? "bg-orange-100 text-orange-900" : "hover:bg-zinc-100"
                  }`}
                >
                  <span className="truncate">{displayName(p)}</span>
                  <span className="ml-2 font-mono text-[10px] text-zinc-400">{p.id}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>

        <div className="mt-auto space-y-2 border-t border-zinc-200 pt-4">
          {actionError && <p className="text-xs break-words text-red-600">{actionError}</p>}
          {data.kind === "job" &&
            (editing === "save" ? (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  void save();
                }}
                className="space-y-2"
              >
                <input
                  autoFocus
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  placeholder="Name"
                  className="w-full rounded-md border border-zinc-300 px-2 py-1.5 text-sm"
                />
                <div className="flex gap-2">
                  <button disabled={busy} className="flex-1 rounded-md bg-orange-500 py-2 text-sm font-medium text-white hover:bg-orange-600 disabled:opacity-50">
                    {busy ? "Saving…" : "Save to library"}
                  </button>
                  <button type="button" onClick={() => setEditing(null)} className="rounded-md px-3 text-sm text-zinc-600 hover:bg-zinc-100">
                    Cancel
                  </button>
                </div>
              </form>
            ) : (
              <div className="flex gap-2">
                <button
                  onClick={() => {
                    setDraft(name);
                    setEditing("save");
                  }}
                  disabled={busy}
                  className="flex-1 rounded-md bg-orange-500 py-2 text-sm font-medium text-white hover:bg-orange-600 disabled:opacity-50"
                >
                  Save
                </button>
                <button onClick={discard} disabled={busy} className="flex-1 rounded-md border border-zinc-300 py-2 text-sm hover:bg-zinc-100 disabled:opacity-50">
                  Discard
                </button>
              </div>
            ))}
          <Link href="/" className="block text-center text-sm text-zinc-500 hover:text-zinc-900">
            ← Library
          </Link>
        </div>
      </aside>
    </div>
  );
}
