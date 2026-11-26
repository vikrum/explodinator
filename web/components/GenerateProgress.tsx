"use client";

import { useEffect, useRef, useState } from "react";
import { apiJson, fmtSecs } from "@/lib/format";

interface Ev {
  id: number | null;
  ts: number;
  stage: string;
  status: string;
  detail: Record<string, unknown> | null;
}

type StageStatus = "pending" | "running" | "done" | "failed";
interface StageState {
  status: StageStatus;
  start?: number;
  end?: number;
  elapsed?: number;
  error?: string;
  sub?: string;
  info?: string;
}

const STAGES = [
  { id: "mesh", label: "Build 3D mesh", hint: "TRELLIS.2 on the GPU, usually the longest step" },
  { id: "segment", label: "Split into parts", hint: "Segment the mesh surface" },
  { id: "parts", label: "Assemble parts", hint: "One mesh per part, cut faces capped" },
  { id: "name", label: "Name parts", hint: "Claude names each part once the viewer opens" },
] as const;

const TARGET_S = 300;

interface State {
  job: string; // queued | running | ready | failed | cancelled | ...
  stages: Record<string, StageState>;
  jobStart?: number;
  jobEnd?: number;
  error?: string;
  queuePos?: number;
}

const initial = (): State => ({ job: "connecting", stages: {} });

function reduce(s: State, ev: Ev): State {
  const stages = { ...s.stages };
  const d = ev.detail ?? {};
  if (ev.stage === "job") {
    switch (ev.status) {
      case "queued":
        return { ...s, job: "queued", queuePos: Number(d.position ?? 0), error: undefined };
      case "running":
        return { job: "running", stages: {}, jobStart: ev.ts };
      case "ready":
        return { ...s, job: "ready", jobEnd: ev.ts };
      case "failed":
      case "cancelled":
        return { ...s, job: ev.status, jobEnd: ev.ts, error: (d.error as string) ?? s.error };
    }
    return s;
  }
  const cur = stages[ev.stage] ?? { status: "pending" };
  if (ev.status === "running") stages[ev.stage] = { status: "running", start: ev.ts };
  else if (ev.status === "progress") {
    const i = Number(d.stage_index ?? 0), n = Number(d.stage_count ?? 0);
    stages[ev.stage] = {
      ...cur,
      status: cur.status === "pending" ? "running" : cur.status,
      start: cur.start ?? ev.ts,
      sub: d.stage ? `${String(d.stage)}${n ? ` (${i + 1}/${n})` : ""}` : cur.sub,
    };
  } else if (ev.status === "done") {
    const info: string[] = [];
    if (d.n_parts != null) info.push(`${d.n_parts} parts`);
    if (d.faces != null) info.push(`${Number(d.faces).toLocaleString()} faces`);
    if (d.method) info.push(String(d.method));
    stages[ev.stage] = { ...cur, status: "done", end: ev.ts, elapsed: Number(d.elapsed_s ?? 0), sub: undefined, info: info.join(" · ") };
  } else if (ev.status === "failed") {
    stages[ev.stage] = { ...cur, status: "failed", end: ev.ts, elapsed: Number(d.elapsed_s ?? 0), error: String(d.error ?? "failed") };
  }
  return { ...s, stages };
}

export default function GenerateProgress({ jobId, onReady }: { jobId: string; onReady?: () => void }) {
  const [state, setState] = useState<State>(initial);
  const [now, setNow] = useState(() => Date.now());
  const [retrying, setRetrying] = useState(false);
  const onReadyRef = useRef(onReady);
  useEffect(() => {
    onReadyRef.current = onReady;
  }, [onReady]);

  useEffect(() => {
    const es = new EventSource(`/api/jobs/${jobId}/events`);
    es.addEventListener("snapshot", (m) => {
      const snap = JSON.parse((m as MessageEvent).data) as { job: { status: string; error: string | null } };
      setState((s) => (s.job === "connecting" ? { ...s, job: snap.job.status, error: snap.job.error ?? undefined } : s));
    });
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data) as Ev;
      setState((s) => reduce(s, ev));
      if (ev.stage === "job" && ev.status === "ready") {
        es.close();
        onReadyRef.current?.();
      }
    };
    return () => es.close();
  }, [jobId]);

  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(t);
  }, []);

  const total = state.jobStart ? ((state.jobEnd ?? now) - state.jobStart) / 1000 : 0;
  const failed = state.job === "failed" || state.job === "cancelled";

  async function retry() {
    setRetrying(true);
    try {
      await apiJson(`/api/jobs`, { json: { jobId } });
    } catch (e) {
      setState((s) => ({ ...s, error: e instanceof Error ? e.message : String(e) }));
    } finally {
      setRetrying(false);
    }
  }

  return (
    <div className="w-full max-w-xl">
      <div className="mb-4 flex items-baseline justify-between">
        <h2 className="text-lg font-semibold">
          {state.job === "queued"
            ? `Waiting in queue${state.queuePos ? ` (${state.queuePos} ahead)` : ""}…`
            : state.job === "ready"
              ? "Done"
              : failed
                ? "Generation failed"
                : state.job === "connecting"
                  ? "Connecting…"
                  : "Generating…"}
        </h2>
        <span className={`font-mono text-sm ${total > TARGET_S ? "text-amber-600" : "text-zinc-500"}`}>
          {fmtSecs(total)} / {fmtSecs(TARGET_S)} target
        </span>
      </div>
      <div className="mb-5 h-1.5 overflow-hidden rounded-full bg-zinc-200">
        <div
          className={`h-full transition-all ${failed ? "bg-red-500" : total > TARGET_S ? "bg-amber-500" : "bg-orange-500"}`}
          style={{ width: `${Math.min(100, (total / TARGET_S) * 100)}%` }}
        />
      </div>
      <ol className="space-y-2">
        {STAGES.map((st) => {
          const ss = state.stages[st.id] ?? { status: "pending" as StageStatus };
          const elapsed = ss.status === "running" && ss.start ? (now - ss.start) / 1000 : ss.elapsed;
          return (
            <li key={st.id} className="flex items-start gap-3 rounded-lg border border-zinc-200 bg-white px-4 py-3">
              <StatusIcon status={ss.status} />
              <div className="min-w-0 flex-1">
                <div className="flex items-baseline justify-between gap-2">
                  <span className={`font-medium ${ss.status === "pending" ? "text-zinc-400" : ""}`}>{st.label}</span>
                  <span className="font-mono text-xs text-zinc-500">{elapsed ? fmtSecs(elapsed) : ""}</span>
                </div>
                <div className="text-xs text-zinc-500">
                  {ss.status === "running" && ss.sub ? ss.sub : ss.status === "done" && ss.info ? ss.info : st.hint}
                </div>
                {ss.error && <div className="mt-1 text-xs break-words text-red-600">{ss.error}</div>}
              </div>
            </li>
          );
        })}
      </ol>
      {failed && (
        <div className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
          <p className="break-words">{state.error ?? "The job did not finish."}</p>
          <button
            onClick={retry}
            disabled={retrying}
            className="mt-2 rounded-md bg-red-600 px-3 py-1.5 text-white hover:bg-red-700 disabled:opacity-50"
          >
            {retrying ? "Retrying…" : "Retry"}
          </button>
        </div>
      )}
    </div>
  );
}

function StatusIcon({ status }: { status: StageStatus }) {
  if (status === "done")
    return <span className="mt-0.5 flex h-5 w-5 items-center justify-center rounded-full bg-emerald-500 text-xs text-white">✓</span>;
  if (status === "failed")
    return <span className="mt-0.5 flex h-5 w-5 items-center justify-center rounded-full bg-red-500 text-xs text-white">!</span>;
  if (status === "running")
    return <span className="mt-0.5 h-5 w-5 animate-spin rounded-full border-2 border-orange-500 border-t-transparent" />;
  return <span className="mt-0.5 h-5 w-5 rounded-full border-2 border-zinc-300" />;
}
