"use client";

import { useRouter } from "next/navigation";
import { useRef, useState } from "react";
import GenerateProgress from "@/components/GenerateProgress";
import { apiJson } from "@/lib/format";

type Step = "upload" | "isolate" | "identify" | "generate";
const STEPS: { id: Step; label: string }[] = [
  { id: "upload", label: "Upload" },
  { id: "isolate", label: "Isolate" },
  { id: "identify", label: "Identify" },
  { id: "generate", label: "Generate" },
];

interface Instance {
  id: number;
  area: number;
  bbox: [number, number, number, number];
  centroid: [number, number];
  maskUrl: string;
}
interface IsolateRes {
  width: number;
  height: number;
  chosen: number | null;
  maskUrl: string | null;
  instances: Instance[];
  message: string | null;
}
interface IdentifyRes {
  subject: "object" | "person" | "animal";
  candidates: string[];
}
type Pt = [number, number, 0 | 1];

export default function NewWizard({ resumeJobId }: { resumeJobId?: string | null }) {
  const router = useRouter();
  const [step, setStep] = useState<Step>(resumeJobId ? "generate" : "upload");
  const [jobId, setJobId] = useState<string | null>(resumeJobId ?? null);
  const [photo, setPhoto] = useState<{ url: string; w: number; h: number } | null>(null);
  const [iso, setIso] = useState<IsolateRes | null>(null);
  const [maskUrl, setMaskUrl] = useState<string | null>(null);
  const [points, setPoints] = useState<Pt[]>([]);
  const [cutoutUrl, setCutoutUrl] = useState<string | null>(null);
  const [ident, setIdent] = useState<IdentifyRes | null>(null);
  const [identError, setIdentError] = useState<string | null>(null);
  const [objectName, setObjectName] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const imgWrap = useRef<HTMLDivElement>(null);

  const fail = (e: unknown) => setError(e instanceof Error ? e.message : String(e));

  // ---------------- upload ----------------
  async function upload(files: File[]) {
    const images = files.filter((f) => f.type.startsWith("image/") || /\.(heic|heif)$/i.test(f.name));
    if (!images.length) return setError("Please choose an image file.");
    setError(null);
    setBusy("Uploading…");
    try {
      const fd = new FormData();
      fd.append("photo", images[0]);
      for (const f of images.slice(1)) fd.append("extra", f);
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? "Upload failed");
      setJobId(data.jobId);
      setPhoto({ url: data.job.photoUrl, w: data.job.photoWidth, h: data.job.photoHeight });
      setStep("isolate");
      setBusy("Finding the main object…");
      const r = await apiJson<IsolateRes>("/api/isolate", { json: { jobId: data.jobId } });
      setIso(r);
      setMaskUrl(r.maskUrl);
      setPoints([]);
      setNotice(r.message);
    } catch (e) {
      fail(e);
    } finally {
      setBusy(null);
    }
  }

  // ---------------- isolate ----------------
  function toImageCoords(e: React.MouseEvent) {
    const el = imgWrap.current;
    if (!el || !photo) return null;
    const r = el.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * photo.w;
    const y = ((e.clientY - r.top) / r.height) * photo.h;
    return [Math.round(x), Math.round(y)] as [number, number];
  }

  async function clickAt(e: React.MouseEvent, positive: boolean) {
    e.preventDefault();
    if (!jobId || busy) return;
    const xy = toImageCoords(e);
    if (!xy) return;
    let next: Pt[];
    if (positive && !e.shiftKey) next = [[xy[0], xy[1], 1]];
    else {
      next = [...points];
      if (!next.length) {
        const chosen = iso?.instances.find((i) => i.id === iso.chosen);
        if (!chosen) return setNotice("Left-click the object you want first.");
        next.push([Math.round(chosen.centroid[0]), Math.round(chosen.centroid[1]), 1]);
      }
      next.push([xy[0], xy[1], positive ? 1 : 0]);
    }
    setPoints(next);
    setError(null);
    setNotice(null);
    setBusy("Selecting…");
    try {
      const r = await apiJson<{ maskUrl: string; score: number }>("/api/isolate/click", { json: { jobId, points: next } });
      setMaskUrl(r.maskUrl);
    } catch (err) {
      const status = (err as { status?: number }).status;
      if (status === 503 && positive && iso?.instances.length) {
        // SAM offline: fall back to the automatic instance under the click.
        const hits = iso.instances
          .filter((i) => xy[0] >= i.bbox[0] && xy[0] <= i.bbox[0] + i.bbox[2] && xy[1] >= i.bbox[1] && xy[1] <= i.bbox[1] + i.bbox[3])
          .sort((a, b) => a.area - b.area);
        if (hits.length) {
          const r = await apiJson<{ maskUrl: string }>("/api/isolate/select", { json: { jobId, instanceId: hits[0].id } }).catch(() => null);
          if (r) setMaskUrl(r.maskUrl);
        }
        setNotice(`Click-to-select needs the SAM server, which is offline (${(err as Error).message}). ${hits.length ? "Picked the nearest automatic cut-out instead." : ""}`);
        setPoints([]);
      } else fail(err);
    } finally {
      setBusy(null);
    }
  }

  async function resetToAuto() {
    if (!jobId || !iso) return;
    setPoints([]);
    setNotice(null);
    if (iso.chosen != null) {
      const r = await apiJson<{ maskUrl: string }>("/api/isolate/select", { json: { jobId, instanceId: iso.chosen } }).catch(fail);
      if (r) setMaskUrl(r.maskUrl);
    }
  }

  async function confirmIsolate() {
    if (!jobId) return;
    setError(null);
    setBusy("Cutting out…");
    try {
      const c = await apiJson<{ cutoutUrl: string }>("/api/cutout", { json: { jobId } });
      setCutoutUrl(c.cutoutUrl);
      setStep("identify");
      setIdent(null);
      setIdentError(null);
      setBusy("Asking Claude what this is…");
      try {
        const r = await apiJson<IdentifyRes>("/api/identify", { json: { jobId } });
        setIdent(r);
        if (r.candidates[0]) setObjectName(r.candidates[0]);
      } catch (e) {
        setIdentError(e instanceof Error ? e.message : String(e));
      }
    } catch (e) {
      fail(e);
    } finally {
      setBusy(null);
    }
  }

  // ---------------- generate ----------------
  async function generate() {
    if (!jobId || !objectName.trim()) return;
    setError(null);
    setBusy("Starting…");
    try {
      await apiJson("/api/jobs", { json: { jobId, objectName: objectName.trim() } });
      setStep("generate");
      router.replace(`/new?job=${jobId}`);
    } catch (e) {
      fail(e);
    } finally {
      setBusy(null);
    }
  }

  function startOver() {
    if (jobId && step !== "generate") void fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
    setJobId(null);
    setPhoto(null);
    setIso(null);
    setMaskUrl(null);
    setPoints([]);
    setCutoutUrl(null);
    setIdent(null);
    setIdentError(null);
    setObjectName("");
    setError(null);
    setNotice(null);
    setStep("upload");
    router.replace("/new");
  }

  const stepIdx = STEPS.findIndex((s) => s.id === step);
  const refused = ident && ident.subject !== "object";

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col px-8 py-8">
      <ol className="mb-8 flex items-center gap-2 text-sm">
        {STEPS.map((s, i) => (
          <li key={s.id} className="flex items-center gap-2">
            <span
              className={`flex h-6 w-6 items-center justify-center rounded-full text-xs font-semibold ${
                i < stepIdx ? "bg-emerald-500 text-white" : i === stepIdx ? "bg-orange-500 text-white" : "bg-zinc-200 text-zinc-500"
              }`}
            >
              {i < stepIdx ? "✓" : i + 1}
            </span>
            <span className={i === stepIdx ? "font-medium" : "text-zinc-500"}>{s.label}</span>
            {i < STEPS.length - 1 && <span className="mx-2 h-px w-10 bg-zinc-300" />}
          </li>
        ))}
        {step !== "upload" && step !== "generate" && (
          <li className="ml-auto">
            <button onClick={startOver} className="text-zinc-500 hover:text-zinc-900">Start over</button>
          </li>
        )}
      </ol>

      {error && <div className="mb-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm break-words text-red-700">{error}</div>}

      {step === "upload" && (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            void upload(Array.from(e.dataTransfer.files));
          }}
          onClick={() => !busy && fileRef.current?.click()}
          className={`flex flex-1 cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-16 text-center transition ${
            dragOver ? "border-orange-500 bg-orange-50" : "border-zinc-300 bg-white hover:border-zinc-400"
          }`}
        >
          <input
            ref={fileRef}
            type="file"
            accept="image/*,.heic,.heif"
            multiple
            hidden
            onChange={(e) => void upload(Array.from(e.target.files ?? []))}
          />
          <div className="text-4xl">📷</div>
          <p className="mt-4 text-lg font-medium">{busy ?? "Drop a photo of an object here"}</p>
          <p className="mt-1 text-sm text-zinc-500">or click to choose a file. Extra angles are optional (select several; the first is the main photo).</p>
        </div>
      )}

      {step === "isolate" && photo && (
        <div className="flex gap-8">
          <div className="min-w-0 flex-1">
            <div
              ref={imgWrap}
              className="relative mx-auto w-fit cursor-crosshair overflow-hidden rounded-lg bg-zinc-200 select-none"
              onClick={(e) => void clickAt(e, true)}
              onContextMenu={(e) => void clickAt(e, false)}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={photo.url} alt="Uploaded photo" draggable={false} className="block max-h-[68vh] w-auto" />
              {maskUrl && (
                <>
                  <div className="pointer-events-none absolute inset-0 bg-black/45" />
                  <div
                    className="pointer-events-none absolute inset-0"
                    style={{
                      backgroundImage: `url(${photo.url})`,
                      backgroundSize: "100% 100%",
                      maskImage: `url(${maskUrl})`,
                      maskMode: "luminance",
                      maskSize: "100% 100%",
                      WebkitMaskImage: `url(${maskUrl})`,
                      WebkitMaskSize: "100% 100%",
                    }}
                  />
                  <div
                    className="pointer-events-none absolute inset-0 bg-orange-400/30"
                    style={{ maskImage: `url(${maskUrl})`, maskMode: "luminance", maskSize: "100% 100%", WebkitMaskImage: `url(${maskUrl})`, WebkitMaskSize: "100% 100%" }}
                  />
                </>
              )}
              {points.map(([x, y, l], i) => (
                <span
                  key={i}
                  className={`pointer-events-none absolute h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow ${l ? "bg-emerald-500" : "bg-red-500"}`}
                  style={{ left: `${(x / photo.w) * 100}%`, top: `${(y / photo.h) * 100}%` }}
                />
              ))}
              {busy && (
                <div className="absolute inset-x-0 bottom-0 bg-black/60 px-3 py-2 text-center text-sm text-white">{busy}</div>
              )}
            </div>
          </div>
          <div className="w-72 shrink-0 space-y-4">
            <h2 className="text-lg font-semibold">Is this the object?</h2>
            <p className="text-sm text-zinc-600">
              The highlighted area is our best guess. If it&apos;s wrong, <b>click</b> the object you want.{" "}
              <b>Right-click</b> to remove an area, <b>shift-click</b> to add one.
            </p>
            {iso && iso.instances.length > 1 && (
              <p className="text-xs text-zinc-500">{iso.instances.length} candidate objects found automatically.</p>
            )}
            {notice && <p className="rounded-md bg-amber-50 p-2 text-xs text-amber-800">{notice}</p>}
            <div className="flex flex-col gap-2">
              <button
                onClick={confirmIsolate}
                disabled={!!busy || !maskUrl}
                className="rounded-md bg-orange-500 py-2 font-medium text-white hover:bg-orange-600 disabled:opacity-50"
              >
                Looks right, continue
              </button>
              {points.length > 0 && iso?.chosen != null && (
                <button onClick={resetToAuto} disabled={!!busy} className="rounded-md border border-zinc-300 py-2 text-sm hover:bg-zinc-100">
                  Reset to automatic guess
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {step === "identify" && (
        <div className="flex gap-8">
          <div className="checker flex h-80 w-80 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-zinc-200">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            {cutoutUrl && <img src={cutoutUrl} alt="Cut-out" className="max-h-full max-w-full" />}
          </div>
          <div className="min-w-0 flex-1 space-y-4">
            {refused ? (
              <div className="rounded-lg border border-zinc-200 bg-white p-5">
                <h2 className="text-lg font-semibold">
                  {ident.subject === "person" ? "That looks like a person" : "That looks like an animal"}
                </h2>
                <p className="mt-2 text-sm text-zinc-600">
                  Sorry, Explodinator only takes apart objects, not {ident.subject === "person" ? "people" : "pets or other animals"}. Try a photo of a thing
                  instead: glasses, a toy, a gadget.
                </p>
                <button onClick={startOver} className="mt-4 rounded-md bg-zinc-900 px-4 py-2 text-sm text-white">
                  Choose another photo
                </button>
              </div>
            ) : (
              <>
                <h2 className="text-lg font-semibold">What is it?</h2>
                <p className="text-sm text-zinc-600">The name is only a hint used to name the parts.</p>
                {busy && <p className="text-sm text-zinc-500">{busy}</p>}
                {identError && (
                  <p className="rounded-md bg-amber-50 p-2 text-xs break-words text-amber-800">
                    Couldn&apos;t get suggestions: {identError} You can still type a name.
                  </p>
                )}
                {ident && ident.candidates.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {ident.candidates.map((c) => (
                      <button
                        key={c}
                        onClick={() => setObjectName(c)}
                        className={`rounded-full border px-3 py-1 text-sm ${
                          objectName === c ? "border-orange-500 bg-orange-50 text-orange-800" : "border-zinc-300 hover:bg-zinc-100"
                        }`}
                      >
                        {c}
                      </button>
                    ))}
                  </div>
                )}
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    void generate();
                  }}
                  className="flex gap-2"
                >
                  <input
                    value={objectName}
                    onChange={(e) => setObjectName(e.target.value)}
                    placeholder="e.g. reading glasses"
                    className="min-w-0 flex-1 rounded-md border border-zinc-300 px-3 py-2"
                  />
                  <button
                    disabled={!objectName.trim() || (!!busy && busy !== "Asking Claude what this is…")}
                    className="rounded-md bg-orange-500 px-5 py-2 font-medium text-white hover:bg-orange-600 disabled:opacity-50"
                  >
                    Generate
                  </button>
                </form>
                <button onClick={() => setStep("isolate")} className="text-sm text-zinc-500 hover:text-zinc-900">
                  ← Back to selection
                </button>
              </>
            )}
          </div>
        </div>
      )}

      {step === "generate" && jobId && (
        <div className="flex flex-col items-center">
          <GenerateProgress jobId={jobId} onReady={() => router.push(`/view/${jobId}`)} />
          <p className="mt-6 text-xs text-zinc-500">You can leave this page; the job keeps running. It will show up on the library page.</p>
        </div>
      )}
    </div>
  );
}
