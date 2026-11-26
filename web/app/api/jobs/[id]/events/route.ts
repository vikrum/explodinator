import { eventsSince, getJob } from "@/lib/db";
import { jobPayload } from "@/lib/jobdata";
import { queueInfo, subscribe, toJobEvent, type JobEvent } from "@/lib/jobs/runner";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

/** Server-Sent Events: replays stored events after Last-Event-ID, then streams live ones. */
export async function GET(req: Request, ctx: RouteContext<"/api/jobs/[id]/events">) {
  const { id } = await ctx.params;
  const job = getJob(id);
  if (!job) return new Response(JSON.stringify({ error: `job ${id} not found` }), { status: 404 });
  const url = new URL(req.url);
  const lastId = Number(req.headers.get("last-event-id") ?? url.searchParams.get("after") ?? 0) || 0;
  const enc = new TextEncoder();
  let cleanup = () => {};

  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      let closed = false;
      const write = (s: string) => {
        if (closed) return;
        try {
          controller.enqueue(enc.encode(s));
        } catch {
          cleanup();
        }
      };
      let maxId = lastId;
      const send = (ev: JobEvent) => {
        if (ev.id != null) {
          if (ev.id <= maxId) return;
          maxId = ev.id;
        }
        write(`${ev.id != null ? `id: ${ev.id}\n` : ""}data: ${JSON.stringify(ev)}\n\n`);
      };
      // Subscribe before replaying so nothing falls in the gap; buffer until replay is done.
      let buffer: JobEvent[] | null = [];
      const unsub = subscribe(id, (ev) => (buffer ? buffer.push(ev) : send(ev)));
      write(`event: snapshot\ndata: ${JSON.stringify({ job: jobPayload(job), queue: queueInfo(id) })}\n\n`);
      for (const row of eventsSince(id, lastId)) send(toJobEvent(row));
      for (const ev of buffer) send(ev);
      buffer = null;
      const ping = setInterval(() => write(`: ping\n\n`), 15_000);
      cleanup = () => {
        if (closed) return;
        closed = true;
        clearInterval(ping);
        unsub();
        try {
          controller.close();
        } catch {}
      };
      req.signal.addEventListener("abort", () => cleanup());
    },
    cancel() {
      cleanup();
    },
  });

  return new Response(stream, {
    headers: {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      connection: "keep-alive",
      "x-accel-buffering": "no",
    },
  });
}
