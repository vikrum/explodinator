import Link from "next/link";
import { jobsWithStatus, listViews } from "@/lib/db";
import { fileUrl } from "@/lib/paths";
import ServiceStatus from "@/components/ServiceStatus";

export const dynamic = "force-dynamic";

const STATUS_LABEL: Record<string, string> = {
  queued: "Queued",
  running: "Generating…",
  ready: "Ready, not saved",
  failed: "Failed",
};

export default function LibraryPage() {
  const views = listViews();
  const pending = jobsWithStatus("queued", "running", "ready", "failed").reverse();
  return (
    <div className="mx-auto w-full max-w-6xl px-8 py-8">
      <div className="mb-6 flex items-center justify-between">
        <h1 className="text-2xl font-semibold">Library</h1>
        <ServiceStatus />
      </div>

      {pending.length > 0 && (
        <section className="mb-8">
          <h2 className="mb-2 text-sm font-medium text-zinc-500">In progress and unsaved</h2>
          <ul className="flex flex-wrap gap-2">
            {pending.map((j) => (
              <li key={j.id}>
                <Link
                  href={j.status === "ready" || j.status === "failed" ? `/view/${j.id}` : `/new?job=${j.id}`}
                  className="flex items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-sm hover:border-zinc-400"
                >
                  <span className="font-medium">{j.object_name || "Untitled"}</span>
                  <span className={`text-xs ${j.status === "failed" ? "text-red-600" : "text-zinc-500"}`}>{STATUS_LABEL[j.status]}</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}

      {views.length === 0 ? (
        <div className="flex flex-col items-center rounded-2xl border-2 border-dashed border-zinc-300 bg-white py-20 text-center">
          <p className="text-lg font-medium">No exploded views yet</p>
          <p className="mt-1 text-sm text-zinc-500">Upload a photo of an object to make your first one.</p>
          <Link href="/new" className="mt-5 rounded-md bg-orange-500 px-4 py-2 font-medium text-white hover:bg-orange-600">
            New exploded view
          </Link>
        </div>
      ) : (
        <ul className="grid grid-cols-3 gap-5 xl:grid-cols-4">
          {views.map((v) => {
            const thumb = fileUrl(v.thumb_path);
            return (
              <li key={v.id}>
                <Link href={`/view/${v.id}`} className="group block overflow-hidden rounded-xl border border-zinc-200 bg-white hover:border-zinc-400 hover:shadow-sm">
                  <div className="aspect-[4/3] bg-zinc-100">
                    {thumb ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={thumb} alt={v.name} className="h-full w-full object-cover" />
                    ) : (
                      <div className="flex h-full items-center justify-center text-sm text-zinc-400">No thumbnail</div>
                    )}
                  </div>
                  <div className="px-3 py-2">
                    <div className="truncate font-medium group-hover:text-orange-600">{v.name}</div>
                    <div className="text-xs text-zinc-500">{new Date(v.created_at).toLocaleDateString()}</div>
                  </div>
                </Link>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
