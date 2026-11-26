import { notFound } from "next/navigation";
import ViewerShell from "@/components/ViewerShell";
import { resolveViewerData } from "@/lib/jobdata";

export const dynamic = "force-dynamic";

/** /view/<viewId>, /view/<jobId> (unsaved result or in-progress job), or /view/stub (dev fixture). */
export default async function ViewPage({ params }: PageProps<"/view/[id]">) {
  const { id } = await params;
  const data = resolveViewerData(id);
  if (!data) notFound();
  return <ViewerShell key={`${data.kind}:${data.id}:${data.status}`} data={data} />;
}
