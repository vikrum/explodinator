import NewWizard from "@/components/NewWizard";
import { getJob } from "@/lib/db";

export const dynamic = "force-dynamic";

export default async function NewPage({ searchParams }: PageProps<"/new">) {
  const { job } = await searchParams;
  const row = typeof job === "string" ? getJob(job) : undefined;
  // Only resume jobs that have been submitted for generation.
  const jobId = row && ["queued", "running", "failed", "ready"].includes(row.status) ? row.id : null;
  return <NewWizard key={jobId ?? "new"} resumeJobId={jobId} />;
}
