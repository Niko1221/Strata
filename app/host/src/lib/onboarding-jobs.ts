/**
 * The first-run wizard remembers the install job and the tune job of step 3 and 4 by id (setup state on disk). After a restart, or when the host forgot the job
 * (an interrupted run, an older app), the id names no job: the wizard then waited on a job that never answers (#8619). Ids the host does not know are dropped.
 */
export interface JobIds { installJobId?: string; tuneJobId?: string }

/** The ids to clear: the ones in `ids` that no job of `jobs` carries. Nothing is cleared while the host has not answered yet (`known` false). */
export function staleJobIds(ids: JobIds, jobs: readonly { id: string }[] | undefined, known: boolean): JobIds {
  if (!known || !jobs) return {};
  const have = new Set(jobs.map(j => j.id));
  const out: JobIds = {};
  if (ids.installJobId && !have.has(ids.installJobId)) out.installJobId = '';
  if (ids.tuneJobId && !have.has(ids.tuneJobId)) out.tuneJobId = '';
  return out;
}
