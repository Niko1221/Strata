import type { NativeJob } from './native';
import type { UpdateCheckResult } from './types';

/** What the host says about a job a restart cut short. */
export const INTERRUPTED = 'The host restarted before completion. Check diagnostics, then retry; completed files are kept.';
const updateKinds = new Set(['update-strata', 'update-engine']);
const engineTabKinds = new Set(['engine-choice', 'update-engine', 'compare-engines']);

function jobTime(job: NativeJob): number {
  return Date.parse(job.finishedAt ?? job.startedAt);
}

function checkConfirmsEngineCurrent(check: UpdateCheckResult | null | undefined, afterJob: NativeJob): boolean {
  if (!check?.engine?.confirmedCurrent) return false;
  const checked = Date.parse(check.checkedAt ?? '');
  if (!Number.isFinite(checked)) return false;
  const t = jobTime(afterJob);
  return !Number.isFinite(t) || checked >= t;
}

/**
 * A later finished update of the same component settles the restart interruption of an earlier one (ported from #3578 by medking82).
 * The records are never changed: a running retry, another component or an ordinary failure stays a plain failure.
 */
export function recoveredInterruptions(jobs: readonly NativeJob[]): Set<string> {
  const time = (job: NativeJob) => Date.parse(job.startedAt);
  return new Set(jobs.filter(job => job.state === 'error' && updateKinds.has(job.kind) && job.error === INTERRUPTED && Number.isFinite(time(job))
    && jobs.some(later => later.state === 'done' && later.kind === job.kind && Number.isFinite(time(later)) && time(later) > time(job))).map(job => job.id));
}

/** The text of a failed job's alert. The alert stays red; an interruption a later update has settled says so in plain words. */
export function jobErrorText(job: NativeJob, jobs: readonly NativeJob[]): string {
  return recoveredInterruptions(jobs).has(job.id)
    ? 'This update was cut short when the app restarted. A later update finished, so nothing needs doing.'
    : job.error ?? job.summary;
}

/**
 * The failed update Settings > About shows under its buttons: per component, the last failed one, and only while no later update of the same
 * component has finished, the job has not been reconciled/dismissed, and (for engine errors) no newer check confirmed engines are current
 * (#12695, #12748). Jobs remain intact in native-jobs.json for Diagnostics.
 */
export function currentUpdateFailure(jobs: readonly NativeJob[], check?: UpdateCheckResult | null): NativeJob | undefined {
  const time = (job: NativeJob) => Date.parse(job.startedAt);
  const failures = jobs.filter(job => {
    if (job.state !== 'error' || !updateKinds.has(job.kind)) return false;
    if (job.resolvedAt || job.dismissed) return false;
    if (job.kind === 'update-engine' && checkConfirmsEngineCurrent(check, job)) return false;
    return !jobs.some(later => later.state === 'done' && later.kind === job.kind && Number.isFinite(time(later)) && (!Number.isFinite(time(job)) || time(later) > time(job)));
  });
  return failures.at(-1);
}

/**
 * Active "Control updated. Engine update is still pending" banner (#12695, #12748): hidden once reconciled/dismissed,
 * once a later update-engine finishes cleanly, or once a newer check confirms all engines are current.
 */
export function pendingEngineNotice(jobs: readonly NativeJob[], check?: UpdateCheckResult | null): NativeJob | undefined {
  const pending = jobs.slice().reverse().find(job =>
    job.kind === 'update-strata'
    && job.state === 'done'
    && (job.result?.enginePending === true || job.result?.result?.enginePending === true),
  );
  if (!pending || pending.resolvedAt || pending.dismissed) return undefined;
  if (checkConfirmsEngineCurrent(check, pending)) return undefined;
  const pt = jobTime(pending);
  if (jobs.some(later => later.kind === 'update-engine' && later.state === 'done' && Number.isFinite(jobTime(later)) && (!Number.isFinite(pt) || jobTime(later) >= pt))) {
    return undefined;
  }
  return pending;
}

/**
 * The latest unresolved engine-tab error banner for Models → Engines (#12695, #12748): suppresses reconciled/dismissed
 * errors, historical failures superseded by a later successful engine job, and update-engine errors cleared by a newer
 * check confirming all engines are current, while keeping Diagnostics history intact.
 */
export function currentEngineTabError(jobs: readonly NativeJob[], check?: UpdateCheckResult | null): NativeJob | undefined {
  const latest = jobs.slice().reverse().find(job => {
    if (!engineTabKinds.has(job.kind)) return false;
    if (job.state === 'error' && (job.resolvedAt || job.dismissed)) return false;
    if (job.state === 'error' && job.kind === 'update-engine' && checkConfirmsEngineCurrent(check, job)) return false;
    return job.state === 'error' || job.state === 'done';
  });
  return latest?.state === 'error' ? latest : undefined;
}

/**
 * Deduplicate Models → Engines failure banners (#12587): when an inline engine download job fails and is already
 * rendered as `bannerErrorJob`, suppress any duplicate local `error` card carrying the same message so the user
 * sees exactly one dismissible ErrorNotice.
 */
export function dedupeEngineTabError(
  bannerErrorJob: Pick<NativeJob, 'error' | 'summary'> | null | undefined,
  localError: { message: string; detail?: string } | null | undefined,
): { message: string; detail?: string } | null {
  if (!localError) return null;
  if (!bannerErrorJob) return localError;
  const bannerMessage = (bannerErrorJob.error || bannerErrorJob.summary || '').trim();
  if (bannerMessage && localError.message.trim() === bannerMessage) return null;
  return localError;
}

/**
 * A Strata or engine update that finished after the update check shown was made: that check is out of date (it still says “Update available”,
 * and its cache is keyed to the Control version that runs until a restart). Settings > About then checks again. The job’s id, or undefined.
 */
export function updateFinishedAfter(jobs: readonly NativeJob[], checkedAt: string | undefined): string | undefined {
  const checked = Date.parse(checkedAt ?? '');
  if (!Number.isFinite(checked)) return undefined;
  const ended = (job: NativeJob) => Date.parse(job.finishedAt ?? job.startedAt);
  return jobs.filter(job => job.state === 'done' && updateKinds.has(job.kind) && ended(job) > checked).at(-1)?.id;
}
