import { localeTag, tr } from './i18n';
import type { Task } from './tasks';

export type TaskOutcome = 'never' | 'running' | 'done' | 'blocked' | 'error' | 'stopped' | 'interrupted';

/** The host can finish generating an answer even if it denied an operation. */
export function taskOutcome(task: Task): TaskOutcome {
  switch (task.status) {
    case 'running': return 'running';
    case 'cancelled':
    case 'stopped': return 'stopped';
    case 'interrupted': return 'interrupted';
    case 'error':
    case 'failed': return 'error';
    case 'idle': return 'never';
    case 'blocked': return 'blocked';
  }
  if (task.error) return 'error';
  if (task.attention) return 'blocked';
  if (task.status === 'done' || (!task.status && task.output && task.lastRunAt)) return 'done';
  // A start time alone is not evidence that the attempt finished.
  return task.lastRunAt ? 'interrupted' : 'never';
}

export function outcomeLabel(task: Task): string {
  switch (taskOutcome(task)) {
    case 'never': return tr('Not run yet');
    case 'running': return tr('Running');
    case 'done': return tr('Completed');
    case 'blocked': return tr('Change blocked');
    case 'error': return tr('Failed');
    case 'stopped': return tr('Stopped');
    case 'interrupted': return tr('Interrupted');
  }
}

/** Older hosts didn't clear output on retry. Only a completed or blocked run
 * can own an answer. New hosts also mark the attempt that supplied its files. */
export function hasTaskResult(task: Task): boolean {
  const outcome = taskOutcome(task);
  if (outcome !== 'done' && outcome !== 'blocked') return false;
  if (task.resultRunAt !== undefined) return !!task.resultRunAt && task.resultRunAt === task.lastRunAt;
  return !task.lastRunAt || !task.finishedAt || Date.parse(task.finishedAt) >= Date.parse(task.lastRunAt);
}

export function taskAnswer(task: Task): string {
  return hasTaskResult(task) ? task.output ?? '' : '';
}

export function taskFiles(task: Task): NonNullable<Task['files']> {
  const outcome = taskOutcome(task);
  if (outcome === 'running' || outcome === 'never') return [];
  const current = task.resultRunAt && task.resultRunAt === task.lastRunAt;
  if ((!current && !hasTaskResult(task)) || !Array.isArray(task.files)) return [];
  return task.files.filter(f => f && typeof f.path === 'string' && f.path);
}

/** The commands that were ended with the run, in one sentence. The answer may still promise their result. */
export function stoppedLine(task: Pick<Task, 'stoppedCommands'>): string {
  return task.stoppedCommands?.length ? tr('Still running at the end of the task, so it was stopped: {0}', [task.stoppedCommands.join(', ')]) : '';
}

/** Old reports made a claim about all changes when just one operation was
 * denied. Limit that generated note to the operation the host observed. */
export function blockedReason(reason?: string | null): string {
  return (reason ?? '')
    .replace(/^This task (?:wanted to change something and )?needed a yes, which nobody could give while it ran by itself: /, '')
    .replace(/\. Nothing was changed\.(?: Edit the task and let it make changes if you want it to\.)?$/, '.');
}

/** Callers display the zone explicitly alongside the formatted date. */
export function when(iso?: string | null, timeZone?: string): string {
  if (!iso || !Number.isFinite(Date.parse(iso))) return '';
  try {
    return new Date(iso).toLocaleString(localeTag(), { timeZone, dateStyle: 'medium', timeStyle: 'short' });
  } catch {
    // Don't present a browser-local time under a missing or invalid zone.
    return '';
  }
}

const frequency: Record<string, string> = { daily: 'Every day', weekdays: 'Weekdays', weekly: 'Every week', monthly: 'Every month', once: 'Once' };
const weekdays = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];

export function scheduleText(task: Task): string {
  if (task.frequency === 'hourly') return tr('On the hour');
  const day = task.frequency === 'weekly'
    ? tr(weekdays[task.weekday] ?? '')
    : task.frequency === 'monthly'
      ? tr('Day {0}', [task.monthDay ?? 1])
      : '';
  return [tr(frequency[task.frequency] ?? task.frequency), day, task.at].filter(Boolean).join(' · ');
}

export function permissionLabel(mode: Task['mode']): string {
  if (mode === 'manual') return tr('Stop before changes');
  if (mode === 'bypass') return tr('Allow automatic changes');
  return tr('Read only');
}
