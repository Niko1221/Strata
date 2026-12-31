export interface Task {
  id?: string;
  createRequestId?: string;
  version?: number;
  title: string;
  prompt: string;
  frequency: string;
  at: string;
  weekday: number;
  timeZone: string;
  mode?: 'plan' | 'manual' | 'bypass';
  enabled: boolean;
  archived?: boolean;
  nextRunAt?: string;
  lastRunAt?: string;
  resultRunAt?: string | null;
  status?: string;
  output?: string;
  demo?: boolean;
  error?: string;
  attention?: string | null;
  modelLabel?: string | null;
  lastMode?: 'plan' | 'manual' | 'bypass' | null;
  /** The files the last run made or changed (name, full path). */
  files?: { name: string; path: string }[];
  /** Commands of the last run that still ran when it finished: they were ended with it. */
  stoppedCommands?: string[];
  /** When the last run ended, and one plain sentence of its answer (the board's card line). */
  finishedAt?: string | null;
  lastLine?: string | null;
  /** The person dismissed this run's card on the board. A new run clears it. */
  ackedAt?: string | null;
  /** Optional multi-bot cycle, per-task model, catch-up, and alert settings (P1). */
  modelProfileId?: string | null;
  nextTaskId?: string | null;
  maxHops?: number;
  handoffKeys?: ('lastLine' | 'files' | 'memory')[];
  catchUpMissed?: boolean;
  alertMode?: 'none' | 'toast' | 'os' | 'banner';
  monthDay?: number;
  missedRunAt?: string | null;
}

// The host checks both version and attempt. Mirror that check in the dialog
// so a refresh cannot silently authorize a newer task, prompt or run.
export function taskReviewCurrent(reviewed: Task, latest: Task | undefined) {
  return !!latest && !!reviewed.id && reviewed.id === latest.id &&
    !latest.archived && latest.status !== 'running' &&
    reviewed.version === latest.version && reviewed.lastRunAt === latest.lastRunAt &&
    reviewed.status === latest.status && reviewed.enabled === latest.enabled &&
    reviewed.mode === latest.mode && reviewed.prompt === latest.prompt &&
    reviewed.title === latest.title && reviewed.frequency === latest.frequency &&
    reviewed.at === latest.at && reviewed.weekday === latest.weekday && reviewed.timeZone === latest.timeZone &&
    (reviewed.modelProfileId ?? null) === (latest.modelProfileId ?? null) &&
    (reviewed.nextTaskId ?? null) === (latest.nextTaskId ?? null) &&
    !!reviewed.catchUpMissed === !!latest.catchUpMissed &&
    (reviewed.alertMode ?? 'toast') === (latest.alertMode ?? 'toast');
}

/** An edit may survive a run. A decision about a specific attempt must not apply to a later one. */
export function taskPath(task: Task, action: 'edit' | 'run' | 'stop' | 'update') {
  const suffix = action === 'run' || action === 'stop' ? '/' + action : '';
  const query = new URLSearchParams({ version: String(task.version ?? 0) });
  if (action !== 'edit') query.set('attempt', task.lastRunAt ?? '');
  return '/api/tasks/' + encodeURIComponent(task.id!) + suffix + '?' + query;
}

export const blankTask = (): Task => ({
  title: '', prompt: '', frequency: 'daily', at: '09:00', weekday: 1,
  timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone, mode: 'plan', enabled: false,
});

export const taskFrequencies = ['hourly', 'daily', 'weekdays', 'weekly'] as const;
export const taskExtendedFrequencies = ['hourly', 'daily', 'weekdays', 'weekly', 'monthly', 'once'] as const;
export const taskTitleLimit = 120;
export const taskPromptLimit = 12000;
export const validTaskTime = (at: string) => /^([01]\d|2[0-3]):[0-5]\d$/.test(at);
export type TaskFields = Required<Pick<Task, 'title' | 'prompt' | 'frequency' | 'at' | 'weekday' | 'timeZone' | 'mode' | 'enabled'>> &
  Pick<Task, 'modelProfileId' | 'nextTaskId' | 'maxHops' | 'handoffKeys' | 'catchUpMissed' | 'alertMode' | 'monthDay'>;

/** One ID per editor, including on LAN pages where crypto.randomUUID is unavailable. */
export function newTaskRequestId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('');
}

export function matchesTaskFields(saved: Task, fields: TaskFields) {
  if (typeof saved?.id !== 'string' || !saved.id) return false;
  return (Object.keys(fields) as (keyof TaskFields)[]).every(key => {
    const a = saved[key];
    const b = fields[key];
    if (b === null && (a === undefined || a === null || a === '')) return true;
    if (Array.isArray(b)) {
      return Array.isArray(a) && a.length === b.length && a.every((v, i) => v === b[i]);
    }
    return a === b;
  });
}

export function confirmedCreation(tasks: Task[], requestId: string, fields: TaskFields) {
  return tasks.find(saved => saved?.createRequestId === requestId && !saved.archived && matchesTaskFields(saved, fields));
}

/** Only send editable fields back. In particular a save must never dismiss a newer run. */
export function taskFields(task: Task): TaskFields {
  const { title, prompt, frequency, at, weekday, timeZone } = task;
  const fields: TaskFields = {
    title, prompt, frequency, at, weekday, timeZone,
    mode: task.id ? task.mode ?? 'plan' : 'plan',
    enabled: !!task.id && task.enabled,
  };
  if (task.modelProfileId != null && task.modelProfileId !== '') fields.modelProfileId = task.modelProfileId;
  if (task.nextTaskId != null && task.nextTaskId !== '') fields.nextTaskId = task.nextTaskId;
  if (task.maxHops !== undefined) fields.maxHops = task.maxHops;
  if (task.handoffKeys !== undefined) fields.handoffKeys = [...task.handoffKeys];
  if (task.catchUpMissed !== undefined) fields.catchUpMissed = task.catchUpMissed;
  if (task.alertMode !== undefined) fields.alertMode = task.alertMode;
  if (task.monthDay !== undefined) fields.monthDay = task.monthDay;
  return fields;
}

export type TaskSuggestion = Pick<TaskFields, 'title' | 'prompt' | 'frequency' | 'at' | 'weekday'>;

/** Even a valid host task can contain permissions, activation, IDs and other fields a model must never set. */
export function taskSuggestion(value: unknown): TaskSuggestion | null {
  if (!value || typeof value !== 'object') return null;
  const { title, prompt, frequency, at, weekday } = value as Partial<TaskSuggestion>;
  if (typeof title !== 'string' || !title.trim() || title.length > taskTitleLimit ||
      typeof prompt !== 'string' || !prompt.trim() || prompt.length > taskPromptLimit ||
      !taskFrequencies.some(f => f === frequency) || !frequency ||
      typeof at !== 'string' || !validTaskTime(at) ||
      typeof weekday !== 'number' || !Number.isInteger(weekday) || weekday < 0 || weekday > 6) return null;
  return { title: title.trim(), prompt: prompt.trim(), frequency, at, weekday };
}

export function needsTaskAccessReview(before: TaskFields, after: TaskFields): boolean {
  if (after.mode !== 'bypass') return false;
  return before.mode !== 'bypass' || before.prompt.trim() !== after.prompt.trim() ||
    (after.enabled && (!before.enabled || before.frequency !== after.frequency ||
      before.at !== after.at || before.weekday !== after.weekday));
}
