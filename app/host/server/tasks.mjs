/**
 * Small host-owned schedules. No catch-up bursts. A task runs as the agent (a Harness session of its own) under the mode it was
 * given when it was created: `plan` (looks, changes nothing), `manual` (asks first: nobody is there to answer, so it stops at the
 * first thing that needs a yes and says what that was) or `bypass` (full access). The default is `plan`.
 */
import { randomUUID } from 'node:crypto';
import { lastLine } from './task-report.mjs';
import {
  DEFAULT_MAX_HOPS,
  buildHandoffPrompt,
  shouldCatchUpMissed,
  validateChainEdge,
  validateTaskCycleFields,
} from './task-cycles.mjs';
import { awakeTimeout } from './util.mjs';
const frequencies = ['hourly', 'daily', 'weekdays', 'weekly', 'monthly', 'once'];
export const TASK_MODES = ['plan', 'manual', 'bypass'];
/** The time one run has in all. strata-hold.mjs offers a task no longer wait than fits into it. */
export const TASK_LIMIT_MS = 15 * 60_000;
export function validateTask(input) {
  const title = typeof input.title === 'string' ? input.title.trim() : '';
  const prompt = typeof input.prompt === 'string' ? input.prompt.trim() : '';
  if (!title || title.length > 120) throw new Error('Use a task name of 1–120 characters.');
  if (!prompt || prompt.length > 12000) throw new Error('Use instructions of 1–12,000 characters.');
  if (!frequencies.includes(input.frequency)) throw new Error('Choose a supported schedule.');
  if (typeof input.at !== 'string' || !/^([01]\d|2[0-3]):[0-5]\d$/.test(input.at)) throw new Error('Choose a valid time.');
  const weekday = typeof input.weekday === 'string' && /^[0-6]$/.test(input.weekday) ? Number(input.weekday) : input.weekday ?? 1;
  if (!Number.isInteger(weekday) || weekday < 0 || weekday > 6) throw new Error('Choose a weekday.');
  const timeZone = input.timeZone ?? 'UTC';
  if (typeof timeZone !== 'string') throw new Error('Choose a valid time zone.');
  new Intl.DateTimeFormat('en', { timeZone }).format();
  const mode = input.mode ?? 'plan';
  if (!TASK_MODES.includes(mode)) throw new Error('Choose what this task may do.');
  const cycleFields = validateTaskCycleFields(input);
  return { title, prompt, frequency: input.frequency, at: input.at, weekday, timeZone, mode, enabled: input.enabled === true, ...cycleFields };
}
export function nextRun(task, after = Date.now()) {
  const format = new Intl.DateTimeFormat('en-GB', { timeZone: task.timeZone, year: 'numeric', month: '2-digit', day: '2-digit', weekday: 'short', hour: '2-digit', minute: '2-digit', hourCycle: 'h23' });
  const parts = time => Object.fromEntries(format.formatToParts(time).map(v => [v.type, v.value]));
  const date = p => `${p.year}-${p.month}-${p.day}`;
  const clock = p => `${p.hour}:${p.minute}`;
  const previous = parts(after);
  // If the host restarts during a repeated hour, today's first scheduled
  // attempt may be in the past even though the wall clock says otherwise.
  const last = Date.parse(task.lastRunAt);
  const earlier = last <= after ? parts(last) : null;
  const pastToday = clock(previous) >= task.at || (earlier && date(earlier) === date(previous) && clock(earlier) >= task.at);
  if (task.frequency === 'once') {
    if (task.lastRunAt && Number.isFinite(Date.parse(task.lastRunAt))) return null;
    const start = Math.floor(after / 60000) * 60000 + 60000;
    const minute = task.at.slice(3);
    for (let time = start; time < start + 3 * 86400000; time += 60000) {
      const p = parts(time);
      if (p.minute !== minute) continue;
      if (clock(p) === task.at) return new Date(time).toISOString();
      if (parts(time + 3600000).minute === minute) time += 59 * 60000;
    }
    throw new Error('Could not calculate the next run.');
  }
  const days = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'];
  // Search real minutes, so DST gaps are skipped and offsets remain correct.
  // A weekly time in a spring-forward gap may be nearly two weeks away.
  const start = Math.floor(after / 60000) * 60000 + 60000;
  const minute = task.frequency === 'hourly' ? '00' : task.at.slice(3);
  const horizonDays = task.frequency === 'monthly' ? 35 : 15;
  const targetDay = task.frequency === 'monthly' ? (task.monthDay ?? 1) : null;
  for (let time = start; time < start + horizonDays * 86400000; time += 60000) {
    const p = parts(time);
    if (p.minute !== minute) continue;
    const past = pastToday && date(p) === date(previous);
    const day = task.frequency === 'weekly' ? p.weekday === days[task.weekday]
      : task.frequency === 'monthly' ? Number(p.day) === targetDay
      : task.frequency !== 'weekdays' || !['Sat','Sun'].includes(p.weekday);
    if (task.frequency === 'hourly' || (!past && day && clock(p) === task.at)) return new Date(time).toISOString();
    // Skip the intervening minutes unless a fractional-hour transition
    // changes where the next candidate falls (e.g. Australia/Lord_Howe).
    if (parts(time + 3600000).minute === minute) time += 59 * 60000;
  }
  throw new Error('Could not calculate the next run.');
}
function emptyResult() {
  return {
    resultRunAt: null, finishedAt: null, output: '', demo: false, error: null, attention: null,
    lastLine: null, files: [], modelLabel: null, lastMode: null, ackedAt: null, stoppedCommands: [],
  };
}

function recordEvidence(task, result) {
  if (!result) return;
  task.resultRunAt = task.lastRunAt;
  task.files = Array.isArray(result.files) ? result.files.slice(0, 30) : [];
  task.stoppedCommands = Array.isArray(result.stoppedCommands) ? result.stoppedCommands.slice(0, 10).map(String) : [];
  // Only keep the runner's display name, never a path, URL or the current sidebar model.
  const model = typeof result.modelLabel === 'string' ? result.modelLabel.trim() : '';
  task.modelLabel = model && !/[\\/\r\n]/.test(model) ? model.slice(0, 160) : null;
  if (TASK_MODES.includes(result.mode)) task.lastMode = result.mode;
}

/** What the pages are told when a run has ended. */
const notice = (t, chainHop = 0) => ({
  id: t.id, title: t.title, status: t.status, attention: t.attention, error: t.error, stoppedCommands: t.stoppedCommands,
  ...(t.alertMode ? { alertMode: t.alertMode } : {}),
  ...(chainHop > 0 ? { chainHop } : {}),
});

const fieldEqual = (a, b) => (Array.isArray(a) || Array.isArray(b))
  ? JSON.stringify(a) === JSON.stringify(b)
  : a === b;

export function createTaskService({ read, write, run, notify = () => {}, now = Date.now, timeoutMs = TASK_LIMIT_MS, onSelectModel = null, onRecordMemory = null }) {
  const bootNow = now();
  let records = read().map(t => {
    const base = {
      ...t,
      // A restart gives us no finish time. A legacy running record may still
      // contain the preceding attempt's answer.
      ...(t.status === 'running' ? { ...emptyResult(), status: 'interrupted', lastMode: t.lastMode ?? null } : {}),
    };
    if (shouldCatchUpMissed(base, t.nextRunAt, bootNow)) {
      return { ...base, missedRunAt: t.nextRunAt, nextRunAt: new Date(bootNow).toISOString() };
    }
    return { ...base, nextRunAt: base.enabled && !base.archived ? nextRun(base, bootNow) : null };
  });
  const controllers = new Map();
  const save = () => write(records);
  if (records.length) save();
  const list = () => records;
  function find(id) { const t = records.find(t => t.id === id); if (!t) throw new Error('Task not found.'); return t; }
  function put(input, id) {
    const old = id ? find(id) : null;
    if (old?.status === 'running') throw new Error('Stop the current run before editing.');
    const fields = validateTask({ ...old, ...input });
    if (fields.nextTaskId) validateChainEdge(records, id ?? null, fields.nextTaskId);
    // Keep the creation receipt on the task itself so a lost response can be
    // retried after a host restart. A replay must never edit a newer schedule.
    const requestId = old ? undefined : input.createRequestId;
    if (requestId !== undefined) {
      if (typeof requestId !== 'string' || !/^[0-9a-f]{32}$/.test(requestId)) throw new Error('Invalid task request ID.');
      const saved = records.find(t => t.createRequestId === requestId);
      if (saved) {
        if (saved.archived !== (input.archived ?? false) || Object.keys(fields).some(key => !fieldEqual(saved[key], fields[key]))) {
          throw Object.assign(new Error('This task changed. Check the latest details and try again.'), { code: 'task-changed' });
        }
        return saved;
      }
    }
    const task = { ...old, ...fields, id: old?.id ?? randomUUID(), createdAt: old?.createdAt ?? new Date(now()).toISOString(), status: old?.status ?? 'idle', archived: input.archived ?? old?.archived ?? false };
    if (input.modelProfileId === null || input.modelProfileId === '') delete task.modelProfileId;
    if (input.nextTaskId === null || input.nextTaskId === '') delete task.nextTaskId;
    if (requestId) task.createRequestId = requestId;
    // A user may still be reviewing an older prompt and permission in another window.
    task.version = (old?.version ?? 0) + 1;
    // "I have seen this": the board hides a finished or failed run the person dismissed. It is only a mark; the result stays in the task.
    if ('ackedAt' in input) task.ackedAt = input.ackedAt ? String(input.ackedAt) : null;
    task.nextRunAt = task.enabled && !task.archived ? nextRun(task, now()) : null;
    const next = old ? records.map(t => t.id === id ? task : t) : [...records, task];
    write(next);
    records = next;
    return task;
  }
  async function execute(id, chainCtx = null) {
    const t = find(id); if (t.status === 'running') return;
    if (t.archived) throw new Error('Restore this task first.');
    const hop = chainCtx?.hop ?? 0;
    const visited = new Set(chainCtx?.visited ?? []);
    const rootTaskId = chainCtx?.rootTaskId ?? id;
    const awaitChain = Boolean(chainCtx?.awaitChain);
    const started = now();
    Object.assign(t, emptyResult(), {
      status: 'running', lastRunAt: new Date(started).toISOString(), lastMode: t.mode ?? 'plan',
      nextRunAt: t.enabled ? nextRun(t, started) : null,
    });
    delete t.missedRunAt;
    const controller = new AbortController();
    controllers.set(id, controller);
    save();
    const endTimeout = awakeTimeout(() => controller.abort('timeout'), timeoutMs);
    let chainNext = null;
    try {
      if (t.modelProfileId && typeof onSelectModel === 'function') {
        await onSelectModel(t.modelProfileId, t, controller.signal);
        controller.signal.throwIfAborted();
      }
      const taskForRun = chainCtx?.handoff
        ? { ...t, prompt: buildHandoffPrompt(t.prompt, chainCtx.handoff, t.handoffKeys ?? ['lastLine', 'files']), handoff: chainCtx.handoff }
        : t;
      const result = await run(taskForRun, controller.signal);
      recordEvidence(t, result);
      controller.signal.throwIfAborted();
      t.output = result.text.slice(0, 100000);
      t.demo = !!result.demo;
      t.attention = result.attention ?? null;
      t.lastLine = lastLine(t.output);
      t.status = 'done';
    } catch (e) {
      recordEvidence(t, e?.taskEvidence);
      const kept = String(e?.taskEvidence?.text ?? '').trim();
      if (kept) { t.output = kept.slice(0, 100000); t.lastLine = lastLine(t.output); }
      if (controller.signal.reason === 'timeout') {
        t.status = 'error';
        t.error = 'The task reached its time limit.';
      } else if (controller.signal.reason === 'closed') {
        t.status = 'interrupted';
        t.error = 'Strata closed before the run finished.';
      } else if (controller.signal.aborted) {
        t.status = 'cancelled';
        t.error = 'Run stopped.';
      } else {
        t.status = e?.code === 'INTERRUPTED' ? 'interrupted' : 'error';
        t.error = String(e?.message ?? e);
      }
    } finally {
      t.finishedAt = new Date(now()).toISOString();
      endTimeout();
      controllers.delete(id);
      save();
      try { notify(notice(t, hop)); } catch { /* a notification is a courtesy */ }
      if (t.status === 'done') {
        if (typeof onRecordMemory === 'function' && Array.isArray(t.handoffKeys) && t.handoffKeys.includes('memory')) {
          Promise.resolve(onRecordMemory(t)).catch(() => {});
        }
        if (t.nextTaskId) {
          const nextTask = records.find(r => r.id === t.nextTaskId && !r.archived);
          const maxHops = t.maxHops ?? DEFAULT_MAX_HOPS;
          if (nextTask && nextTask.status !== 'running' && hop + 1 < maxHops && !visited.has(nextTask.id)) {
            visited.add(t.id);
            chainNext = execute(nextTask.id, {
              hop: hop + 1,
              visited,
              rootTaskId,
              awaitChain,
              handoff: {
                fromTaskId: t.id,
                fromTitle: t.title,
                lastLine: t.lastLine,
                output: t.output,
                files: t.files,
              },
            });
            if (!awaitChain) void chainNext.catch(() => {});
          }
        }
      }
    }
    if (awaitChain && chainNext) await chainNext;
  }
  function remove(id) {
    const old = find(id);
    if (old.status === 'running') throw new Error('Stop the current run before editing.');
    records = records.filter(t => t.id !== id);
    save();
    return { removed: id };
  }
  /** One scheduled run at a time: tasks that are due together share one engine and would run each other into their time limit. */
  function tick() {
    if (controllers.size) return;
    const due = records.filter(t => t.enabled && !t.archived && t.status !== 'running' && t.nextRunAt && Date.parse(t.nextRunAt) <= now());
    due.sort((a, b) => Date.parse(a.nextRunAt) - Date.parse(b.nextRunAt));
    if (due[0]) void execute(due[0].id);
  }
  return { list, put, remove, execute, tick, stop: id => controllers.get(id)?.abort(), close: () => controllers.forEach(c => c.abort('closed')) };
}
