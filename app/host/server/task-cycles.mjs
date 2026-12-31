/**
 * Cleanroom MIT helpers for multi-bot task cycles, per-task model selection,
 * missed-run catch-up, and alert modes.
 */

export const ALERT_MODES = Object.freeze(['none', 'toast', 'os', 'banner']);
export const HANDOFF_KEYS = Object.freeze(['lastLine', 'files', 'memory']);
export const DEFAULT_MAX_HOPS = 6;
export const MAX_HOPS_CAP = 12;

/**
 * Validate optional task-cycle fields while omitting absent/default keys so
 * legacy tasks keep identical shapes for strict equality and replay checks.
 */
export function validateTaskCycleFields(input = {}) {
  const out = {};

  if (input.modelProfileId !== undefined && input.modelProfileId !== null && input.modelProfileId !== '') {
    if (typeof input.modelProfileId !== 'string') {
      throw new Error('Choose a valid model profile.');
    }
    const val = input.modelProfileId.trim();
    if (!val || val.length > 160 || /[\\/\r\n]/.test(val)) {
      throw new Error('Choose a valid model profile.');
    }
    out.modelProfileId = val;
  }

  if (input.nextTaskId !== undefined && input.nextTaskId !== null && input.nextTaskId !== '') {
    if (typeof input.nextTaskId !== 'string') {
      throw new Error('Choose a valid next task.');
    }
    const val = input.nextTaskId.trim();
    if (!val || val.length > 128) {
      throw new Error('Choose a valid next task.');
    }
    out.nextTaskId = val;
  }

  if (input.maxHops !== undefined && input.maxHops !== null) {
    const n = Number(input.maxHops);
    if (!Number.isInteger(n) || n < 1 || n > MAX_HOPS_CAP) {
      throw new Error(`Max chain hops must be an integer between 1 and ${MAX_HOPS_CAP}.`);
    }
    out.maxHops = n;
  }

  if (input.handoffKeys !== undefined && input.handoffKeys !== null) {
    if (!Array.isArray(input.handoffKeys)) {
      throw new Error('Choose valid handoff fields.');
    }
    const unique = [];
    for (const raw of input.handoffKeys) {
      if (typeof raw !== 'string' || !HANDOFF_KEYS.includes(raw)) {
        throw new Error('Choose valid handoff fields.');
      }
      if (!unique.includes(raw)) unique.push(raw);
    }
    out.handoffKeys = unique;
  }

  if (input.catchUpMissed !== undefined && input.catchUpMissed !== null) {
    if (typeof input.catchUpMissed !== 'boolean') {
      throw new Error('Catch-up setting must be true or false.');
    }
    out.catchUpMissed = input.catchUpMissed;
  }

  if (input.alertMode !== undefined && input.alertMode !== null && input.alertMode !== '') {
    if (typeof input.alertMode !== 'string' || !ALERT_MODES.includes(input.alertMode)) {
      throw new Error('Choose a valid alert mode.');
    }
    out.alertMode = input.alertMode;
  }

  if (input.monthDay !== undefined && input.monthDay !== null) {
    const n = Number(input.monthDay);
    if (!Number.isInteger(n) || n < 1 || n > 28) {
      throw new Error('Day of month must be an integer between 1 and 28.');
    }
    out.monthDay = n;
  }

  return out;
}

/**
 * Validate a chain edge from `fromId` -> `nextTaskId`.
 * Direct self-loops (A -> A) are rejected. Multi-step rings (A -> B -> A) are
 * allowed because execution enforces visited-set + maxHops guards.
 */
export function validateChainEdge(records, fromId, nextTaskId) {
  if (!nextTaskId) {
    return { ok: true, cycleDetected: false, chainIds: [], hasBypassInChain: false };
  }
  if (fromId && nextTaskId === fromId) {
    throw new Error('A task cannot chain directly to itself.');
  }
  const byId = new Map(records.filter(r => r && !r.archived).map(r => [r.id, r]));
  const start = byId.get(nextTaskId);
  if (!start) {
    throw new Error('Next chained task was not found.');
  }

  const visited = new Set(fromId ? [fromId] : []);
  const chainIds = [];
  let cycleDetected = false;
  let hasBypassInChain = false;
  let cur = start;
  let steps = 0;

  while (cur && steps < MAX_HOPS_CAP + 2) {
    if (cur.mode === 'bypass') hasBypassInChain = true;
    if (visited.has(cur.id)) {
      cycleDetected = true;
      break;
    }
    visited.add(cur.id);
    chainIds.push(cur.id);
    cur = cur.nextTaskId ? byId.get(cur.nextTaskId) : null;
    steps++;
  }

  return { ok: true, cycleDetected, chainIds, hasBypassInChain };
}

/**
 * Prepend a bounded handoff context section from the preceding chained task.
 */
export function buildHandoffPrompt(basePrompt, handoff, keys = ['lastLine', 'files']) {
  if (!handoff || !Array.isArray(keys) || !keys.length) return basePrompt;
  const lines = [`[Previous task handoff: ${String(handoff.fromTitle ?? 'Previous task').slice(0, 120)}]`];
  let added = false;

  if (keys.includes('lastLine')) {
    const summary = typeof handoff.lastLine === 'string' && handoff.lastLine.trim()
      ? handoff.lastLine.trim()
      : String(handoff.output ?? '').trim().slice(0, 600);
    if (summary) {
      lines.push(`Summary: ${summary.slice(0, 600)}`);
      added = true;
    }
  }

  if (keys.includes('files') && Array.isArray(handoff.files) && handoff.files.length) {
    lines.push('Files:');
    for (const f of handoff.files.slice(0, 15)) {
      if (f?.name || f?.path) {
        lines.push(`- ${f.name ?? f.path} (${f.path ?? f.name})`);
      }
    }
    added = true;
  }

  if (keys.includes('memory') && typeof handoff.memoryNote === 'string' && handoff.memoryNote.trim()) {
    lines.push(`Memory note: ${handoff.memoryNote.trim().slice(0, 400)}`);
    added = true;
  }

  if (!added) return basePrompt;
  const block = lines.join('\n').slice(0, 2500);
  return `${block}\n\n${basePrompt}`;
}

/**
 * Return true if an enabled, non-archived task opted into missed-run catch-up
 * and its previous nextRunAt fell before `nowMs`.
 */
export function shouldCatchUpMissed(task, prevNextRunAt, nowMs = Date.now()) {
  if (!task || task.enabled !== true || task.archived || task.catchUpMissed !== true) return false;
  if (typeof prevNextRunAt !== 'string') return false;
  const ts = Date.parse(prevNextRunAt);
  return Number.isFinite(ts) && ts < nowMs;
}
