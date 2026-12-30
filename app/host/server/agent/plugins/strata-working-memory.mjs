import { randomUUID } from 'node:crypto';
import { existsSync, readFileSync, statSync, realpathSync } from 'node:fs';
import { isAbsolute, relative } from 'node:path';
import { parseArguments } from '../events.mjs';
import { APP_PROMPT } from '../tool-fix.mjs';

export const name = 'strata-working-memory';
export const inject = ['jobs'];

const HISTORY_EVENTS = 2048;
const MAX_BRIEF_BYTES = 3000;
const HEAD = 'Strata working state from this chat (historical evidence). Use it if the current request continues this work. Follow the current user request first.';
const FILE_TOOLS = new Set(['read', 'edit', 'write']);
const WORK_TOOLS = new Set([...FILE_TOOLS, 'bash', 'pwsh', 'job_output', 'job_kill']);

const clip = (text, limit) => typeof text === 'string' ? text.slice(0, limit).replace(/\s+/g, ' ').trim() : '';
const at = time => Number.isFinite(time) && Math.abs(time) <= 8.64e15 ? new Date(time).toISOString() : '';
const human = message => message?.source?.kind === 'user' && typeof message.source.rpcId === 'string' && !APP_PROMPT.test(message.source.rpcId);

function pathKey(path) {
  const key = path.replaceAll('\\', '/');
  return process.platform === 'win32' ? key.toLowerCase() : key;
}

/** File names for the model, as many as fit in `room` characters, and how many more there are; inside `cwd` without that folder. */
export function shortNames(paths, cwd, room = 400) {
  // A folder can have two names (C:\Users\ADMINI~1, a link): then the real ones are compared.
  const real = p => { try { return realpathSync.native(p); } catch { return p; } }, inside = (from, path) => { const short = relative(from, path); return short && !short.startsWith('..') && !isAbsolute(short) ? short : null; }; let top;
  const near = path => (cwd ? inside(cwd, path) ?? inside(top ??= real(cwd), real(path)) ?? path : path);
  const names = paths.filter(path => !/[\r\n<>]/.test(path)).map(near).filter(name => (room -= name.length + 2) >= 0), left = paths.length - names.length;
  return names.join(', ') + (!left ? '' : names.length ? ` and ${left} more` : `${left} file${left > 1 ? 's' : ''} whose name does not fit here`);
}

/** What this chat does not show by itself: news about files and commands, open tasks, a turn that broke off. Facts only: the order to read every touched
 * file again made the model do so when nothing had changed. The requests and the ended calls stand in the chat, or behind a summary in its notes
 * (carriedFacts, task-continuity.mjs). Never raw command lines, file contents, reasoning or a tool's output.
 * `externalChanges`: the changes not told yet. `unchanged`: the names of the files that were looked at and are as the chat saw them. Only these: a file
 * that a command showed, or that was read long ago, may have changed. */
export function workingBrief(log, jobs = [], externalChanges = [], unchanged = '', cwd = '') {
  if (!Array.isArray(log)) return '';
  const checklist = log.findLast(e => e.type === 'todo/write'), ended = log.findLast(e => e.type === 'turn/end');
  const items = Array.isArray(checklist?.data?.todos) ? checklist.data.todos : [];
  const openTasks = [...items.filter(item => item?.status === 'in_progress'), ...items.filter(item => item?.status === 'pending')].slice(0, 4);
  const calls = new Map();
  for (const { type, data = {}, time } of log.slice(-HISTORY_EVENTS)) {
    if (type === 'tool/result') calls.delete(data.message?.toolCallId);
    if (type !== 'tool/call' || !WORK_TOOLS.has(data.name) || typeof data.callId !== 'string') continue;
    const args = parseArguments(data.arguments);
    calls.set(data.callId, { tool: data.name, target: clip(FILE_TOOLS.has(data.name) ? args.file_path ?? args.path : args.job_id ?? args.description, 200), at: at(time) });
  }
  const rows = [];
  const fits = (row, limit = MAX_BRIEF_BYTES) => Buffer.byteLength([HEAD, ...rows, row].join('\n'), 'utf8') <= limit;
  const add = (label, value, limit) => {
    const row = label + ' ' + JSON.stringify(value);
    return fits(row, limit) && rows.push(row) > 0;
  };
  // A change is told once: what gets no row of its own is named or counted in the line behind them, which keeps 400 bytes.
  const rest = externalChanges.filter(({ read, ...change }, i) => i > 3 || !add(change.by ? 'File changed since you last read it' : 'External file change on disk', change, MAX_BRIEF_BYTES - 400));
  if (rest.length) [400, 200, 80, 0].some(room => add('More files changed on disk', shortNames(rest.map(change => change.path), cwd, room)));
  for (const item of openTasks) add('Open task', { text: clip(item.content, 160), status: item.status });
  for (const job of jobs.slice(-3)) {
    add('Active job in this session', { id: clip(job.id, 64), label: clip(job.label, 120), status: job.status, at: at(job.startedAt) });
  }
  for (const call of [...calls.values()].slice(-3)) add('Tool call without a recorded result (look whether it took effect before you repeat it)', call);
  if (!rows.length) return '';
  const same = `Not changed since you last read or wrote them: ${unchanged}. What you saw of them still holds.`;
  if (unchanged && fits(same)) rows.unshift(same);
  if (ended?.data?.reason?.kind) add('Last recorded turn', { status: clip(ended.data.reason.kind, 32), at: at(ended.time) });
  return [HEAD, ...rows].join('\n');
}

const XML_READ_BLOCK = /<path>([^<\r\n]+)<\/path>\s*<type>file<\/type>\s*<content>\r?\n([\s\S]*?)<\/content>/u;

export function extractObservedFile(data) {
  if (typeof data?.meta?.path === 'string' && isAbsolute(data.meta.path)) {
    // A read with an offset starts further down: each line keeps its own number.
    const rawLines = Array.isArray(data.meta.lines) && data.meta.lines.every(l => typeof (l?.text ?? l) === 'string')
      ? data.meta.lines.map((l, i) => [Number.isSafeInteger(l.number) ? l.number : i + 1, l.text ?? l]) : null;
    return { path: data.meta.path, lines: rawLines };
  }
  const content = data?.message?.content;
  if (Array.isArray(content)) {
    for (const part of content) {
      if (part?.type !== 'text' || typeof part.text !== 'string') continue;
      const m = XML_READ_BLOCK.exec(part.text);
      if (m && isAbsolute(m[1])) {
        const numbered = [];
        for (const rawLine of m[2].split(/\r?\n/)) {
          const lm = /^(\d+):\s?(.*)$/.exec(rawLine);
          if (lm) numbered.push([Number(lm[1]), lm[2]]);
        }
        return { path: m[1], lines: numbered.length ? numbered : null };
      }
    }
  }
  return null;
}

const CUT = /\.\.\. \(line truncated to \d+ chars\)$/;   // how the read tool ends a line that is too long
/** Detect files read/written earlier in this session that changed externally between turns (`read`: when the chat last saw the file).
 * The files that are certainly the same go into `same`, the newest last. */
export function detectExternalChanges(log, same = []) {
  if (!Array.isArray(log)) return [];
  const seen = new Map();
  let shell = 0;   // the end of the agent's newest own command
  const commands = new Set();
  for (const event of log.slice(-HISTORY_EVENTS)) {
    if (event.type === 'tool/call' && ['bash', 'pwsh'].includes(event.data?.name)) commands.add(event.data.callId);
    if (event.type !== 'tool/result' || event.surfaceOp?.op === 'replace') continue;   // shortened later: not a new read
    if (commands.has(event.data?.message?.toolCallId)) shell = event.time;
    const data = event.data ?? {};
    if (data.message?.isError === true || !Number.isFinite(event.time)) continue;
    const observed = extractObservedFile(data);
    if (!observed) continue;
    seen.delete(pathKey(observed.path)); seen.set(pathKey(observed.path), { path: observed.path, time: event.time, lines: observed.lines });
  }
  const changes = [];
  for (const entry of seen.values()) {
    try {
      if (!existsSync(entry.path)) {
        changes.push({ path: entry.path, status: 'deleted', read: entry.time, ...(shell > entry.time ? { by: 'maybe your own command' } : {}) });
        continue;
      }
      const st = statSync(entry.path);
      const newer = st.mtimeMs > entry.time + 50, moved = st.ctimeMs > entry.time + 50;   // put back from a backup, a file has its old time but not its old ctime
      if (!st.isFile()) continue;
      if (!newer && !moved) { same.push(entry.path); continue; }
      let diff = '';
      const compared = st.size <= 65536 && entry.lines?.length;
      if (compared) {
        const nowLines = readFileSync(entry.path, 'utf8').replace(/^\uFEFF/, '').split(/\r?\n/);   // the read tool does not show the mark
        const diffs = [];
        for (const [number, text] of entry.lines) {
          if (diffs.length >= 6) break;
          const now = nowLines[number - 1], shown = text.replace(CUT, '');
          if (shown === text ? text !== now : !now?.startsWith(shown)) diffs.push(`L${number}: ${clip(now ?? '(removed)', 90)}`);
        }
        diff = diffs.join(' | ');
      }
      if (!newer && !diff) { if (compared) same.push(entry.path); continue; }   // touched, perhaps only renamed: without its lines nothing is certain
      const when = newer ? st.mtimeMs : st.ctimeMs;
      changes.push({ path: entry.path, status: 'modified', read: entry.time, mtime: at(when), ...(when <= shell + 50 ? { by: 'maybe your own command' } : {}), ...(diff ? { summary: clip(diff, 360) } : {}) });
    } catch { /* ignore unreadable paths */ }
  }
  return changes;
}

export function apply(ctx) {
  const reported = new WeakMap();   // session -> the changes already told
  ctx.on('agent/pre-step', async ({ agent, step, signal }, next) => {
    const decision = await next();
    // Only attach memory to a turn the user is already starting, or to a goal round: after a Pause it would call finished what the person changed
    // meanwhile. A memory note never wakes the agent or starts a new model request at the end of a turn.
    if (decision.kind !== 'enter' || signal.aborted || step !== 1) return decision;
    const round = !decision.messages.some(human);
    if (round && !decision.messages.some(m => m.source?.kind === 'goal')) return decision;
    const session = agent.session;
    // A fork or helper may inherit another session's log. Recalling it here
    // would promote the parent's work to evidence for the child's task.
    if (session.header?.parentSession || session.header?.origin === 'subagent') return decision;
    const jobs = ctx.jobs.list(session.id).filter(job => job.owner === session.id && ['running', 'stopping'].includes(job.status));
    const told = reported.get(session) ?? new Set(), keyOf = c => c.path + '|' + (c.mtime ?? c.status), seenOf = c => [c.path, c.status, c.read].join('|');
    // A round hears only what somebody else changed. A server or watcher of the goal writes all the time: such a file is told once until it is read again.
    const again = c => told.has(seenOf(c)) && (jobs.length > 0 || /\.log$/i.test(c.path));
    const same = [], external = detectExternalChanges(session.log, same).filter(c => !told.has(keyOf(c)) && !(round && (c.by || again(c)))), others = external.filter(c => !c.by);
    if (round && !external.length) return decision;
    for (const c of external) told.add(keyOf(c));
    for (const c of others) told.add(seenOf(c));
    reported.set(session, told);
    // What the chat still holds, or its summary, needs no copy: only news and a turn that broke off.
    const log = session.log;
    if (!external.length && !jobs.length && log.findLast(e => e.type === 'turn/end')?.data?.reason?.kind === 'completed') return decision;
    const cwd = session.header?.cwd, text = round ? workingBrief([], [], external, '', cwd) : workingBrief(log, jobs, external, shortNames(same.reverse(), cwd), cwd);
    if (!text) return decision;
    const brief = {
      id: randomUUID(),
      role: 'user',
      source: { kind: name, form: 'recall', ...(others.length ? { changed: others.map(c => c.path) } : {}) },   // changed: for GoalProof
      content: [{ type: 'text', text }],
    };
    return { ...decision, messages: [brief, ...decision.messages] };
  });
}
