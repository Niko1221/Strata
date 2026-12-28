import { inWords, sayLines, type AppLine } from './app-lines';
import type { Ask } from './ask';
import type { ChatMessage, Session, ToolCall } from './types';
import type { Task } from './tasks';
import { blockedReason, hasTaskResult, stoppedLine, taskAnswer, taskOutcome } from './task-outcome';

/** Activity is derived from host and chat facts. A waiting chat may have
 * several independent requests. It has no other card until they resolve. */

export type BoardColumn = 'running' | 'waiting' | 'attention' | 'done';

/** What a button on a card does. The component maps each one to a call; the order of `menu` is the order shown. */
export type BoardAction = 'stop-task' | 'run-again' | 'open-task' | 'open-chat' | 'stop-chat' | 'stop-loop' | 'review' | 'approve' | 'deny' | 'continue' | 'dismiss' | 'view-result';

/** Why a card needs the person. `kind` names the sentence; the component writes it in the person's language. */
export interface BoardReason {
  tone: 'bad' | 'warn' | 'ask' | 'plain';
  kind: 'task-failed' | 'task-stopped' | 'task-closed' | 'task-needs-yes' | 'chat-failed' | 'loop-failed' | 'goal-paused' | 'goal-missed' | 'ask';
  /** The original error text, for the failures a person can open under Details. */
  detail?: string;
  /** The approval question, for `ask`. */
  ask?: Ask;
  /** What the tool wants to do, when the host sent no question. */
  fallback?: string;
  params?: (string | number)[];
}

export interface BoardCard {
  /** Stable across refreshes: the source and its id. */
  key: string;
  column: BoardColumn;
  source: 'task' | 'chat' | 'loop';
  /** Task id for a task; chat id for a chat or a loop. */
  id: string;
  title: string;
  /** Milliseconds. What the time on the card is about, and the sort key (newest first). */
  at: number;
  timeKind: 'started' | 'waiting' | 'next' | 'stopped' | 'plain';
  /** For a loop that is running: when its next answer is due. */
  nextAt?: number;
  /** A loop's rhythm in milliseconds, for "Loop · every 10 min". */
  everyMs?: number;
  folder?: string;
  /** The muted part after the folder: "2 helpers working", "answer 3 of 6". */
  meta?: { text: string; params?: (string | number)[] };
  line?: string;
  reason?: BoardReason;
  /** Done cards: the chip beside the button. */
  chip?: { text: string; tone: 'good' | 'plain' };
  /** The source is actively working. */
  busy?: boolean;
  /** A loop of another window: only that window can stop it. An answer of it can be stopped from here, which ends the loop too. */
  elsewhere?: boolean;
  primary: BoardAction;
  menu: BoardAction[];
  /** A remembered question can be displayed but cannot authorize a decision. */
  request?: { tool: ToolCall; workspace?: string; relative?: string };
  approve?: BoardApproval;
}

export interface PendingCall { callId: string; tool?: string; at: number; approvalKey?: string }
export interface BoardPending { chatId: string; callIds: string[]; calls?: PendingCall[]; at?: number; folder?: string | null }
/** A chat whose goal bar asks for the person (server/agent/goal-chain.mjs, missed): a goal of its last list was not reached. */
export interface BoardGoal { chatId: string; at: number; said: AppLine[] }
export interface BoardApproval {
  messageId: string;
  toolId: string;
  folder: string;
  at: number;
  kind: 'read' | 'write';
  /** Only a fully specified file replacement can enter a review sheet. */
  content?: string;
}

export interface BoardInput {
  tasks: readonly Task[];
  sessions: readonly Session[];
  /** Chats with a turn going. */
  liveChats: readonly string[];
  /** Chats with a /loop going. */
  loopChats: readonly string[];
  /** Chats whose loop is going in any window, this one or another. */
  lockedLoops?: readonly string[];
  /** What the host holds, per chat. `null` while it is not known (not asked yet or unreachable): remembered questions are unverified. */
  pending: readonly BoardPending[] | null;
  /** What the goal bar says, whatever was said in the chat since. */
  goals?: readonly BoardGoal[] | null;
  activeSession: string | null;
  now: number;
  days?: number;
}

export interface BoardResult {
  columns: Record<BoardColumn, BoardCard[]>;
  /** Waiting for you plus Needs attention: the number the sidebar shows. */
  need: number;
  /** The next scheduled runs. */
  upcoming: { id: string; title: string; at: number }[];
  /** Task ids that have a problem the person has not dismissed (the sidebar's dot). */
  problemTasks: string[];
}

export const BOARD_DAYS = 7;
const DAY = 86_400_000;

const time = (iso?: string | null) => { const n = iso ? Date.parse(iso) : NaN; return Number.isFinite(n) ? n : 0; };

/** The last folder name of a path: how a chat's working folder is shown on a card. */
export function folderName(path?: string | null): string | undefined {
  const parts = String(path ?? '').split(/[\\/]+/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : undefined;
}

const normal = (p: string) => p.replace(/\\/g, '/').replace(/\/+$/, '');

/** The host runs file calls relative to its working folder. Reject incomplete
 * targets, traversal, ambiguous drive paths, command syntax and display controls.
 * This only describes the path. Enforcement remains the host's responsibility. */
export function relativeTarget(target?: string | null, folder?: string | null): string | undefined {
  if (!target || !folder || typeof target !== 'string' || typeof folder !== 'string') return;
  const root = normal(folder);
  const windows = /^[a-z]:\//i.test(root);
  if (!windows && (!root.startsWith('/') || target.includes('\\') || folder.includes('\\'))) return;
  if (/[\\/]$/.test(target) || /[\p{Cc}\p{Cf}*?"<>|…]/u.test(target + folder)) return;
  const path = normal(target);
  const absolute = /^([a-z]:)?\//i.test(path);
  const prefix = root + '/';
  if (absolute && !(windows ? path.toLowerCase().startsWith(prefix.toLowerCase()) : path.startsWith(prefix))) return;
  const relative = absolute ? path.slice(prefix.length) : path.replace(/^\.\//, '');
  if (!relative || relative.startsWith('~') || relative.includes(':')) return;
  const parts = [...root.replace(/^([a-z]:)?\//i, '').split('/'), ...relative.split('/')];
  if (parts.some(p => !p || p.trim() !== p || p === '.' || p === '..' || (windows && (p.endsWith('.') || /^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(p))))) return;
  return relative;
}

export function isInside(target: string | null | undefined, folder: string | null | undefined) {
  return !!relativeTarget(target, folder);
}

/** Scope alone also includes edits, search patterns and unrelated tools. Only
 * actual file arguments count. A tool preview can be clipped by the host. */
export function canApproveOnBoard(tool: ToolCall, folder?: string | null): boolean {
  const { args, target, scope, name } = tool;
  if (!args || typeof args !== 'object' || !isInside(target, folder)) return false;
  const paths = ['file_path', 'path', 'filePath'].filter(k => k in args);
  if (paths.length !== 1 || args[paths[0]] !== target) return false;
  const keys = [paths[0], 'description'];
  if (scope === 'read' && ['read', 'read_image', 'read_file'].includes(name)) {
    return Object.keys(args).every(k => [...keys, 'offset', 'limit'].includes(k));
  }
  return scope === 'write' && ['write', 'write_file'].includes(name)
    && Object.keys(args).every(k => [...keys, 'content'].includes(k))
    && typeof args.content === 'string' && !!args.content.trim()
    && !/[\u0000\u202A-\u202E\u2066-\u2069]|(?:…|\[truncated\])\s*$/i.test(args.content);
}

/** Match a fresh host read and the current chat against what was displayed.
 * Both approval and denial need the same check. */
export function sameRequest(shown: BoardCard, current?: BoardCard): boolean {
  const a = shown.approve, b = current?.approve;
  return !!a && !!b && shown.id === current.id && a.messageId === b.messageId && a.toolId === b.toolId
    && a.folder === b.folder && a.at === b.at && a.kind === b.kind && a.content === b.content
    && (shown.request?.tool === current.request?.tool || JSON.stringify(shown.request?.tool) === JSON.stringify(current.request?.tool));
}

/** One plain line from an answer: markdown off, first sentence (or two when the first is tiny), cut at 160 characters. */
export function plainLine(text: string | undefined | null, max = 160): string {
  const raw = String(text ?? '');
  if (!raw) return '';
  const cap = Math.max(max * 8, 1600);
  // Skip complete code fences up front via O(1) indexOf instead of running backtracking [\s\S]*? regexes over 50 KB+ streaming messages.
  let slice = '';
  let cursor = 0;
  while (cursor < raw.length && slice.length < cap) {
    const open = raw.indexOf('```', cursor);
    if (open < 0) {
      slice += raw.slice(cursor, cursor + (cap - slice.length));
      break;
    }
    if (open > cursor) {
      const take = Math.min(open - cursor, cap - slice.length);
      slice += raw.slice(cursor, cursor + take);
      if (slice.length >= cap) break;
    }
    const close = raw.indexOf('```', open + 3);
    if (close < 0) break; // unclosed fence at tail of streaming reply: ignore unclosed code body
    slice += ' ';
    cursor = close + 3;
  }
  let body = slice.replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/^\s*(#{1,6}|[-*+]|\d+[.)]|>)\s+/gm, '').replace(/[*_`~]/g, '');
  body = body.replace(/\s+/g, ' ').trim();
  if (!body) return '';
  const sentence = /^.*?[.!?](?=\s|$)/.exec(body)?.[0] ?? body;
  const two = /^.*?[.!?](?=\s|$)\s*.*?[.!?](?=\s|$)/.exec(body)?.[0] ?? body;
  const pick = sentence.length < 24 && body.length > sentence.length ? two : sentence;
  return pick.length > max ? `${pick.slice(0, max - 1).trimEnd()}…` : pick;
}

/** Fast O(N) badge count (Waiting for you + Needs attention) for the sidebar without running plainLine() or building BoardCard objects. */
export function boardNeedCount(input: Pick<BoardInput, 'tasks' | 'sessions' | 'liveChats' | 'loopChats' | 'pending' | 'goals' | 'now' | 'days'>): number {
  const { now } = input, window = (input.days ?? BOARD_DAYS) * DAY;
  const live = new Set(input.liveChats), loops = new Set(input.loopChats);
  let need = 0;
  for (const t of input.tasks) {
    if (t.archived || !t.id) continue;
    const ran = time(t.lastRunAt), fin = time(t.finishedAt) || ran;
    if (dismissed(t.ackedAt, fin)) continue;
    if (['error', 'stopped', 'interrupted', 'blocked'].includes(taskOutcome(t))) need++;
  }
  const pendingBy = new Map((input.pending ?? []).map(p => [p.chatId, p]));
  for (const s of input.sessions) {
    if (s.trashedAt || s.archived || s.showcase) continue;
    const held = pendingBy.get(s.id);
    if (held || input.pending === null) {
      const waiting = pendingTools(s, held);
      if (waiting.size) { need += waiting.size; continue; }
    }
    if ((loops.has(s.id) && s.loop) || live.has(s.id)) continue;
    if (s.loop && loopSpeaks(s)) {
      const l = s.loop;
      const why = l.state === 'running' ? 'closed' : l.endedWhy ?? 'closed';
      const when = l.endedAt ?? time(s.updatedAt);
      if (dismissed(s.ackedAt, when) || now - when > window) continue;
      if (why === 'failures') need++;
      continue;
    }
    if (missedGoal(s, input)) { need++; continue; }
    const when = time(s.updatedAt);
    const answer = lastAssistant(s);
    if (!when || now - when > window || dismissed(s.ackedAt, when) || !answer || answer.streaming) continue;
    if (answer.error || endOf(answer, input)) need++;
  }
  return need;
}

/** The goal of this chat that still asks for the person. A failed answer speaks first, and after Dismiss it is over. */
const missedGoal = (s: Session, { goals, now, days }: Pick<BoardInput, 'goals' | 'now' | 'days'>) => {
  const g = goals?.find(x => x.chatId === s.id);
  return g && now - g.at <= (days ?? BOARD_DAYS) * DAY && !dismissed(s.ackedAt, g.at) && !lastAssistant(s)?.error ? g : undefined;
};
/** How the goal behind an answer ended. For a goal that was not reached the goals of the host are asked (missedGoal); the answer counts only until they have come. */
const endOf = (answer: ChatMessage, { goals }: Pick<BoardInput, 'goals'>) => (answer.goalEnd === 'missed' && goals ? undefined : answer.goalEnd);
/** No answer was started after the loop ended. */
const loopSpeaks = (s: Session) => !(time(lastAssistant(s)?.at) > (s.loop?.endedAt ?? Infinity));

function lastAssistant(s: Session) {
  for (let i = (s.summary?.boardMessages ?? s.messages).length - 1; i >= 0; i--) { const m = (s.summary?.boardMessages ?? s.messages)[i]; if (m.role === 'assistant' && !(m as { local?: boolean }).local) return m; }
  return undefined;
}

/** Dismissed: the person dismissed it at or after the moment of the thing shown. */
const dismissed = (ackedAt: string | null | undefined, since: number) => !!ackedAt && time(ackedAt) >= since;

function pendingTools(session: Session, held?: BoardPending) {
  const found = new Map<string, { tool: ToolCall; messageId: string; duplicate: boolean }>();
  for (const message of session.summary?.boardMessages ?? session.messages) {
    for (const tool of message.tools ?? []) {
      if (tool.live && tool.state === 'proposed' && (!held || held.callIds.includes(tool.id))) {
        found.set(tool.id, { tool, messageId: message.id, duplicate: found.has(tool.id) });
      }
    }
  }
  return found;
}

export function waitingCards(s: Session, held?: BoardPending): BoardCard[] {
  const cards: BoardCard[] = [];
  if (s.trashedAt || s.archived || s.showcase) return cards;
  for (const { tool, messageId, duplicate } of pendingTools(s, held).values()) {
    const call = held?.calls?.find(c => c.callId === tool.id);
    const workspace = held?.folder ?? s.workspace;
    const relative = relativeTarget(tool.target, workspace);
    const write = tool.scope === 'write';
    let approve: BoardApproval | undefined;
    if (!duplicate && held?.folder && call && call.tool === tool.name && call.approvalKey && call.approvalKey === tool.approvalKey && Number.isFinite(call.at) && call.at > 0
      && messageId && tool.id && (!s.workspace || normal(s.workspace) === normal(held.folder))
      && canApproveOnBoard(tool, held.folder)) {
      approve = { messageId, toolId: tool.id, folder: held.folder, at: call.at, kind: write ? 'write' : 'read',
        ...(write ? { content: tool.args.content as string } : {}) };
    }
    cards.push({
      key: JSON.stringify([s.id, messageId, tool.id]), id: s.id, title: s.title,
      folder: folderName(workspace), source: 'chat', column: 'waiting',
      at: call?.at || held?.at || time(s.updatedAt), timeKind: 'waiting',
      reason: { tone: 'ask', kind: 'ask', ask: tool.ask, fallback: tool.effect || tool.preview || tool.name },
      request: { tool, workspace, relative },
      primary: approve ? write ? 'review' : 'approve' : 'open-chat',
      menu: approve ? ['deny', 'open-chat'] : [], approve,
    });
  }
  return cards;
}

export function boardCards(input: BoardInput): BoardResult {
  const { now } = input, window = (input.days ?? BOARD_DAYS) * DAY;
  const live = new Set(input.liveChats), loops = new Set(input.loopChats);
  const columns: Record<BoardColumn, BoardCard[]> = { running: [], waiting: [], attention: [], done: [] };
  const problemTasks: string[] = [];
  const upcoming: BoardResult['upcoming'] = [];

  /* ---- scheduled tasks ---- */
  for (const t of input.tasks) {
    if (t.archived || !t.id) continue;
    const base = { key: `task:${t.id}`, source: 'task' as const, id: t.id, title: t.title };
    const ran = time(t.lastRunAt), fin = time(t.finishedAt) || ran;
    const outcome = taskOutcome(t);
    const next = time(t.nextRunAt);
    // Never advance a stale date with a fixed offset. The host owns recurrence and DST.
    if (t.enabled && next >= now && outcome !== 'running') upcoming.push({ id: t.id, title: t.title, at: next });
    if (outcome === 'running') {
      columns.running.push({ ...base, column: 'running', at: ran, timeKind: 'started', busy: true, primary: 'stop-task', menu: ['open-task'] });
      continue;
    }
    if (dismissed(t.ackedAt, fin)) continue;
    if (outcome === 'error' || outcome === 'stopped' || outcome === 'interrupted') {
      problemTasks.push(t.id);
      const kind = outcome === 'error' ? 'task-failed' : outcome === 'stopped' ? 'task-stopped' : 'task-closed';
      columns.attention.push({ ...base, column: 'attention', at: fin, timeKind: 'plain',
        reason: { tone: outcome === 'stopped' ? 'plain' : 'bad', kind, detail: t.error },
        primary: 'run-again', menu: ['open-task', 'continue', 'dismiss'] });
    } else if (outcome === 'blocked') {
      problemTasks.push(t.id);
      columns.attention.push({ ...base, column: 'attention', at: fin, timeKind: 'plain',
        line: hasTaskResult(t) ? plainLine(t.lastLine || taskAnswer(t)) || undefined : undefined, reason: { tone: 'warn', kind: 'task-needs-yes', detail: blockedReason(t.attention) },
        primary: 'view-result', menu: ['open-task', 'continue', 'dismiss'] });
    } else if (outcome === 'done' && fin && now - fin <= window) {
      columns.done.push({ ...base, column: 'done', at: fin, timeKind: 'plain',
        line: stoppedLine(t) || (hasTaskResult(t) ? plainLine(t.lastLine || taskAnswer(t)) || undefined : undefined), chip: { text: 'Finished', tone: 'good' }, primary: 'view-result', menu: ['dismiss'] });
    }
  }

  /* ---- chats and loops ---- */
  const pendingBy = new Map((input.pending ?? []).map(p => [p.chatId, p]));
  for (const s of input.sessions) {
    if (s.trashedAt || s.archived || s.showcase) continue;
    const base = { id: s.id, title: s.title, folder: folderName(s.workspace) };
    const answer = lastAssistant(s);

    const held = pendingBy.get(s.id);
    if (held || input.pending === null) {
      const waiting = waitingCards(s, held);
      if (waiting.length) {
        columns.waiting.push(...waiting);
        continue;
      }
    }

    // Running: a loop that is going, or a turn that is.
    const elsewhere = !loops.has(s.id) && s.loop?.state === 'running' && !!input.lockedLoops?.includes(s.id);
    if ((loops.has(s.id) || elsewhere) && s.loop) {
      const l = s.loop;
      columns.running.push({ ...base, key: `loop:${s.id}`, source: 'loop', column: 'running', at: l.startedAt, timeKind: 'next', nextAt: live.has(s.id) ? undefined : l.nextAt, everyMs: l.everyMs, title: l.prompt || s.title,
        meta: { text: l.maxRuns ? 'answer {0} of {1}' : 'answer {0}', params: l.maxRuns ? [l.answers + 1, l.maxRuns] : [l.answers + 1] }, line: plainLine(l.lastText) || undefined, busy: live.has(s.id), ...(elsewhere ? { elsewhere, primary: 'open-chat' as const, menu: live.has(s.id) ? ['stop-chat' as const] : [] } : { primary: 'stop-loop' as const, menu: ['open-chat' as const] }) });
      continue;
    }
    if (live.has(s.id)) {
      const helpers = (s.agents ?? []).filter(a => a.status === 'working').length;
      const lastUser = [...(s.summary?.boardMessages ?? s.messages)].reverse().find(m => m.role === 'user');
      columns.running.push({ ...base, key: `chat:${s.id}`, source: 'chat', column: 'running', at: time(lastUser?.at) || time(s.updatedAt), timeKind: 'started', busy: true,
        ...(helpers ? { meta: { text: helpers === 1 ? '1 helper working' : '{0} helpers working', params: [helpers] } } : {}), line: plainLine(answer && inWords(answer).content) || undefined, primary: 'open-chat', menu: ['stop-chat'] });
      continue;
    }

    // A loop that ended (or that the window closed on) speaks for the whole chat.
    if (s.loop && loopSpeaks(s)) {
      const l = s.loop;
      const why = l.state === 'running' ? 'closed' : l.endedWhy ?? 'closed';
      const when = l.endedAt ?? time(s.updatedAt);
      if (dismissed(s.ackedAt, when) || now - when > window) continue;
      const common = { ...base, key: `loop:${s.id}`, source: 'loop' as const, at: when, timeKind: 'stopped' as const, everyMs: l.everyMs, title: l.prompt || s.title, line: plainLine(l.lastText) || undefined };
      if (why === 'failures') columns.attention.push({ ...common, column: 'attention', reason: { tone: 'bad', kind: 'loop-failed' }, primary: 'open-chat', menu: ['continue', 'dismiss'] });
      else columns.done.push({ ...common, column: 'done', chip: why === 'stopped' ? { text: 'Stopped by you', tone: 'plain' } : why === 'closed' ? { text: 'Stopped when Strata closed', tone: 'plain' } : { text: 'Ended on its own', tone: 'plain' }, primary: 'open-chat', menu: ['dismiss'] });
      continue;
    }

    const goal = missedGoal(s, input);
    if (goal) {
      columns.attention.push({ ...base, key: `chat:${s.id}`, source: 'chat', column: 'attention', at: goal.at, timeKind: 'plain', line: plainLine(sayLines(goal.said.map(l => l.text).join(' '), goal.said)) || undefined, reason: { tone: 'warn', kind: 'goal-missed' }, primary: 'open-chat', menu: ['dismiss'] });
      continue;
    }
    // Chats: only what has something to do, in the window.
    const when = time(s.updatedAt);
    if (!when || now - when > window || dismissed(s.ackedAt, when) || !answer || answer.streaming) continue;
    if (answer.error) {
      columns.attention.push({ ...base, key: `chat:${s.id}`, source: 'chat', column: 'attention', at: when, timeKind: 'plain', reason: { tone: 'bad', kind: 'chat-failed', detail: answer.error }, primary: 'open-chat', menu: ['continue', 'dismiss'] });
      continue;
    }
    if (endOf(answer, input)) {
      columns.attention.push({ ...base, key: `chat:${s.id}`, source: 'chat', column: 'attention', at: when, timeKind: 'plain', line: plainLine(inWords(answer).content) || undefined, reason: { tone: 'warn', kind: answer.goalEnd === 'missed' ? 'goal-missed' : 'goal-paused' }, primary: 'open-chat', menu: answer.goalEnd === 'missed' ? ['dismiss'] : ['continue', 'dismiss'] });
      continue;
    }
    const unread = s.id !== input.activeSession && (s.lastReadAt ? s.updatedAt > s.lastReadAt : (s.summary?.boardMessages ?? s.messages).length > 0);
    if (unread && answer.content?.trim() && (s.summary?.boardMessages ?? s.messages)[(s.summary?.boardMessages ?? s.messages).length - 1] === answer) {
      columns.done.push({ ...base, key: `chat:${s.id}`, source: 'chat', column: 'done', at: when, timeKind: 'plain', line: plainLine(inWords(answer).content) || undefined, chip: answer.stopped ? { text: 'Stopped by you', tone: 'plain' } : answer.goalEnd === 'missed' ? { text: 'Not reached', tone: 'plain' } : { text: 'Finished', tone: 'good' }, primary: 'open-chat', menu: ['dismiss'] });
    }
  }

  for (const list of Object.values(columns)) list.sort((a, b) => b.at - a.at);
  upcoming.sort((a, b) => a.at - b.at);
  return { columns, need: columns.waiting.length + columns.attention.length, upcoming, problemTasks };
}
