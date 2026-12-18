/**
 * Helper agents (the Harness's subagents) as the rows the chat already has.
 *
 * A helper is a child session of the chat's Harness session. This module is the pure part: it folds one child's
 * `session/follow` items into
 *   - an `agent` frame (the shape `app/host/src/lib/agents.ts updateAgent` merges into the chat's existing rows:
 *     id, name, description, status, durationMs, tokens, updatedAt), and
 *   - tool cards, but only for a helper's request that needs the person (an approval). Everything else a helper does
 *     stays in its row; the transcript is not filled with the work of four helpers at once.
 *
 * A helper's approval card is the same card a direct request gets (state `proposed`, answered with the same
 * Approve/Deny route). Its id is `<childSessionId>:<callId>`, which is also the key the bridge keeps the pending
 * question under, so the answer finds the helper that asked and no other chat can answer it.
 *
 * Wording is for the person reading the row, not for a log: no session ids, no tool internals.
 */
import { friendlyFailure, parseArguments, presentTool, resultText, toolScope, toolVerb } from './events.mjs';

const clip = (value, max) => {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** The steps one helper's row keeps for "View log" (#5254): the newest ones, short, so the parent's saved chat stays small. */
export const MAX_STEPS = 20;
/** Structured replies kept for the helper work view (#6516). */
export const MAX_REPLIES = 50;
/** The newest list of to-dos a helper keeps for the row: the latest todo_write list, each item short. */
export const MAX_TODOS = 12;
/** Usage samples kept for the speed reading: only the last 30 seconds are read. */
const MAX_SPEED_SAMPLES = 40;
const SPEED_WINDOW_MS = 30_000;
const TODO_STATUSES = new Set(['pending', 'in_progress', 'completed']);
const todosOf = args => {
  if (!Array.isArray(args?.todos)) return [];
  return args.todos.flatMap(item => {
    if (!item || typeof item !== 'object') return [];
    const content = clip(String(item.content ?? item.title ?? ''), 160);
    if (!content) return [];
    return [{ content, status: TODO_STATUSES.has(item.status) ? item.status : 'pending' }];
  }).slice(-MAX_TODOS);
};

/** The helper time limit the person may choose in Settings (#5996), in minutes; null is Off (the default). Anything else is not a choice. */
export const HELPER_LIMITS = Object.freeze([30, 60, 120]);
export const helperLimitMin = value => {
  const n = typeof value === 'number' ? value : typeof value === 'string' && /^[0-9]+$/.test(value) ? Number(value) : NaN;
  return HELPER_LIMITS.includes(n) ? n : null;
};
/** How many helpers one chat may have at once (Settings > Helpers & subagents); null is Automatic, which lets the engine's request slots decide. */
export const MAX_HELPER_COUNTS = Object.freeze([2, 4, 8, 16]);
export const maxHelpersCap = value => {
  const n = typeof value === 'number' ? value : typeof value === 'string' && /^[0-9]+$/.test(value) ? Number(value) : NaN;
  return MAX_HELPER_COUNTS.includes(n) ? n : null;
};
/**
 * The model a helper starts on when no model is named (Settings > Helpers & subagents); null uses this chat's own model. A choice names one
 * local instance ({ instanceId }) or one saved API model ({ connectionId, modelId }); buildProfile turns it into a route or drops it.
 */
export const helperModelChoice = value => {
  if (!value || typeof value !== 'object') return null;
  if (typeof value.instanceId === 'string' && value.instanceId) return { instanceId: value.instanceId };
  if (typeof value.connectionId === 'string' && value.connectionId && typeof value.modelId === 'string' && value.modelId) return { connectionId: value.connectionId, modelId: value.modelId };
  return null;
};

/** What a helper is doing, in words (shown as the row's description while it works). */
export function activityOf(name, args = {}) {
  const scope = toolScope(name);
  if (scope === 'shell') return 'Running a command';
  if (scope === 'write') return 'Changing files';
  if (name === 'web_fetch' || name === 'web_search') return 'Looking something up online';
  if (name === 'read' || name === 'glob' || name === 'grep' || name === 'read_image') return 'Reading files';
  if (name === 'subagent' || name === 'subagent_fork') return 'Handing work to another helper';
  if (scope === 'read') return 'Looking through the project';
  return 'Using a tool';
}

export class ChildProjector {
  /**
   * @param {{id:string, name?:string, task?:string, now?:()=>number}} options
   */
  constructor({ id, name = 'Helper', task = '', now = () => Date.now() }) {
    this.id = id;
    this.name = clip(name, 60) || 'Helper';
    this.task = clip(task, 140);
    this.now = now;
    this.startedAt = now();
    this.status = 'queued';
    this.tokens = 0;
    this.outputTokens = 0;          // generated tokens only: the speed readings use these
    this.sawUsage = false;
    this.activity = null;
    this.closing = '';              // the helper's last words, shown once it finished
    this.workStartedAt = null;      // when it first went to working: the helper time limit counts from here (not from its wait for a turn)
    this.workStartedOutput = 0;     // outputTokens when it first went to working: the average speed starts from here
    this.limitReached = false;      // the time limit stopped it
    this.progressStop = null;
    this.steps = [];                // what it did, newest last: { verb, target } for a tool, { said } for its own words (View log)
    this.replies = [];              // structured replies from this helper, in order (#6516)
    this.replySeq = 0;
    this.todos = [];                // the newest todo_write list: { content, status }, in order
    this.speedSamples = [];         // { at, tokens } on each usage chunk: the speed reading of its latest work
    this.failure = null;
    this.endedAt = null;
    this.tools = new Map();         // callId -> { card, calledAt, asked }
    this.asked = new Map();         // approval id -> callId
    this.lastEmit = 0;
  }

  /** The row as the UI merges it. */
  agent() {
    const at = this.now();
    const done = this.status === 'completed' || this.status === 'failed' || this.status === 'cancelled';
    let description = this.task;
    if (this.status === 'queued') description = this.task ? `Waiting for its turn. ${this.task}` : 'Waiting for its turn.';
    if (this.status === 'working' && this.activity) description = this.activity;
    if (this.status === 'completed') description = this.closing ? clip(this.closing, 140) : 'Finished.';
    if (this.status === 'failed') description = this.failure ?? 'Stopped because something went wrong.';
    if (this.status === 'cancelled') description = this.progressStop ?? (this.limitReached ? 'Stopped: it reached the helper time limit.' : 'Stopped.');
    const tps = this.#speed(at);
    const runningTool = [...this.tools.values()].some(entry => entry.card?.state === 'running');
    return {
      id: this.id, name: this.name, description, status: this.status,
      durationMs: Math.max(0, (done ? this.endedAt : at) - this.startedAt), tokens: this.tokens, outputTokens: this.outputTokens, updatedAt: at,
      runningTool,
      ...(this.steps.length ? { steps: this.steps.slice(-MAX_STEPS).map(({ callId, ...step }) => step) } : {}),
      ...(this.replies.length ? { replies: this.replies.slice(-MAX_REPLIES) } : {}),
      ...(this.todos.length ? { todos: this.todos } : {}),
      ...(tps ? { tps } : {}),
    };
  }

  /** Tokens per second while the helper is working: from its recent usage samples, or its average since it first worked. */
  #speed(at) {
    if (this.status !== 'working') return undefined;
    const recent = this.speedSamples.filter(sample => at - sample.at <= SPEED_WINDOW_MS);
    let rate;
    if (recent.length >= 2) {
      const first = recent[0], last = recent.at(-1);
      if (last.at > first.at) rate = (last.tokens - first.tokens) / ((last.at - first.at) / 1000);
    } else if (this.workStartedAt && this.outputTokens > this.workStartedOutput && at > this.workStartedAt) {
      rate = (this.outputTokens - this.workStartedOutput) / ((at - this.workStartedAt) / 1000);
    }
    const rounded = Number.isFinite(rate) ? Math.round(rate * 10) / 10 : 0;
    return rounded > 0 ? rounded : undefined;
  }

  /** A finished helper that gets a new turn: the end, failure and stop of the last turn no longer apply. */
  #startOver() { this.endedAt = null; this.failure = null; this.workStartedAt = null; this.limitReached = false; this.progressStop = null; }

  #cardId(callId) { return `${this.id}:${callId}`; }

  #step(step) {
    const previous = this.steps.at(-1);
    if (step.said && previous?.said && previous.said.length < 1200) previous.said = `${previous.said}${step.said}`.slice(-1200);
    else this.steps.push(step);
    if (this.steps.length > MAX_STEPS) this.steps.splice(0, this.steps.length - MAX_STEPS);
  }

  #card(callId, patch) {
    const entry = this.tools.get(callId);
    if (!entry) return null;
    entry.card = { ...entry.card, ...patch };
    return { type: 'agent-tool', tool: entry.card };
  }

  /**
   * Fold one follow item. Returns `{ frames, row }`: card frames to send now, and whether the row changed
   * (the caller decides when to send it, so a stream of usage chunks does not flood the page).
   */
  consume(item) {
    const frames = [];
    let row = false;
    const set = (status) => {
      if (this.status !== status) { this.status = status; row = true; }
      if (status === 'working' && !this.workStartedAt) {
        this.workStartedAt = this.now();
        this.workStartedOutput = this.outputTokens;
      }
    };

    if (item.type === 'assistant-stream') {
      const f = item.frame;
      if (f.type === 'chunk' && f.chunk?.type === 'usage' && f.chunk.usage) {
        const out = Number(f.chunk.usage.outputTokens) || 0;
        this.sawUsage = true;
        this.tokens += (Number(f.chunk.usage.inputTokens) || 0) + out;
        this.outputTokens += out;
        this.speedSamples.push({ at: this.now(), tokens: this.outputTokens });
        if (this.speedSamples.length > MAX_SPEED_SAMPLES) this.speedSamples.splice(0, this.speedSamples.length - MAX_SPEED_SAMPLES);
        row = true;
      } else if (f.type === 'chunk' && (f.chunk?.type === 'text-delta' || f.chunk?.type === 'reasoning-delta')) {
        // Text from a helper that had finished is its new turn: its row starts over as waiting, then working (#7456).
        if (this.finished) { this.#startOver(); set('queued'); }
        if (this.status === 'queued') set('working');
        const text = String(f.chunk?.text ?? '');
        if (text) { this.#step({ said: text }); row = true; }
      }
      return { frames, row };
    }
    if (item.type !== 'event') return { frames, row };
    const e = item.event;
    const d = e.data ?? {};
    switch (e.type) {
      case 'step/start':
      case 'turn/start':
        // A request was sent. Whether the engine has room for it yet is told by its first word: until then the helper is waiting for its turn.
        // A helper that had finished and got a new message starts over as waiting.
        if (this.finished) { this.#startOver(); set('queued'); }
        break;
      case 'assistant/message': {
        const text = (d.message?.content ?? []).filter(p => p.type === 'text').map(p => p.text).join('').trim();
        if (text) {
          this.closing = text;
          this.#step({ said: clip(text, 400) });
          const atMs = Number.isFinite(e.time) && e.time > 0 ? e.time : this.now();
          this.replies.push({ id: `${this.id}:r${++this.replySeq}`, text: text.slice(0, 4000), at: new Date(atMs).toISOString() });
          if (this.replies.length > MAX_REPLIES) this.replies.splice(0, this.replies.length - MAX_REPLIES);
          row = true;
        }
        break;
      }
      case 'tool/call': {
        const args = parseArguments(d.arguments);
        // A todo_write replaces the helper's roadmap with the newest list it sent.
        if (d.name === 'todo_write') { this.todos = todosOf(args); row = true; }
        const card = { ...presentTool({ callId: this.#cardId(d.callId), name: d.name, args }), state: 'running', agentName: this.name };
        this.tools.set(d.callId, { card, calledAt: e.time, asked: false });
        this.activity = activityOf(d.name, args);
        this.#step({ verb: clip(card.verb, 40), target: clip(card.target, 160), callId: d.callId });
        set('working');
        row = true;
        break;
      }
      case 'approval/asked': {
        if (!d.callId || !this.tools.has(d.callId)) break;
        this.asked.set(d.id, d.callId);
        const entry = this.tools.get(d.callId);
        entry.asked = true;
        const frame = this.#card(d.callId, { state: 'proposed', effect: clip(`${this.name} asks: ${d.reason ?? 'to use a tool'}`, 400) });
        if (frame) frames.push(frame);
        break;
      }
      case 'approval/decided': {
        const callId = this.asked.get(d.id);
        const entry = callId ? this.tools.get(callId) : null;
        if (!entry) break;
        const frame = d.outcome === 'allowed-once'
          ? this.#card(callId, { state: 'running', approved: true })
          : this.#card(callId, { state: 'denied', result: d.outcome === 'rejected' ? 'Denied. Nothing ran.' : 'Cancelled. Nothing ran.' });
        if (frame) frames.push(frame);
        break;
      }
      case 'tool/result': {
        const callId = d.message?.toolCallId;
        const entry = this.tools.get(callId);
        if (!entry) break;
        // Readable helper log: once the result arrives, this step's verb becomes what it did, not what it was doing.
        const finishedStep = this.steps.find(s => s.callId === callId);
        if (finishedStep) finishedStep.verb = clip(toolVerb(entry.card.name, d.message?.isError === true ? 'error' : 'done'), 40);
        if (entry.asked) {
          const wasDenied = entry.card.state === 'denied';
          const frame = this.#card(callId, {
            state: wasDenied ? 'denied' : d.message?.isError === true ? 'error' : 'done',
            result: wasDenied ? entry.card.result : resultText(d.message),
            durationMs: Math.max(0, (e.time ?? 0) - entry.calledAt),
          });
          if (frame) frames.push(frame);
        } else {
          // The card is only shown when it needed the person; keep its state truthful so the row knows no tool is running.
          entry.card = { ...entry.card, state: d.message?.isError === true ? 'error' : 'done' };
        }
        this.activity = null;
        row = true;
        break;
      }
      case 'turn/end': {
        const reason = d.reason ?? { kind: 'completed' };
        this.endedAt = this.now();
        if (this.progressStop && reason.kind !== 'error') { this.#step({ said: this.progressStop }); set('cancelled'); }
        else if (reason.kind === 'aborted') set('cancelled');
        else if (reason.kind === 'error') { this.failure = clip(friendlyFailure(reason.error), 140); set('failed'); }
        else if (reason.kind === 'blocked' || reason.kind === 'interrupted') { this.failure = 'Stopped before it finished.'; set('failed'); }
        else set('completed');
        // A request still waiting when its helper ended can no longer be answered.
        for (const [callId, entry] of this.tools) {
          if (entry.asked && entry.card.state === 'proposed') {
            const frame = this.#card(callId, { state: 'denied', result: 'Cancelled. Nothing ran.' });
            if (frame) frames.push(frame);
          }
        }
        row = true;
        break;
      }
      default:
        break;
    }
    return { frames, row };
  }

  get finished() { return this.status === 'completed' || this.status === 'failed' || this.status === 'cancelled'; }
}
