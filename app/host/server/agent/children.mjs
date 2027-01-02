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
import { askClosed } from './ask.mjs';
import { UsageMeter } from './usage.mjs';
import { JOB_LOST, backgroundJob, friendlyFailure, jobEnd, parseArguments, presentTool, resultText, shellEnd, toolScope, toolVerb } from './events.mjs';

const clip = (value, max) => {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
};

/** The steps one helper's row keeps for "View log" (#5254): the newest ones, short, so the parent's saved chat stays small. */
export const MAX_STEPS = 20;
const RUNS_ON = 'Running in the background';
/** Structured replies kept for the helper work view (#6516). */
export const MAX_REPLIES = 50;

/** The helper time limit the person may choose in Settings (#5996), in minutes; null is Off (the default). Anything else is not a choice. */
export const HELPER_LIMITS = Object.freeze([30, 60, 120]);
export const helperLimitMin = value => {
  const n = typeof value === 'number' ? value : typeof value === 'string' && /^[0-9]+$/.test(value) ? Number(value) : NaN;
  return HELPER_LIMITS.includes(n) ? n : null;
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
   * @param {{id:string, name?:string, task?:string, now?:()=>number, since?:number}} options
   */
  constructor({ id, name = 'Helper', task = '', now = () => Date.now(), since = 0 }) {
    this.id = id;
    this.name = clip(name, 60) || 'Helper';
    this.task = clip(task, 140);
    this.now = now;
    this.startedAt = now();
    this.status = 'queued';
    this.tokens = 0;
    this.usage = new UsageMeter();
    this.since = since;
    this.activity = null;
    this.closing = '';              // the helper's last words, shown once it finished
    this.#newReply();
    this.workStartedAt = null;      // when it first went to working: the helper time limit counts from here (not from its wait for a turn)
    this.limitReached = false;      // the time limit stopped it
    this.progressStop = null;
    this.steps = [];                // what it did, newest last: { verb, target } for a tool, { said } for its own words (View log)
    this.replies = [];              // structured replies from this helper, in order (#6516)
    this.failure = null;
    this.endedAt = null;
    this.tools = new Map();         // callId -> { card, calledAt, asked }
    this.asked = new Map();         // approval id -> callId
    this.jobEnds = new Map();       // command that ended before its own result line -> how
    this.lastEmit = 0;
  }

  #addUsage(sample) {
    if (!sample) return false;
    this.tokens += sample.input + sample.output;
    return true;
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
    return {
      id: this.id, name: this.name, description, status: this.status,
      durationMs: Math.max(0, (done ? this.endedAt : at) - this.startedAt), tokens: this.tokens, updatedAt: at,
      ...(this.steps.length ? { steps: this.steps.slice(-MAX_STEPS) } : {}),
      ...(this.replies.length ? { replies: this.replies.slice(-MAX_REPLIES) } : {}),
    };
  }

  /** A finished helper that gets a new turn: the end, failure and stop of the last turn no longer apply. */
  #startOver() { this.endedAt = null; this.failure = null; this.workStartedAt = null; this.limitReached = false; this.progressStop = null; }

  /** The words of the running reply so far with the steps that hold them. The next words get a step of their own. */
  #newReply() { this.streamed = { text: '', steps: new Set() }; this.apart = true; }

  #cardId(callId) { return `${this.id}:${callId}`; }

  #step(step) {
    const previous = this.steps.at(-1);
    if (!this.apart && step.said && previous?.said && previous.said.length < 1200) previous.said = `${previous.said}${step.said}`.slice(-1200);
    else this.steps.push(step);
    this.apart = false;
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
      if (status === 'working' && !this.workStartedAt) this.workStartedAt = this.now();
    };

    if (item.type === 'assistant-stream') {
      const f = item.frame;
      if (f.type === 'chunk' && f.chunk?.type === 'usage' && f.chunk.usage) {
        row = this.#addUsage(this.usage.live(f.chunk.usage));
      } else if (f.type === 'chunk' && (f.chunk?.type === 'text-delta' || f.chunk?.type === 'reasoning-delta')) {
        // Text from a helper that had finished is its new turn: its row starts over as waiting, then working (#7456).
        if (this.finished) { this.#startOver(); set('queued'); }
        if (this.status === 'queued') set('working');
        const text = String(f.chunk?.text ?? '');
        const own = f.chunk.type === 'text-delta', { streamed } = this;
        if (own && !streamed.text) { if (!text.trim()) return { frames, row }; this.apart = true; }   // a reply does not start with a white space
        if (text) { this.#step({ said: text }); row = true; if (own) { streamed.text += text; streamed.steps.add(this.steps.at(-1)); } }
      }
      return { frames, row };
    }
    if (item.type !== 'event') return { frames, row };
    const e = item.event;
    // A resumed child snapshot can include settlements belonging to a previous parent reply.
    if (!this.since || e.time >= this.since) row = this.#addUsage(this.usage.event(e));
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
          if (this.streamed.text.trim() !== text) {   // not streamed, only in part, or an attempt broke off before
            this.steps = this.steps.filter(s => !this.streamed.steps.has(s));
            this.apart = true; this.#step({ said: clip(text, 400) });
          }
          const atMs = Number.isFinite(e.time) && e.time > 0 ? e.time : this.now();
          this.replies.push({ id: `${this.id}:r${atMs}`, text: text.slice(0, 4000), at: new Date(atMs).toISOString() });
          if (this.replies.length > MAX_REPLIES) this.replies.splice(0, this.replies.length - MAX_REPLIES);
          row = true;
        }
        this.#newReply();
        break;
      }
      case 'tool/call': {
        const args = parseArguments(d.arguments);
        const card = { ...presentTool({ callId: this.#cardId(d.callId), name: d.name, args }), state: 'running', agentName: this.name };
        this.tools.set(d.callId, { card, calledAt: e.time, seq: e.seq, asked: false });
        this.activity = activityOf(d.name, args);
        const step = { verb: clip(card.verb, 40), target: clip(card.target, 160) };
        this.tools.get(d.callId).step = step;
        this.#step(step);
        set('working');
        row = true;
        break;
      }
      case 'job/settled': {
        const step = [...this.tools.values()].find(x => x.job === d.jobId)?.step, end = jobEnd(d);
        if (step) { step.verb = end.verb; row = true; } else this.jobEnds.set(d.jobId, end);
        // a command that was ended together with the helper, when its own step is no longer in the list
        if (d.cause === 'teardown' && !this.steps.includes(step)) { this.#step({ verb: 'Stopped a background task', target: clip(d.label, 160) }); row = true; }
        break;
      }
      case 'approval/asked': {
        if (!d.callId || !this.tools.has(d.callId)) break;
        this.asked.set(d.id, d.callId);
        const entry = this.tools.get(d.callId);
        entry.asked = true;
        const frame = this.#card(d.callId, { state: 'proposed', effect: clip(`${this.name} asks: ${d.reason ?? 'to use a tool'}`, 400), ...askClosed(d.reason, entry.card.ask) });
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
        const state = d.message?.isError === true || shellEnd(entry.card.name, d.message) !== null ? 'error' : 'done';
        entry.job = state === 'done' ? backgroundJob(entry.card.name, d.message) : undefined;
        if (entry.step) entry.step.verb = clip(entry.job ? this.jobEnds.get(entry.job)?.verb ?? RUNS_ON : toolVerb(entry.card.name, state), 40);
        if (entry.asked) {
          const wasDenied = entry.card.state === 'denied';
          const frame = this.#card(callId, {
            state: wasDenied ? 'denied' : state,
            result: wasDenied ? entry.card.result : resultText(d.message),
            durationMs: Math.max(0, (e.time ?? 0) - entry.calledAt),
          });
          if (frame) frames.push(frame);
        } else {
          entry.card = { ...entry.card, state };
          // The answer of a page says whether it was really opened (openedPages in agent-bridge.mjs). No other result of a helper is kept.
          if (/^web_fetch$|browser_(?:open|navigate)$/.test(entry.card.name)) entry.card.result = resultText(d.message);
        }
        this.activity = null;
        row = true;
        break;
      }
      case 'turn/end': {
        const reason = d.reason ?? { kind: 'completed' };
        this.endedAt = this.now(); this.#newReply();
        // The app closes or the assistant is gone: nobody will tell how these commands end.
        if (reason.kind === 'interrupted') for (const { step } of this.tools.values()) if (step?.verb === RUNS_ON) step.verb = JOB_LOST.verb;
        if (this.progressStop && reason.kind !== 'error') { this.#step({ said: this.progressStop }); set('cancelled'); }
        else if (reason.kind === 'aborted') set('cancelled');
        else if (reason.kind === 'error') { this.failure = clip(friendlyFailure(reason.error), 240); set('failed'); }
        else if (reason.kind === 'blocked' || reason.kind === 'interrupted') { this.failure = 'Stopped before it finished.'; set('failed'); }
        else if (reason.kind === 'max-tokens') { this.failure = 'Stopped at the length limit before it finished.'; set('failed'); }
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
