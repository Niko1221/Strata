/**
 * The turn guard: a turn that keeps failing the same way, or keeps rewriting the same thing, is stopped by the app and ends with a plain message.
 * Pure (no I/O); the bridge feeds it what the turn shows and acts on what it answers.
 *
 * Why: a search-heavy /plan on a small model searched again after every refusal and rewrote its plan after every search until the context
 * reached 100%, then the turn ended with no answer and no message. Nothing here relies on the model behaving: the app counts.
 *
 *   searches-failed   this many web searches in a row failed (web search was limited, or could not be reached)
 *   searches          this many searches in one turn (a plan or an ordinary answer needs a handful, not dozens)
 *   rewrites          a plan turn wrote its numbered plan from "1." again this many times
 *
 * What the person is told is `guardNote`: fixed English sentences that are also in the interface catalog in all nine languages (the page
 * translates a `delta` frame that carries `key`). Each says what happened and gives one next step.
 */

export const GUARD_LIMITS = Object.freeze({
  failedSearches: 3,
  searchesPlan: 10,
  searchesTurn: 25,
  planRewrites: 4,
  /** A goal (#4981): this many tool calls in a row failed, or one call (the same tool with the same arguments) failed this many times. */
  goalFailedInARow: 12,
  goalSameFailure: 4,
  /** Searches a goal may have refused in all since one last worked, before it is paused after all (the search tool waits in between). */
  goalLimitedSearches: 40,
});

const SEARCH_TOOLS = new Set(['web_search']);
/** A web search the services refused for now: no mistake of the model, and it passes by itself. */
/** The result of a call that a cancel cut off: the Harness says aborted, a tool server cancelled, the browser "Stopped", the guard of the project folder (workspace.mjs) "interrupted before execution". Only its first line counts. */
export const cutCall = text => /^Error: (?:Stopped\b|.*\b(?:aborted|cancell?ed|interrupted before execution)\b)/i.test(text);
export const searchLimited = (name, text) => SEARCH_TOOLS.has(name) && /web search is limited/i.test(String(text ?? ''));
const SEARCH_FAILED = /web search is limited|search could not reach|could not reach the internet|WEB_RATE_LIMITED|WEB_PROVIDER_ERROR|did not accept the key|too many searches/i;

/** The plain sentences, keyed by reason. `values` are the slots the page fills in. */
const NOTES = {
  'searches-failed': 'Web search is limited right now, so I stopped searching and went on with what I have. Try again in a minute, or add a search key in Settings → Tools → Web search.',
  searches: 'I searched a lot and stopped so this chat does not fill up. This is what I have so far. Tell me what to look into next.',
  rewrites: 'I kept rewriting the plan, so I stopped here with the latest version. Tell me what to change, or approve it.',
  empty: 'I stopped without writing an answer. Send your message again, or say “continue”.',
  'work-only': 'The assistant stopped without a final answer. Its tool results are in the work log. Say “continue” to pick up from there.',
  'repeated-work': 'The assistant kept getting the same tool result, so Strata stopped this run. The work is kept. Say “continue” with the next step.',
  'no-progress': 'The assistant went several steps without a new result, so Strata stopped this run. The work is kept. Say “continue” with the next step.',
  'silent-model': 'The model server took the request but did not answer. Try again later, or choose another model.',
  'repeated-thinking': 'The assistant kept repeating the same reasoning, so Strata stopped this run. Say “continue” with the next step.',
  'repeated-answer': 'The assistant kept repeating the same passage, so Strata stopped this answer. Say “continue” with the next step.',
  'recovery-limit': 'Strata stopped after two attempts to recover the reply. Any work already finished is kept. Say “continue” to go on.',
  'goal-stalled': 'This goal made no new progress, so I paused it. The work is kept. Look at the last steps. Type /goal resume to go on.',
  'goal-failures': 'This goal kept running into the same errors, so I paused it. Look at the last steps and fix what is in the way. Type /goal resume to go on.',
};
export const GUARD_NOTES = Object.freeze({ ...NOTES });

/** A `delta` frame the page shows as ordinary assistant text and translates (`key` is the English sentence). */
export function guardNote(reason) {
  const text = NOTES[reason];
  return text ? { type: 'delta', own: true, text: `\n\n${text}`, key: text, noteReason: reason } : null;
}

/** Plain line shown when a turn ends while a background command is still running (#10992). */
export const BACKGROUND_JOB_NOTE = 'A command still runs in the background.';

/** Concise model-facing continuation nudges (never shown as user messages). */
export const CONTINUATION_PROMPTS = Object.freeze({
  announcement: 'You announced your next step without calling a tool or finishing your answer. Carry out the step you announced, or write your final answer now.',
  silent: 'You stopped without writing a final answer. Do the next step if work remains, or write your concise final answer now.',
  'repeated-thinking': 'Your reasoning repeated itself, so I stopped that attempt. Do not repeat earlier thoughts — take the next concrete action or write your final answer concisely.',
  'job-settled': 'The background command has finished. Review its output and continue or write your final answer.',
});

/** True when the last assistant text ends on an announcement with a trailing colon (e.g. "Fixing both:") and no tool call (#10356). */
export function endsWithAnnouncementColon(text) {
  const trimmed = String(text ?? '').trim();
  if (!trimmed || !/[\p{L}\p{N}]/u.test(trimmed)) return false;
  if (!/(?::|：)$/.test(trimmed)) return false;
  if (/(?:^|[\s(<"'])(?:https?|mailto|ftp):$/i.test(trimmed)) return false;
  // Ignore colons inside an unclosed fenced code block (odd count of ``` markers).
  const fences = trimmed.match(/^```/gm);
  if (fences && fences.length % 2 === 1) return false;
  const lastLine = trimmed.split(/\r?\n/).pop()?.trim() ?? '';
  if (!lastLine || /^```/.test(lastLine)) return false;
  return true;
}

/** Tracks open background commands per chat from Harness `job/registered` and `job/settled` session events (#10992). */
export class BackgroundJobTracker {
  constructor() {
    this.open = new Map();
  }

  observe(event) {
    if (!event || typeof event !== 'object') return false;
    const d = event.data ?? {};
    const rawId = d.jobId ?? d.id ?? d.job?.id ?? null;
    const id = rawId != null && String(rawId).trim() ? String(rawId).trim() : null;
    if (event.type === 'job/registered') {
      const key = id ?? `seq:${event.seq ?? this.open.size + 1}`;
      this.open.set(key, {
        id: key,
        label: String(d.label ?? d.command ?? '').slice(0, 120),
        startedAt: event.time ?? Date.now(),
      });
      return true;
    }
    if (event.type === 'job/settled') {
      if (id && this.open.has(id)) {
        this.open.delete(id);
        return true;
      }
      if (!id && this.open.size === 1) {
        this.open.clear();
        return true;
      }
      return false;
    }
    return false;
  }

  reconcileFromRecords(records) {
    this.open.clear();
    if (!Array.isArray(records)) return;
    for (const r of records) {
      if (r?.type === 'event' && (r.event?.type === 'job/registered' || r.event?.type === 'job/settled')) {
        this.observe(r.event);
      }
    }
  }

  get count() { return this.open.size; }
  get hasOpen() { return this.open.size > 0; }
  ids() { return [...this.open.keys()]; }
  clear() { this.open.clear(); }
}

/** Structured diagnostic line for turn-guard stops, recoveries, and closing notes (#10356, #10992, #7979, #9225). */
export function formatTurnGuardLog({ reason, model = 'unknown', drafter = 'unknown', lastBlocks = [], openCommands = 0, extra = '' } = {}) {
  const blocks = Array.isArray(lastBlocks) && lastBlocks.length ? lastBlocks.join(',') : 'none';
  const parts = [
    `model=${String(model || 'unknown')}`,
    `drafter=${String(drafter || 'unknown')}`,
    `lastBlocks=${blocks}`,
    `openCommands=${Number.isFinite(openCommands) ? openCommands : 0}`,
  ];
  if (extra) parts.push(extra);
  return `agent · turn guard: ${reason} (${parts.join(', ')})`;
}

export class TurnGuard {
  /**
   * @param {{plan?: boolean, limits?: Partial<typeof GUARD_LIMITS>}} [options]
   */
  constructor({ plan = false, limits = {} } = {}) {
    this.plan = plan;
    this.limits = { ...GUARD_LIMITS, ...limits };
    this.seen = new Set();
    this.searches = 0; this.failedInARow = 0; this.failedTotal = 0;
    this.rewrites = 0; this.written = '';
    this.reason = null;
  }

  #fire(reason) { this.reason ??= reason; return this.reason; }

  /** A tool card frame (`agent-tool`). Counts a search once, when it has finished. Returns the reason to stop, or null. */
  card(tool) {
    if (this.reason || !tool || !SEARCH_TOOLS.has(tool.name)) return this.reason;
    const done = tool.state === 'done' || tool.state === 'error' || tool.state === 'denied';
    if (!done || this.seen.has(tool.id)) return this.reason;
    this.seen.add(tool.id);
    this.searches += 1;
    const failed = tool.state === 'error' || SEARCH_FAILED.test(String(tool.result ?? ''));
    if (failed) { this.failedInARow += 1; this.failedTotal += 1; } else this.failedInARow = 0;
    if (this.failedInARow >= this.limits.failedSearches) return this.#fire('searches-failed');
    if (this.searches >= (this.plan ? this.limits.searchesPlan : this.limits.searchesTurn)) return this.#fire(this.failedTotal >= this.searches / 2 ? 'searches-failed' : 'searches');
    return this.reason;
  }

  /** Text the assistant wrote (not our own lines). A plan turn that starts its numbered list again and again is rewriting. */
  text(delta) {
    if (this.reason || !this.plan || !delta) return this.reason;
    this.written += delta;
    if (this.written.length > 200_000) this.written = this.written.slice(-100_000);
    if (!delta.includes('\n') && !/\d[.)]\s/.test(delta)) return this.reason;
    // The same first step written again is a rewrite. A numbered sub-list, or the list of another phase, is part of one plan.
    const firsts = new Map();
    for (const m of this.written.matchAll(/(?:^|\n) ?1[.)][ \t]+(\S[^\n]*)(?=\n)/g)) firsts.set(m[1].trim(), (firsts.get(m[1].trim()) ?? 0) + 1);
    this.rewrites = Math.max(0, ...firsts.values());
    if (this.rewrites >= this.limits.planRewrites) return this.#fire('rewrites');
    return this.reason;
  }

  /**
   * The turn is over. If the person has seen no words from it, which sentence do they get? `ended` is the Harness's turn end reason,
   * `wrote` whether any answer text was shown and `acted` whether tool cards were shown. Returns a reason or null.
   */
  silent({ ended, wrote, acted = false, stoppedByPerson = false }) {
    if (this.reason) return this.reason;
    if (stoppedByPerson || wrote) return null;
    const kind = ended?.kind;
    if (kind !== 'completed' && kind !== 'max-tokens') return null;       // an error says why by itself; Stop is the person's own
    return acted ? 'work-only' : 'empty';
  }
}

/**
 * #4981: the guard of a goal run. A goal runs for hours across many rounds, so the per-turn limits (searches, plan rewrites) do not apply to it;
 * what stops it is failing: a goal whose tool calls kept failing ran 5 h 23 min (26 failed calls) before anyone saw it. The goal is paused
 * (stop() pauses it, Resume picks it up) with one sentence when this many calls in a row failed, or the same call failed this many times.
 * A call the person denied is their decision, not a failure.
 */
export class GoalGuard {
  /** @param {{limits?: Partial<typeof GUARD_LIMITS>}} [options] */
  constructor({ limits = {} } = {}) {
    this.limits = { ...GUARD_LIMITS, ...limits };
    this.seen = new Set();
    this.failedInARow = 0; this.failedTotal = 0; this.limited = 0;
    this.commands = new Set();
    this.byCall = new Map();
    this.reason = null;
  }

  #fire(reason) { this.reason ??= reason; return this.reason; }

  /** A tool card frame (`agent-tool`), counted once when it has finished. Returns the reason to stop, or null. */
  card(tool) {
    if (this.reason || !tool) return this.reason;
    const done = tool.state === 'done' || tool.state === 'error' || tool.state === 'denied';
    const id = tool.id ?? tool.callId;
    if (!done || id === undefined || this.seen.has(id)) return this.reason;
    this.seen.add(id);
    if (tool.state === 'done' && /^(?:read|read_file|grep|glob|list_dir|web_search)$/i.test(tool.name) && tool.args) {
      const read = tool.name + JSON.stringify(tool.args);
      this.identical = this.lastRead === read ? this.identical + 1 : 1;
      this.lastRead = read;
      if (this.identical >= 12) return this.#fire('goal-stalled');
    } else this.lastRead = null;
    if (tool.state === 'denied') return this.reason;
    if (tool.state !== 'error') {
      this.failedInARow = 0;
      if (SEARCH_TOOLS.has(tool.name)) this.limited = 0;
      // A changed file, or a shell command that is new in this run, is progress: the same failure is counted again from here.
      if (['write', 'edit'].includes(tool.name)) this.byCall.clear();
      else if (['bash', 'pwsh'].includes(tool.name)) {
        const command = String(tool.args?.command ?? '');
        if (!this.commands.has(command)) { this.commands.add(command); if (this.commands.size > 256) this.commands.delete(this.commands.values().next().value); this.byCall.clear(); }
      }
      return this.reason;
    }
    if (searchLimited(tool.name, tool.result)) return ++this.limited >= this.limits.goalLimitedSearches ? this.#fire('goal-failures') : this.reason;
    this.failedInARow += 1; this.failedTotal += 1;
    let key;
    try { key = `${tool.name}\u0000${JSON.stringify(tool.args ?? null)}`; } catch { key = `${tool.name}\u0000?`; }
    const same = (this.byCall.get(key) ?? 0) + 1;
    this.byCall.set(key, same);
    if (this.failedInARow >= this.limits.goalFailedInARow || same >= this.limits.goalSameFailure) return this.#fire('goal-failures');
    return this.reason;
  }

  /** Minutes passed beside a command that runs. A look that fails until that command is over is no loop; rounds that bring nothing are counted as idle (agent-bridge.mjs). */
  waited() { this.byCall.clear(); this.failedInARow = 0; }

  text() { return this.reason; }
  silent() { return this.reason; }
}
