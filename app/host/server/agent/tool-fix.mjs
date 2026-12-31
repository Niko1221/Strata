/**
 * A reply whose tool call could not run does not end the agent's turn. The Strata server tries such a reply once more by itself; when the one it finally sends
 * still carries `strata_rejected_tool_calls` or `strata_unread_tool_markup`, the model reads what went wrong, as a tool error, and goes on. Nothing guessed ever
 * runs: a close declared name is only named in the text.
 *
 * Pure (no I/O). The forwarder (llm-shape.mjs) reads the two fields from the reply and records them here; agent-bridge.mjs asks at the end of a turn whether one
 * belongs to it.
 *   rejected   [{name, reason: "undeclared", closest_declared?}]
 *   unread     {reason: "cut_off" | "unreadable", chars}
 */

import { UNREAD, noSuchTool, ourName } from './written-calls.mjs';

/** Corrections in a row; a tool call that runs starts the count again. The next bad reply ends the turn with END_NOTE. */
export const MAX_TOOL_FIXES = 2;
/** Markers kept at most: the oldest goes first. */
export const MARKERS_KEPT = 64;

/** The status line while the model is asked again, and the sentence a turn ends with (both are keys of the catalogs). */
export const FIXING_STATUS = 'Asking the model to fix its tool call…';
export const END_NOTE = 'The model wrote tool calls that Strata could not run, twice in a row, so Strata stopped this turn. Nothing was run. Send your message again, or choose another model.';

/** The `delta` frame the turn ends with: the page shows it as the assistant's own line and translates it by `key`. */
export const endNote = () => ({ type: 'delta', own: true, text: `\n\n${END_NOTE}`, key: END_NOTE, noteReason: 'tool-calls' });

const clean = s => String(s ?? '').replace(/\s+/g, ' ').trim().slice(0, 200);

/** The message the model reads. A name that we know under another one gets that one; the first other name gets the list of the tools, each further one its own short line. */
export function correctionText({ rejected = null, unread = null, declared = [] } = {}) {
  const lines = [], seen = new Set(), list = [...new Set((declared ?? []).map(clean).filter(Boolean))]; let listed = false;
  for (const r of Array.isArray(rejected) ? rejected : []) {
    const name = clean(r?.name);
    if (!name || seen.has(name)) continue;
    seen.add(name);
    const hint = clean(r?.closest_declared), ours = ourName(name, list);
    if (ours) { lines.push('Tool error: ' + noSuchTool(name, ours)); continue; }
    lines.push(`Tool error: no such tool: ${name}. Nothing was run.${listed ? '' : ` The tools you can call are: ${list.join(', ') || '(none)'}.`}${hint ? ` Did you mean ${hint}?` : ''}`);
    listed = true;
  }
  if (unread) lines.push(`Tool error: ${UNREAD} (it was cut off or not complete), so nothing was run. Write the whole call again, or answer in plain text.`);
  return lines.join('\n');
}

/** The request ids of the app's own prompts: they are not what the person asked for. */
export const APP_PROMPT = /^(?:toolfix|cut|goal-cut|research)-/;

const norm = s => String(s ?? '').replace(/\r\n/g, '\n').trim();

/** Does a request (its user-role texts) carry one of the texts a turn sent? */
export function carries(users, texts) {
  const own = [...texts].map(norm).filter(Boolean);
  return (users ?? []).some(u => { const t = norm(u); return own.some(x => t.includes(x)); });
}

/**
 * The markers the forwarder recorded, until a turn takes one; after half an hour they are too old. A marker belongs to a turn when (a) one of its request's user
 * messages is a text this turn sent, which keeps parallel chats apart, and (b) it came after the turn's newest own event (`since`: the start, the last tool card,
 * text or notice), which keeps out a helper's reply and an earlier step's whose valid call ran anyway. One that fits more than one running turn is used by none.
 */
export class MarkerStore {
  list = [];
  constructor({ now = Date.now } = {}) { this.now = now; }

  add(marker) {
    if (!marker || (!marker.rejected && !marker.unread)) return;
    this.list.push({ ...marker, at: Number.isFinite(marker.at) ? marker.at : this.now() });
    if (this.list.length > MARKERS_KEPT) this.list.shift();
  }

  /**
   * The newest marker for `turn` ({texts, since}); `others` are the other running turns. Returns {marker}, {ambiguous: marker} (acted on by nobody), both taken
   * out of the store, or null.
   */
  take(turn, others = []) {
    const old = this.now() - 30 * 60_000; this.list = this.list.filter(m => m.at >= old);
    for (let i = this.list.length - 1; i >= 0; i--) {
      const m = this.list[i];
      if (m.at < turn.since || !carries(m.users, turn.texts)) continue;
      this.list.splice(i, 1);
      const shared = others.some(o => m.at >= (o.since ?? 0) && carries(m.users, o.texts));
      return shared ? { ambiguous: m } : { marker: m };
    }
    return null;
  }

  get size() { return this.list.length; }
}
