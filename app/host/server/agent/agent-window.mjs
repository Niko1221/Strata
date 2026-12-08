/**
 * Does a model's window leave the agent room to work? (0.2.25, reproc proposal 2.)
 *
 * An app chat starts with about 10.5K tokens of system prompt and tool list (context-fit.mjs BASE_TOKENS: measured 10,510 by the Harness's price). The
 * Harness keeps the reply's room (30 percent of the window, profile.mjs localOutputBudget) and a headroom free, and starts compaction at
 * `compactionThreshold`. On a 16K window that is 10,036 tokens, below the fixed part: nothing can be kept, a compaction cannot get under it, and every
 * step is a long re-read (reproc, RTX 3060: cached 0 on every step, 31 to 36 s a step). The window has to leave room for at least a couple of tool
 * results after the fixed part before the agent is worth starting.
 *
 * `STRATA_AGENT_MIN_WINDOW` (tokens; 0 or `off` turns the check off) moves the floor for a person who wants to run a small window anyway.
 */
import { compactionThreshold, localOutputBudget } from './profile.mjs';

/** System prompt + tool list of an app chat, in tokens (measured, context-fit.mjs). */
export const AGENT_FIXED_TOKENS = 10510;
/** The room the conversation needs after it: two or three tool results and the answers between them. */
export const AGENT_MIN_WORK_TOKENS = 4096;

/** The least window (tokens) that leaves AGENT_MIN_WORK_TOKENS after the fixed part, in steps of 1,024. */
export function agentMinWindow(env = process.env) {
  const set = String(env?.STRATA_AGENT_MIN_WINDOW ?? '').trim().toLowerCase();
  if (set === 'off' || set === '0') return 0;
  const n = Number(set);
  if (set && Number.isFinite(n) && n > 0) return Math.floor(n);
  for (let w = 4096; w <= 262144; w += 1024) if (compactionThreshold(w, localOutputBudget(w)) - AGENT_FIXED_TOKENS >= AGENT_MIN_WORK_TOKENS) return w;
  return 262144;
}

/**
 * @returns {{ok: boolean, window: number, threshold: number, room: number, minWindow: number}}
 *   `room` is what the window leaves for the conversation before compaction starts (negative: the fixed part alone is over the limit).
 */
export function agentWindowVerdict(window, env = process.env) {
  const w = Number(window);
  const minWindow = agentMinWindow(env);
  if (!(w > 0)) return { ok: true, window: 0, threshold: 0, room: Infinity, minWindow };
  const threshold = compactionThreshold(w, localOutputBudget(w), env);
  const room = threshold - AGENT_FIXED_TOKENS;
  return { ok: minWindow === 0 ? true : (w >= minWindow && room > 0), window: w, threshold, room, minWindow };
}

/** The sentence for the chat when the agent is not started on this window. */
export function agentWindowNote(verdict) {
  const fmt = n => Math.round(n).toLocaleString('en-US');
  return `This model is loaded with a context of ${fmt(verdict.window)} tokens. The agent starts every chat with about ${fmt(AGENT_FIXED_TOKENS)} tokens of instructions and tools and `
    + `needs room beyond that, at least ${fmt(verdict.minWindow)} tokens in all. This chat runs without the agent; load the model again with a context of ${fmt(Math.ceil(verdict.minWindow / 8192) * 8192)} tokens or more to use it.`;
}
