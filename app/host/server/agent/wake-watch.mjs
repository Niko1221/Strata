/**
 * A session the Harness starts a turn on by itself, after our own turn has ended: a background command finished, or a helper reported late.
 * Such a turn has no request of ours behind it: the Harness's job plugin hands the agent a completion notice (`source.kind` `tool-jobs`, no
 * `source.rpcId`) and the idle agent opens a turn for it, so nothing was following the session and the reply never reached the page. This watches an idle session and says once when a new turn begins.
 */

import { followSession } from './session-follow.mjs';

/** The events that open a turn on the session. */
export const WAKE_EVENTS = new Set(['turn/start', 'user/message', 'step/start']);

/**
 * @param {object} options
 * @param {{ openStream: Function }} options.gw      the Harness gateway
 * @param {string} options.sessionId
 * @param {(seq:number, type:string) => void} options.onWake   called once, with the sequence number and the type of the event that opened the new turn
 * @param {(event:object) => void} [options.onJobEvent]    called immediately for every `job/registered` and `job/settled` event so the caller's job tracker stays current across bursts and multi-job turns
 * @param {() => boolean} [options.hasOpenJobs]            when provided and returning true after a `job/settled`, keeps the watch open and suppresses `onJobSettled` until all open jobs settle
 * @param {(event:object) => void} [options.onJobSettled]  called if a `job/settled` event arrives with no remaining open jobs and Harness does not auto-start a turn within `settleGraceMs`
 * @param {number} [options.settleGraceMs]           how long to wait after `job/settled` for Harness to open a turn by itself before calling `onJobSettled`
 * @param {(job:object) => void} [options.onJob]      a background command of the session ended (the data of `job/settled`)
 * @param {number} [options.maxMs]                   the watch ends by itself after this long (a chat nobody comes back to)
 * @param {number} [options.after]                   the last event of the session our own turn saw: a turn that began after it but before this
 *                                                    watch's first snapshot (a quick background command) is in that snapshot's records and wakes
 *                                                    the chat. Without it the first snapshot is taken as the past.
 * @param {() => boolean} [options.keep]              true while a command of the session still runs: the watch then goes on for another period
 * @returns {{ close: () => void }}
 */
export function watchForWake({ gw, sessionId, onWake, onJob = () => {}, onJobEvent = null, hasOpenJobs = null, onJobSettled = null, settleGraceMs = 1500, keep = () => false, onClose = () => {}, maxMs = 2 * 60 * 60_000, after }) {
  let cursor = -1;
  let done = false;
  let ready = false;
  let stream = null;
  let timer = null;
  let settleTimer = null;
  const clearSettle = () => { if (settleTimer) { clearTimeout(settleTimer); settleTimer = null; } };
  const close = () => {
    if (done) return;
    done = true;
    clearTimeout(timer);
    clearSettle();
    try { stream?.close(); } catch { /* already closed */ }
    try { onClose(); } catch { /* best effort */ }
  };
  const see = event => {
    if (done || !ready || !event || event.seq <= cursor) return;
    cursor = event.seq;
    if (WAKE_EVENTS.has(event.type)) { close(); onWake(event.seq, event.type); return; }
    if (event.type === 'job/registered') {
      if (typeof onJobEvent === 'function') onJobEvent(event);
      clearSettle();
      return;
    }
    if (event.type === 'job/settled') {
      onJob(event.data);
      if (typeof onJobEvent === 'function') onJobEvent(event);
      if (typeof hasOpenJobs === 'function' && hasOpenJobs()) {
        clearSettle();
        return;
      }
      if (typeof onJobSettled === 'function') {
        clearSettle();
        const wait = Math.max(0, Number(settleGraceMs) || 0);
        settleTimer = setTimeout(() => {
          settleTimer = null;
          if (done) return;
          if (typeof hasOpenJobs === 'function' && hasOpenJobs()) return;
          close();
          onJobSettled(event);
        }, wait);
        settleTimer.unref?.();
      }
    }
  };
  stream = followSession(gw, { address: { kind: 'session', sessionId }, assistantStream: true }, {
    onItem: item => {
      if (done) return;
      // A re-opened stream (the socket came back) starts with a fresh snapshot: a turn that began while it was away is in its records.
      if (item.type === 'snapshot') {
        if (!ready) {
          ready = true;
          // The gap between the end of our turn and this watch: what the session did after `after` is in the snapshot's records.
          if (!Number.isInteger(after) || after < 0) { cursor = item.cursor ?? -1; return; }
          cursor = after;
        }
        for (const r of item.records ?? []) if (r?.type === 'event') see(r.event);
        if (!done && Number.isInteger(item.cursor) && item.cursor > cursor) cursor = item.cursor;
        return;
      }
      if (item.type === 'event') see(item.event);
    },
    onError: () => close(),
  }, after);
  const expire = () => { if (!done && keep()) { timer = setTimeout(expire, maxMs); timer.unref?.(); } else close(); };
  timer = setTimeout(expire, maxMs);
  timer.unref?.();
  // `cursor`: the last event this watch has seen. A watch that takes its place starts there (`after`), so nothing in between counts as the past.
  return { close, get active() { return !done; }, get cursor() { return ready ? cursor : after; } };
}
