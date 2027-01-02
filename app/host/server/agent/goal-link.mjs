/**
 * The one wire between the host, which holds rows and saves, and the Harness, where tools and checks run.
 *   Harness -> host  { type: 'strata/goal', id, sessionId, call, args }        host -> Harness  { type: 'strata/goal-ready', id, value | error }
 * CALLS are answered by the saves of the folder, FACTS when the row is on disk.
 * The host decides which folder a session belongs to. The Harness can never name a folder, a version other than -2, or a going back.
 */
import { randomUUID } from 'node:crypto';
import { resolve } from 'node:path';

/** What the Harness may ask, and with which arguments. The id of a command is set by the host. */
const CALLS = {
  before: a => ['', String(a[0]).startsWith('check-') ? 'check' : 'command'], after: a => ['', ['check', 'person'].includes(a[1]) ? a[1] : 'command'], touch: a => [String(a[0]), a[1] === true, a[2] === 'person' ? 'person' : 'agent'],
  save: a => { if (a[0] !== -2) throw Error('only the claimed state'); return [-2, { pinned: a[1]?.pinned ?? [] }]; },
  compare: a => a.slice(0, 2), list: a => a.slice(0, 1), texts: a => a.slice(0, 1), lay: a => a.slice(0, 2), versions: () => [], packages: () => [],
};
/** Only `reach`, `clear`, `grant` (what may this call do without a card, goal-rights.mjs) and `first` (does somebody else go first now?) answer with a value. */
export const FACTS = new Set(['start', 'claim', 'gate', 'end', 'reach', 'outside', 'grant', 'clear', 'first']);
/** Host side. `tell(sessionId, call, data)` writes a fact. `find(sessionId)` gives { saves, person, dir, fail } or null; `fail` hears an error of the saves, `keys` the files with keys that they wrote back. person = a chat in a folder with an open run, dir = its own folder: its changes are the person's. */
export function serveGoals({ find = () => null, tell = () => { throw Error('no run'); }, log = () => {} }) {
  let gone = false; const open = new Map();                      // saves -> id of a command that runs -> { job, f }
  return {
    async onMessage(m, send) {
      if (gone || m?.type !== 'strata/goal' || typeof m.id !== 'string' || typeof m.sessionId !== 'string') return;
      const answer = x => { try { send({ type: 'strata/goal-ready', id: m.id, ...x }); } catch (e) { log(`goal wire: the answer was not heard: ${e.message}`); } };      // the Harness ended meanwhile
      let f = null, value = null;
      try {
        const { call } = m, args = Array.isArray(m.args) ? m.args : [], key = `${m.sessionId} ${args[0]}`;      // some providers only count their calls: two sessions can have the same id
        if (FACTS.has(call)) value = await tell(m.sessionId, call, args[0] ?? null);
        else f = find(m.sessionId);
        if (call === 'after') for (const [saves, ids] of open) if (ids.has(key) && f?.saves !== saves) f = { ...ids.get(key).f, fail: null };      // it ends where it began, also when its goal rests or is gone by now
        if (f) {
          if (!Object.hasOwn(CALLS, call)) throw Error(`unknown call ${call}`);
          const a = CALLS[call](args), ids = open.get(f.saves) ?? open.set(f.saves, new Map()).get(f.saves);
          if (call === 'touch') { if (f.dir) a[0] = resolve(f.dir, a[0]); if (f.person) a[2] = 'person'; }      // a relative path begins in the folder of its chat
          if (['before', 'after'].includes(call)) { a[0] = key; if (f.person) a[1] = 'person'; }
          if (call === 'after') { await ids.get(key)?.job.catch(() => {}); ids.delete(key); }      // never before its own "before"
          const job = f.saves[call](...a); if (call === 'before') ids.set(key, { job, f }); value = await job; if (value?.keys) f.keys?.(value.keys);
        }
        answer({ value: value ?? null });
      } catch (e) { log(`goal wire ${m.call}: ${e.code ?? ''} ${e.message}`); if (e.code) f?.fail?.(e); answer({ error: { message: String(e.message).slice(0, 300), code: e.code ?? 'ERROR' } }); }
    },
    /** No "after" will come. Await this before the next try starts. A message that was still on its way is not heard. */
    async onExit() { gone = true; for (const [saves, ids] of open) await Promise.allSettled([...ids.values()].map(x => x.job)).then(() => saves.closeOpen()).catch(e => log(`closeOpen: ${e.message}`)); open.clear(); },
  };
}
/** Harness side. The same calls as a saves object, for one session. */
export function linkFor(sessionId, { port = process, limit = 60_000 } = {}) {
  const none = { error: { message: 'The app is gone', code: 'HOST' } };
  const waiting = port.strataGoals ??= (() => { const w = new Map(); port.on('message', m => { if (m?.type === 'strata/goal-ready') w.get(m.id)?.(m); }); port.on('disconnect', () => { for (const d of w.values()) d(none); }); return w; })();
  const send = (call, args) => new Promise((ok, no) => {
    const id = randomUUID(), done = m => { clearTimeout(timer); waiting.delete(id); if (m.error) no(Object.assign(Error(m.error.message), { code: m.error.code })); else ok(m.value); }, timer = setTimeout(() => done({ error: { message: `no answer in ${limit} ms`, code: 'TIME' } }), limit);
    waiting.set(id, done); port.send({ type: 'strata/goal', id, sessionId, call, args }, e => { if (e) done(none); });
  });
  const api = Object.fromEntries(Object.keys(CALLS).map(c => [c, (...args) => send(c, args)]));
  /** A "before" or the first touch without an answer in time is closed again: the saves work in order, so this comes behind it. The tool did not run: what is written now is the person's. */
  return { ...api, tell: (fact, data = null) => send(fact, [data]), before: id => api.before(id).catch(e => { api.after(id).catch(() => {}); throw e; }),
    touch: (path, done, who) => api.touch(path, done, who).catch(e => { if (!done) api.touch(path, true, 'person').catch(() => {}); throw e; }) };
}
