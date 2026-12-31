/**
 * The acts of a run that need both stores, goal-rows.mjs and project-saves.mjs. First "op" goes into the run row, then the files move, then one transaction
 * writes the result. After a kill carry(run) repeats it: the saves do an act with one id once.
 *
 *   run.tidy = the run was cleared in a look: behind an open act, also one that was just beginning, what the look left goes back too.
 *   op = { id, do: 'reach' | 'back' | 'go' | 'found', goal, mine: [its files], n, aside, to, keep, set: {...goal fields}, run: {...run fields}, but: [], since }
 *   run.begin = the id of its start, once what was saved got lost: the act `<run> start` is done already.
 *   run.at = the version whose files lie in the folder. run.base = what a failed goal goes back to: that version, or the same with what the person changed since (stand). run.under = `at` when run.startVersion was saved.
 *   run.before, run.beforeAt = base (after a take back the set-aside state) and at before the last move: an undo (-1) goes there. run.clicked = that move was a click of the person, no undo, and no goal has worked since.
 *   run.kept = what did not go back, and why. Lost or changed files come first and stay named, so does a text of the person on top of what a look tried out (`trial`, until his next list).
 */
import { randomUUID } from 'node:crypto';
import { placed } from './goal-view.mjs';
import { fail } from './project-saves.mjs';

const HELD_MS = 600_000, SHOWN = 40;  // so long a held file is waited for; names in run.kept
export const NO_SAVE = ['TOO_MANY', 'TOO_BIG', 'NO_PROJECT'];
const LOST = ['DAMAGED', 'NO_VERSION'];

export function createCheckpoints({ rows, saves, now = Date.now, step = () => {} }) {
  const pins = (run, goal, ...more) => [...new Set([run.startVersion, run.began, run.first, run.base, run.before, goal?.from, ...(run.chosen ?? []), ...more].filter(Number.isInteger))];
  const did = (run, id) => [...(run.did ?? []).slice(-19), id], nums = async s => (await s.versions()).map(v => v.n), aside = async s => Math.min(-1000, ...await nums(s)) - 1;
  /** The disk first: when the write fails, the act is still open. */
  const write = (run, change, ...more) => { const next = { ...run, ...change }; rows.commit(next, ...more); Object.assign(run, next); };
  const intend = (run, op) => { write(run, { op: { id: randomUUID(), since: now(), ...op } }); step('op on disk'); };
  /** Asked first: an act that cannot be done would stay open for ever. */
  const need = async (s, n, ok = true) => { if (!ok || !(await nums(s)).includes(n)) throw fail('NO_VERSION', { n }); };
  /** Once more, with what the person changed since. */
  const claim = async run => { const s = saves(run.folder); await s.save(-2); step('claimed again'); return s; };

  /** Before the first goal. `{ unsaved }` = nothing can go back. */
  async function start(run) {
    if (Number.isInteger(run.startVersion)) return { n: run.startVersion };
    try {
      const s = saves(run.folder); await s.ready; const r = await s.save((await nums(s)).some(n => n >= 0) ? await aside(s) : 0, { id: run.begin ?? `${run.id} start`, pinned: pins(run) }); step('start saved');
      const at = run.at ?? r.n; write(run, { startVersion: r.n, base: r.n, at, under: at, unsaved: null }); return r;
    } catch (e) { if (!NO_SAVE.includes(e.code)) throw e; write(run, { startVersion: null, base: null, unsaved: { code: e.code, why: e.message } }); return { unsaved: run.unsaved }; }
  }
  /** Before a later goal. */
  async function stand(run) {
    const s = saves(run.folder); await s.look(); if (!(await s.compare(run.base)).length) return;
    const r = await s.save(await aside(s), { pinned: pins(run) }); step('start saved'); write(run, { base: r.n });
  }
  async function fits(run) { if (!Number.isInteger(run.base)) return true; const s = saves(run.folder); await s.ready; return (await nums(s)).includes(run.base); }

  /** The caller's goal gets the rows of now: his next write must not put old values back. */
  async function fresh(run, goal) { const r = await carry(run); if (r.ok && goal) Object.assign(goal, rows.goal(goal.id)); return r; }
  async function reach(run, goal, set, extra = {}) {
    const s = saves(run.folder); await need(s, -2); const n = goal.n ?? Math.max(0, rows.top(run.folder), ...await nums(s)) + 1;
    intend(run, { do: 'reach', goal: goal.id, mine: await s.mine(goal.from, -2), n, set, run: { first: run.first ?? n, at: n, ...extra } }); return fresh(run, goal);
  }
  /** Without a goal: the work of a look, its new test `keep` stays. */
  async function takeBack(run, goal, set, extra = {}, keep = null) {
    const s = await claim(run), n = goal || (await s.compare(run.base, -2)).some(d => d.path !== keep) ? await aside(s) : undefined;
    intend(run, { do: 'back', goal: goal?.id ?? null, mine: goal && await s.mine(goal.from, -2), aside: n, to: run.base, keep, set, run: { ...extra, before: n ?? run.base, beforeAt: run.at, clicked: false } }); return fresh(run, goal);
  }
  const clear = (run, keep = null, extra = {}) => takeBack(run, null, {}, extra, keep);
  /** The end of a look. A goal that it found starts with its test. The base stays: a going back removes the test too. */
  async function lookEnd(run, goal, extra = {}) {
    if (!goal) return clear(run, null, extra);
    intend(run, { do: 'found', fresh: goal, aside: await aside(await claim(run)), run: extra }); return carry(run);
  }
  /** To a version, -1 = undo. The same click (`id`) twice is one act. */
  async function goTo(run, n, { id = randomUUID() } = {}) {
    const same = { ok: true, keep: run.kept ?? [], again: true }; if (run.did?.includes(id)) return same;
    const s = saves(run.folder), back = n === -1; await s.ready; await need(s, n, !back || Number.isInteger(run.before));  // -1 can be that of an earlier run
    const base = back ? run.before : n, at = back ? run.beforeAt : n === run.startVersion ? run.under : n;
    if (n === run.base && at === run.at && !(await s.plan(n)).items.length) { write(run, { did: did(run, id) }); return same; }  // it stands there already: the undo stays
    intend(run, { id, do: 'go', to: n, run: { base, at, before: run.base, beforeAt: run.at, clicked: !back, chosen: back ? [] : [n] } }); return carry(run);
  }
  async function bring(run, text, { id = randomUUID() } = {}) { const s = saves(run.folder); await s.ready; return s.bring(text, { key: id }); }

  /** Not ok = a file is held: call again. `leave` = the person goes elsewhere: no waiting, a lost version does not hold him. */
  async function carry(run, leave = false) {
    let op = run.op, r = { ok: true, keep: [] }; if (!op) return run.tidy ? takeBack(run, null, {}, { tidy: false }) : r;
    const s = saves(run.folder), goal = op.goal ? rows.goal(op.goal) : null, over = placed(rows.goals(run.id), run.at).filter(g => g.gone).map(g => g.n); await s.ready;
    const pinned = pins(run, goal, op.to, op.aside, op.n), named = (n, id = op.id) => s.promote(-2, n, { id, pinned, over });
    if (op.do === 'found') {
      await named(op.aside); step('files done');
      write(run, { ...op.run, op: null }, { ...op.fresh, from: op.aside }); step('rows done'); return r;
    }
    const reached = op.do === 'reach', click = op.do === 'go';
    if (reached) await named(op.n);
    else {
      const back = () => s.restore(op.to, { id: op.id, pinned, but: [op.keep, ...(op.but ?? [])].filter(Boolean) });
      if (op.aside) { await named(op.aside, `${op.id} aside`); step('set aside'); }
      try {
        r = await back();
        if (!r.ok && (leave || Math.abs(now() - op.since) >= HELD_MS)) { op = { ...op, but: [...new Set([...(op.but ?? []), ...r.locked])] }; write(run, { op }); r = await s.giveUp() ?? await back(); }
      } catch (e) {
        if (leave && LOST.includes(e.code)) { const { at, before, beforeAt, clicked, ...rest } = op.run; op = { ...op, run: rest }; r = { ok: true, keep: [] }; }  // nothing went back: the undo stays
        else { if (click && await s.resume() === null) write(run, { op: null }); throw e; }  // no file has moved: the click did nothing
      }
      if (!r.ok) { if (click && run.endedAt && await s.resume() === null) write(run, { op: null }); return r; }  // cleared goals: nobody waits for the file, and no later click may do it
    }
    step('files done');
    const n = reached ? op.n : op.aside; let diff = null, kept = run.kept ?? [];
    if (goal && n) { diff = { goal: goal.id, try: goal.tries.length, n }; try { diff.text = await s.diff(goal.from, n, op.mine); } catch (e) { if (!LOST.includes(e.code)) throw e; diff.text = e.message; } }
    step('diff read');
    if (goal) Object.assign(goal, op.set, reached ? { n } : { aside: n });
    if (!reached) {
      const had = new Set(r.keep.map(k => k.path)), rank = k => (k.lost ? 0 : k.changed ? 1 : k.why === 'yours' && !k.mixed && !k.trial ? 3 : 2);
      const trial = k => k.why === 'yours' && ((!goal && !click && k.mixed) || kept.some(x => x.trial && x.path === k.path));
      kept = [...kept.filter(k => (k.lost || k.changed || k.trial) && !had.has(k.path)), ...r.keep.filter(k => k.path !== op.keep).map(k => (trial(k) ? { ...k, trial: true } : k))].sort((a, b) => rank(a) - rank(b));
      if (kept.length > SHOWN) kept = [...kept.slice(0, SHOWN), { why: 'more', more: kept.length - SHOWN }];
    }
    write(run, { base: reached ? n : op.to, ...op.run, op: null, did: did(run, op.id), kept }, goal, diff); step('rows done'); return r;
  }
  const last = new Map(), turn = act => (run, ...args) => { const job = (last.get(run.id) ?? Promise.resolve()).then(() => act(run, ...args)), end = job.catch(() => {}).then(() => { if (last.get(run.id) === end) last.delete(run.id); }); last.set(run.id, end); return job; };
  /** An open act is ended first, before a click (`leave`) without waiting for held files. The same click again is that open one: its undo stays. */
  const next = (act, leave = false) => turn(async (run, goal, ...args) => {
    const { op } = run;
    if (op) { const r = await (leave ? carry(run, true) : fresh(run, goal?.id && goal)); if (!r.ok || (act === goTo && op.do === 'go' && op.to === goal)) return r; }
    return act(run, goal, ...args);
  });
  return { start: turn(start), stand: next(stand), fits, reach: next(reach), takeBack: next(takeBack), clear: next(clear), lookEnd: next(lookEnd), goTo: next(goTo, true), bring: next(bring, true), carry: turn(run => carry(run)) };
}
