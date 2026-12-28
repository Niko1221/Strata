/**
 * One worker (project-saves.mjs) for each folder in which goals work, the acts of goal-checkpoint.mjs, and what the loop (goal-chain.mjs) and the page need around them.
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, readdirSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { createCheckpoints, NO_SAVE } from './goal-checkpoint.mjs';
import { quote } from './goal-texts.mjs';
import { missed, placed, reason, spoken, wordOf } from './goal-view.mjs';
import { fail, openSaves } from './project-saves.mjs';
import { openText } from './text-diff.mjs';

const IDLE = 60_000, MONTH = 30 * 86_400_000, NAMES = 20, SHOW = 200_000, MOST = 200;      // NAMES: files that no version holds. SHOW: characters of a text for the page. MOST: goals in its list

/** The last move was a click of the person, and no goal has worked since. What he typed since stays. */
const undoable = run => !!run.clicked && Number.isInteger(run.before);
const listed = list => (list.length ? { files: list.slice(0, NAMES), more: Math.max(0, list.length - NAMES) } : null);
const base = folder => createHash('sha256').update(folder).digest('hex').slice(0, 16) + '.db';
/** The folders in which files with keys wait to go back (<file>.keys of project-saves.mjs): the app was killed in a look, or a program held one. After a month nobody waits for them. */
export function keysLeft(root, now = Date.now()) {
  const at = join(root, 'saves'), list = []; let names = []; try { names = readdirSync(at); } catch { /* no goal yet */ }
  for (const f of names) if (/^[0-9a-f]{16}\.db\.keys(?:\.new|\.damaged-\d+)?$/.test(f)) try {
    const file = join(at, f); if (now - statSync(file).mtimeMs > MONTH || f.endsWith('.new')) { unlinkSync(file); continue; }
    const { folder } = f.endsWith('.keys') ? JSON.parse(readFileSync(file, 'utf8')) : {}; if (typeof folder === 'string' && f === base(folder) + '.keys') list.push(folder);
  } catch { /* held or damaged: the next opening of the folder sees to it */ }
  return list;
}
/** For a start without goals. */
export async function keysBack(root, log = () => {}) {
  for (const folder of keysLeft(root)) { const s = openSaves(join(root, 'saves', base(folder)), folder); try { await s.ready; } catch (e) { log(`goals · ${e.message}`); } await s.close().catch(() => {}); }
}
/** works(folder) = something of the chain needs it open, closed(path) = the model may not read it. */
export function createPoints({ root, rows, works = () => false, closed = () => false, now = Date.now, log = () => {}, options = {}, idle = IDLE }) {
  const open = new Map(), closing = new Set(), changes = join(dirname(root), 'goal-changes');
  const said = e => log(`goals · ${e.message}`), shut = (folder, x = open.get(folder), heard = () => {}) => {
    if (open.get(folder) === x) open.delete(folder);
    if (!x) return Promise.resolve();
    const done = x.saves.close().catch(heard).finally(() => closing.delete(done));
    closing.add(done);
    return done;
  };
  const of = folder => {
    let x = open.get(folder); if (x) { x.used = now(); return x.saves; }
    x = { saves: openSaves(join(root, 'saves', base(folder)), folder, options), used: now(), fit: new Set() }; open.set(folder, x);
    x.saves.ready.catch(() => shut(folder, x)); return x.saves;      // in use, or no project: asked anew the next time
  };
  const commit = (run, ...more) => { if (run.dropped) throw new Error('The chat was deleted.'); rows.commit(run, ...more); }, acts = createCheckpoints({ now, saves: of, rows: { ...rows, commit } });
  /**
   * run.maybe = files that went back although the person may have saved them while a command of a goal ran, until he brings them back (n is null) or their text is there again. The act is done: what cannot be written now, the next write of the run has.
   * run.left = what no version holds, each with its reason, made anew after each act: a folder can grow too big later, or fit again.
   */
  const named = act => async (run, ...a) => {
    const r = await act(run, ...a); if (r?.ok === false) return r;
    try {
      const s = of(run.folder), left = await s.missing().then(listed).catch(() => run.left ?? null), had = new Set(run.maybe), done = new Set(r?.done), told = JSON.stringify(left) !== JSON.stringify(run.left ?? null); if (told) run.left = left; const keys = await s.keys().catch(() => []); if (keys.length) { run.keys = [...new Set([...(run.keys ?? []), ...keys])]; commit(run); await s.keys(keys); }
      if (done.size) {
        const texts = (await s.replaced()).filter(x => x.maybe && (done.has(x.path) && r.n !== -1 ? r.n !== null : had.has(x.path))), maybe = [...new Set(texts.map(x => x.path))].slice(0, 1000);
        if (maybe.length || had.size) run.maybe = maybe;
      }
      if (told || (done.size && (run.maybe?.length || had.size))) commit(run);
    } catch (e) { said(e); } return r;
  };
  const file = (goal, nth) => join(changes, `${goal.id}-${nth}.diff`), remove = keep => { try { for (const f of readdirSync(changes)) if (!keep.some(id => f.startsWith(id))) unlinkSync(join(changes, f)); } catch { /* none, or held: the next time */ } };
  remove([]); for (const folder of keysLeft(root, now())) of(folder);
  // Versions of deleted chats go after a month. A folder may hold 500 MB of them.
  if (!rows.failed) try { const have = new Set(rows.runs(false).map(r => base(r.folder))), at = join(root, 'saves'); for (const f of readdirSync(at)) if (/^[0-9a-f]{16}\.db$/.test(f) && !have.has(f) && now() - statSync(join(at, f)).mtimeMs > MONTH) unlinkSync(join(at, f)); } catch { /* none, or held: at the next start */ }
  /** Also when only the page asked for its versions. */
  const rest = setInterval(() => { for (const [folder, x] of open) if (works(folder)) x.used = now(); else if (now() - x.used > idle) shut(folder, x, said); }, idle); rest.unref();
  return {
    ...Object.fromEntries(Object.entries(acts).map(([k, act]) => [k, named(act)])), of, changes, path: goal => file(goal, goal.tries.length),
    /** For the start card: why = this folder cannot be saved, left = what is left out. Undefined = the count takes longer than two seconds. */
    fit(folder) {
      return Promise.race([of(folder).fit().then(l => ({ why: null, left: listed(l) }), e => ({ why: NO_SAVE.includes(e.code) ? e.message : null, left: null })), new Promise(r => { setTimeout(r, 2000).unref(); })]);
    },
    start: run => named(Number.isInteger(run.base) ? acts.stand : acts.start)(run),
    /** Do rows and versions still belong together? Asked once for each opening of the folder. */
    async fits(run) { of(run.folder); const { fit } = open.get(run.folder); if (!fit.has(run.id) && await acts.fits(run)) fit.add(run.id); return fit.has(run.id); },
    /** What the app does by itself to the files that no version holds goes back too: a look, and the goal that it found. */
    hold: (run, g) => of(run.folder).holdSecrets(g.by === 'look' ? g.id : null),
    /** Not what a build writes. */
    async changed(run) { const s = of(run.folder); await s.ready; await s.look(); return (await s.compare(run.base)).some(d => !d.output); },
    /** Not what the person changed. */
    async touched(run) { const s = of(run.folder); await s.save(-2); return s.mine(run.base, -2); },
    /** The change of the try before, as a file for the model beside the closed folder of the app. It is made anew for each session: the person may have blocked a folder since. */
    tried(run, goal) {
      const n = goal.tries.length - 1, d = n > 0 && rows.diff(goal.id, n); if (!d) return;
      try { mkdirSync(changes, { recursive: true, mode: 0o700 }); writeFileSync(file(goal, n), openText(d.text, f => closed(join(run.folder, f)))); } catch (e) { said(e); }
    },
    remove,
    /** Three ways move the folder, all others are refused: to the start, to a version that is in it, and the last click undone. */
    leads(run, n) { if (n === -1 ? !undoable(run) : n !== run.startVersion && !placed(rows.goals(run.id), run.at).some(g => g.n === n && !g.gone)) throw fail('NO_VERSION', { n }); },
    /** They failed: opened anew the next time. */
    again: folder => shut(folder),
    opened: folder => open.get(folder)?.saves ?? null,
    /**
     * take = the version whose files lie in the folder and the one under it. When that is not kept there is no such button: it would take more than one goal back.
     * retry = not tried again yet. held = files that a going back waits for; while goals are open the bar says it.
     * more = further texts that may be of the person, older = goals that are not in the list; `whole` lists them all.
     * The goals are shown also when the versions cannot be read (`closed` says why), or when none is kept.
     */
    async list(run, whole = false) {
      let have = new Set(), texts = [], more = 0, closed = null;
      if (Number.isInteger(run.base)) try {
        const s = of(run.folder); have = new Set((await s.versions()).map(v => v.n));
        const all = (await s.replaced()).sort((a, b) => b.maybe - a.maybe); texts = whole ? all : all.slice(0, 40); more = all.slice(texts.length).filter(r => r.maybe).length;
      } catch (e) { closed = e.message; }
      const ended = placed(rows.goals(run.id), run.at).filter(g => g.endedAt && g.state !== 'dropped'), top = have.has(run.at) && ended.find(g => g.n === run.at), goals = ended.filter((g, i) => whole || i >= ended.length - MOST || have.has(g.n) || wordOf(g) === 'needs you');
      return { at: run.at ?? null, start: have.has(run.startVersion) ? run.startVersion : null, undo: undoable(run) && have.has(-1), take: top && have.has(top.under) ? { n: top.n, to: top.under } : null, closed, held: run.goal || run.list?.length ? null : run.held ?? null, kept: run.kept ?? [], keys: run.keys ?? [], left: run.left ?? null, replaced: texts, more, older: ended.length - goals.length,
        goals: goals.map(g => ({ seq: g.seq, by: g.by, of: ended.find(p => p.id === g.of)?.seq, text: quote(g.text, 160), word: wordOf(g), label: g.label ?? null, why: g.why ?? null, said: g.why ? [reason(g.why)] : [], note: quote(spoken(g), 300), keys: g.keys, gone: g.gone, n: g.n, back: have.has(g.n), retry: missed(g), files: g.files, unrun: g.unrun ?? [], at: g.endedAt })) };
    },
    async text(run, id) { const b = Buffer.from(await of(run.folder).text(id)); return b.subarray(0, 8000).includes(0) ? `(not text, ${b.length} bytes)` : b.toString('utf8').slice(0, SHOW); },
    change(run, seq) { const g = rows.goals(run.id).find(x => x.seq === seq), d = g && rows.diff(g.id, g.tries.length); if (g && !d && (g.n || g.aside)) throw new Error('This text is not kept any more.'); return d?.text ?? null; },      // only the newest stay (goal-rows.mjs)
    close() { clearInterval(rest); for (const folder of open.keys()) shut(folder); return Promise.all([...closing]); },
  };
}
