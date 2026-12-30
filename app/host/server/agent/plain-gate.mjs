/**
 * The gate of a goal without saves. Same questions as openGate (goal-gate.mjs), fewer facts: the app knows which files the file tools wrote and that a
 * command ran, but not what the files held before. So nothing goes back, "bent" is not asked, and the best word is "Please look" with what was seen.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { isTestSide } from './check-runner.mjs';
import { altered, asking, broken, checked, leftover, ownCommand, passNow, progress, UNSURE, unreadable, untouched, worsened } from './goal-gate.mjs';

/** Stands in for the saves: `after` gets the call, nobody looks at the folder. */
export function plainSaves() {
  const files = new Set(); let shell = false;
  return { plain: true, ready: Promise.resolve(), files, get shell() { return shell; },
    async before() {},
    async after(id, call) { if (!call || call.failed) return []; if (call.path) { files.add(call.path); return [call.path]; } shell = true; return ['?']; } };
}

export function openPlainGate({ saves, root, goal, old = [], run }) {
  const ask = asking(run), did = () => saves.files.size > 0 || saves.shell, list = () => [...saves.files].map(path => ({ path }));
  const read = f => { try { return readFileSync(join(root, f), 'utf8'); } catch { return null; } };
  async function claim() {
    const told = goal.said ??= new Set(), once = k => !told.has(k) && told.add(k), before = goal.before;
    if (!did()) return (await untouched(goal, ask, root)).no;
    const tests = [...saves.files].filter(f => isTestSide(f, read(f)) && existsSync(join(root, f))), own = ownCommand(tests, read), { out, r, blind, cmp } = await checked(goal, own, ask, root, once), mine = !goal.command || blind; if (out) return out;
    const gone = [], rest = await broken(old, goal, ask, root, gone) ?? leftover(r, cmp, once); if (rest) return rest;
    const odd = r ? null : await unreadable([...saves.files], read, () => null, ask, root); if (odd && once('syntax')) return { no: 'syntax', data: odd };
    const touched = [...saves.files].find(f => isTestSide(f, read(f))), fixed = !mine && before?.state === 'failed' && (r?.state === 'passed' || cmp.better.length > 0);
    const unseen = !saves.files.size && !fixed; if (unseen && once('unseen')) return { no: 'unseen' };      // only commands ran, and nothing shows that they changed something
    return { ok: true, label: 'look', files: list(), own, fixed: fixed ? cmp.better : [], still: r?.state === 'failed' ? r.failed : [],
      why: (goal.command && touched ? `The goal wrote in a test file: ${touched}. ` : '') + (goal.moved?.length ? altered(goal.moved[0]) : odd ? `${odd.file} cannot be read by its program: ${odd.first}` : gone[0] ?? (cmp?.doubt.length ? `${UNSURE}: ${cmp.doubt[0]}` : null) ?? r?.warn?.[0] ?? (r?.state === 'failed' && !fixed ? `Still red, as before: ${r.first}` : fixed ? (cmp.better.length ? passNow(cmp.better) : `\`${goal.command}\` failed and passes now`)
        : r && mine ? `Its own test passes: ${tests[0]}` : r && before?.state === 'passed' ? `\`${goal.command}\` was green before and is green now. It does not show the goal.` : r ? 'The check passes. Nothing shows that it failed before.' : blind ? `The check could not run: ${blind}` : unseen ? 'Only commands ran. The app saw no changed file.' : 'Nothing checked it.')) };
  }
  async function sum(last = null, { full = false } = {}) {
    if (!did()) return { files: [], worse: null, progress: false };
    const w = await broken(old, goal, ask, root, []) ?? worsened(goal.before, last), p = progress(goal.level ?? goal.before, last, { full, stand: goal.stand });
    return { files: list(), worse: w, progress: !w && p.progress, stand: p.stand };
  }
  return { claim, sum };
}
