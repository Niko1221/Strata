// One life of a run: start, goal 1 reached, goal 2 fails once and is reached in its second try. It ends at step `at`, as if the power had gone. Lived again it goes on.
// As a program (KILL_AT=<n> node goal-checkpoint-life.mjs <folder>) the process is really killed there.
import fs from 'node:fs';
import { dirname, join } from 'node:path';
import { createCheckpoints } from '../server/agent/goal-checkpoint.mjs';
import { openRows as open9 } from '../server/agent/goal-rows.mjs';
import { Saves } from '../server/agent/project-saves.mjs';
export const openRows = (file, step) => { const r = open9(dirname(file), { point: p => step?.('rows ' + p) }); if (r.failed) throw Error(r.failed); return { ...r, commit: (run, goal, ...more) => r.commit(Object.assign(run, { chat: run.chat ?? 'c-' + run.id }), goal && Object.assign(goal, { run: goal.run ?? run.id, seq: goal.seq ?? (goal.seq = r.goals(run.id).length + 1) }), ...more) }; };

/** Gives the number of steps, or { killed: name of the step }. After the end no step is passed any more: nothing is committed. */
export async function live(base, at = 0, end = name => { throw Object.assign(Error('killed at ' + name), { killed: name }); }) {
  const root = join(base, 'Projekt ü'), put = (f, t) => fs.writeFileSync(join(root, f), t); let hits = 0, rows = null, saves = null; const step = name => { if (++hits >= at && at) end(name); };
  if (!fs.existsSync(root)) { fs.mkdirSync(root); put('a.txt', 'v0\n'); put('b.txt', 'v0\n'); put('mine.txt', 'mine\n'); }
  try {
    rows = openRows(join(base, 'runs.sqlite'), step); saves = new Saves(join(base, 'x.db'), root, { reserve: 0, step }); const C = createCheckpoints({ rows, saves: () => saves, step });
    const run = rows.run('r1') ?? { id: 'r1', folder: root }, get = (id, text) => rows.goal(id) ?? (() => { const g = { id, text, from: run.base, tries: [{}], state: 'working' }; rows.commit(run, g); return g; })();
    /** A command of the goal. After a kill it is done again: its files are the same. */
    const work = files => { saves.before('c'); for (const [f, t] of files) { put(f, t); step('wrote ' + f); } saves.after('c'); saves.save(-2, { note: 'claimed', pinned: [-2, run.base] }); step('claimed'); };
    await C.carry(run); await C.start(run); if (!await C.fits(run)) throw Error('the stores do not fit');
    const one = get('g1', 'goal 1'); if (one.state === 'working') { work([['a.txt', 'v1\n'], ['new.txt', 'made by goal 1\n']]); await C.reach(run, one, { state: 'reached', label: 'proved' }); }
    let two = get('g2', 'goal 2');
    if (two.state === 'working' && two.tries.length === 1) { work([['a.txt', 'wrong\n'], ['b.txt', 'wrong\n'], ['junk.txt', 'junk\n']]); put('mine.txt', 'typed during goal 2'); saves.look(); await C.takeBack(run, two, { tries: [{ end: 'steps' }, {}] }); two = rows.goal('g2'); }
    if (two.state === 'working') { work([['b.txt', 'v2\n']]); await C.reach(run, two, { state: 'reached', label: 'proved' }); }
    rows.close(); saves.close(); return { steps: hits };
  } catch (e) { rows?.close(); try { saves?.db.close(); } catch { /* closed */ } if (e.killed === undefined) throw e; return { killed: e.killed }; }
}
if (process.argv[1] && import.meta.filename === process.argv[1]) console.log('steps', (await live(process.argv[2], Number(process.env.KILL_AT || 0), name => { process.stderr.write(name); process.kill(process.pid, 'SIGKILL'); })).steps);
