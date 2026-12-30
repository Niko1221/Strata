// One life of a run with looks: goal 1 reached, look 1 finds a goal that fails, look 2 is empty, look 3 finds a goal that is reached.
// KILL_AT=<n> kills this process at the n-th step. Started again it goes on, as the host does: carry(), then a look that has no end is taken back and done again.
import fs from 'node:fs';
import { join } from 'node:path';
import { Saves } from '../../server/agent/project-saves.mjs';
import { createCheckpoints } from '../../server/agent/goal-checkpoint.mjs';
import { openRows as open9 } from '../../server/agent/goal-rows.mjs';
import { dirname } from 'node:path';
const openRows = (file, step) => { const r = open9(dirname(file), { point: p => step?.('rows ' + p) }), putRun = r.putRun; if (r.failed) throw Error(r.failed); return { ...r, commit: (run, goal, ...more) => r.commit(Object.assign(run, { chat: run.chat ?? 'c-' + run.id }), goal && Object.assign(goal, { run: goal.run ?? run.id, seq: goal.seq ?? (goal.seq = r.goals(run.id).length + 1) }), ...more) }; };
const base = process.argv[2], at = Number(process.env.KILL_AT || 0), root = join(base, 'Projekt ü'), put = (f, t) => { const p = join(root, f); fs.mkdirSync(join(p, '..'), { recursive: true }); fs.writeFileSync(p, t); }; let hits = 0;
const step = name => { if (++hits === at) { process.stderr.write(name); process.kill(process.pid, 'SIGKILL'); } };
if (!fs.existsSync(root)) { fs.mkdirSync(root); put('a.txt', 'v0\n'); put('mine.txt', 'mine\n'); }
const rows = openRows(join(base, 'runs.sqlite'), step), saves = new Saves(join(base, 'x.db'), root, { reserve: 0, step }), C = createCheckpoints({ rows, saves: () => saves, step });
const run = rows.run('r1') ?? { id: 'r1', folder: root, turn: 0 };
const work = files => { saves.before('c'); for (const [f, t] of files) { put(f, t); step('wrote ' + f); } saves.after('c'); };
const claim = goal => { saves.save(-2, { note: 'claimed', pinned: [-2, run.base, goal.from] }); step('claimed'); };
const goal = (id, by) => ({ id, text: id, by, from: run.base, tries: [{}], state: 'working' });
await C.carry(run); await C.start(run); if (!await C.fits(run)) throw Error('the stores do not fit');
const turn = async (n, what) => { if (run.turn === n) await what(); };
const drop = async keep => { if (!(await C.clear(run, keep)).ok) throw Error('held'); };
await turn(0, async () => { let g = rows.goal('g1'); if (!g) { g = goal('g1', 'person'); rows.commit(run, g); } work([['a.txt', 'v1\n']]); claim(g); await C.reach(run, g, { state: 'reached' }, { turn: 1 }); });
await turn(1, async () => { await drop(); work([['tests/b.test.txt', 'red\n'], ['junk.txt', 'junk\n']]); await drop('tests/b.test.txt'); await C.lookEnd(run, goal('g2', 'look'), { turn: 2, looks: 0 }); });
await turn(2, async () => { const g = rows.goal('g2'); work([['a.txt', 'wrong\n'], ['tests/b.test.txt', 'bent\n']]); put('mine.txt', 'typed during goal 2'); saves.look(); await C.takeBack(run, g, { state: 'parked' }, { turn: 3, looks: 1 }); });
await turn(3, async () => { await drop(); work([['tests/c.test.txt', 'green lie\n'], ['a.txt', 'left over\n']]); await C.lookEnd(run, null, { turn: 4, looks: 2 }); });
await turn(4, async () => { await drop(); work([['tests/d.test.txt', 'red\n']]); await C.lookEnd(run, goal('g3', 'look'), { turn: 5 }); });
await turn(5, async () => { const g = rows.goal('g3'); work([['a.txt', 'v2\n']]); claim(g); await C.reach(run, g, { state: 'reached' }, { turn: 6, looks: 0 }); });
console.log('steps', hits); rows.close(); saves.close();
