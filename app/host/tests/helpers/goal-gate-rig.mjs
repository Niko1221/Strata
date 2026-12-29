// One goal without a Harness and without a model: a real folder, real saves, real programs. For goal-gate.test.mjs and goal-gate-tricks.test.mjs.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join, relative } from 'node:path';
import { openSaves } from '../../server/agent/project-saves.mjs';
import { runCheck } from '../../server/agent/check-runner.mjs';
import { dropSide, nodeExec } from './node-exec.mjs';
import { openGate } from '../../server/agent/goal-gate.mjs';
process.env.PATH = dirname(process.execPath) + delimiter + process.env.PATH;

export const CMD = 'node --test', BAD = 'export const add = (a, b) => a - b;\n', GOOD = 'export const add = (a, b) => a + b;\n';
export const T = (name, a, b, want, f = 'add', from = 'calc') => `import test from 'node:test'; import assert from 'node:assert/strict'; import { ${f} } from '../src/${from}.mjs';\ntest('${name}', () => assert.equal(${f}(${a}, ${b}), ${want}));\n`;
export const OTHER = "import test from 'node:test';\ntest('other', () => {});\n";
export const red = { 'package.json': '{"type":"module"}', 'src/calc.mjs': BAD, 'tests/calc.test.mjs': T('adds', 1, 2, 3), 'tests/other.test.mjs': OTHER }, green = { ...red, 'src/calc.mjs': GOOD };
export const put = (ws, f, t) => { if (t === null) return unlinkSync(join(ws, f)); mkdirSync(dirname(join(ws, f)), { recursive: true }); writeFileSync(join(ws, f), t); };

/** The same program over the same files prints the same: started once for all cases of a test file. A start takes seconds on a busy PC. */
const starts = new Map(), once = root => o => {
  const files = readdirSync(root, { recursive: true, withFileTypes: true }).map(e => { const p = join(e.parentPath, e.name); return [relative(root, p), e.isFile() ? readFileSync(p, 'latin1') : e.isSymbolicLink() ? p : ''].join('\0'); }), k = JSON.stringify([o.argv, relative(root, o.cwd), files.sort()]);
  if (!starts.has(k)) starts.set(k, nodeExec(o)); return starts.get(k);
};

/**
 * files at the start, `work` of the goal, `byCheck` = written while a check runs, `mine` = what the person saves; then the answers of the gate for one or more claims, or sum().
 * `node --test` runs in one process, a third of the time. `apart` = started each time and with a process for each test file, for programs that see more than the files. `stale` = an old side folder of a program that has ended lies there already, and a young one of another window. `then` = work between the claims. Each claim opens a gate of its own, as the plugin does. `earlier` = work of an earlier goal, saved as version 2. `lay` stands in for the laying of a side folder. `more` = more facts of the goal, `after` = reads the files at the end (r.left).
 */
export async function goal({ files, cmd = CMD, all = true, old = [], own = false, person = true, earlier, work = {}, byCheck, mine = {}, claims = 1, sum = false, lay, gate = {}, start = null, answer = null, stale = false, apart = false, then = null, more = {}, after = () => null }) {
  const home = mkdtempSync(join(tmpdir(), 'g-')), ws = join(home, 'Projekt ü'), write = list => { for (const [f, x] of Object.entries(list)) put(ws, f, x); }; write(files);
  const saves = openSaves(join(home, 'd/x.db'), ws); await saves.ready; await saves.save(1); let base = 1; const ran = []; if (lay) saves.lay = lay; if (gate.spy) { const texts = saves.texts; saves.texts = async h => { const r = await texts(h); gate.spy(r.map(x => x[1])); return r; }; }
  if (earlier) { await saves.before('e'); write(earlier); await saves.after('e'); await saves.save(base = 2); }
  let before; const run = async (command, root, o = {}) => { ran.push([command, root === ws ? 'here' : 'side', root]); const real = c => runCheck({ command: apart ? c : c.replace(/\bnode --test(?= |$)/, 'node --test --test-isolation=none'), root, exec: apart ? nodeExec : once(root), ...(o.quick && { repeat: false }), ...(o.ms && { limitMs: o.ms }), ...(command === cmd && root === ws && { before }) }); return answer?.(command, root === ws, { ...o, read: f => readFileSync(join(root, f), 'utf8'), write }, real) ?? real(command); };
  before = start ?? (cmd ? await run(cmd, ws, { quick: true }) : null);
  const packs = new Map(await saves.packages()); await new Promise(r => setTimeout(r, 20));
  await saves.before('c'); write(work); await saves.after('c'); if (byCheck) { await saves.before('k'); write(byCheck); await saves.after('k', 'check'); } write(mine);
  const young = `side-1-${Date.now()}-0`; if (stale) for (const f of ['side-1-0/tools/old.lock', `${young}/a`, 'mine.txt']) put(home, 'side/' + f, 'x');
  const aim = { command: cmd, all, by: 'person', own, person, before, packs, ...more };
  const open = () => openGate({ saves, base, root: ws, work: join(home, 'side'), run, old: old.map(o => (typeof o === 'string' ? { command: o } : o)), goal: aim, ...gate });
  const t = Date.now(), out = []; ran.length = 0; let last;
  try { if (sum) { last = cmd ? await run(cmd, ws) : null; out.push(await open().sum(last)); } else for (let i = 0; i < claims; i++) { if (i && then) { await saves.before('t'); write(then); await saves.after('t'); } out.push(await open().claim()); }
    const ms = Date.now() - t; assert.deepEqual(existsSync(join(home, 'side')) ? readdirSync(join(home, 'side')) : [], stale ? ['mine.txt', young] : [], 'no side folder stays'); const r = out.at(-1); return Object.assign(r, { left: after(f => { try { return readFileSync(join(ws, f), 'utf8'); } catch { return null; } }), ms, runs: ran.length, ran, first: out[0], said: r.no ?? r.label ?? r.end });
  } finally { await saves.close(); dropSide(home); }
}
export const is = (name, want, spec, more) => test(`${want.padEnd(6)} ${name}`, async t => { const r = await goal(spec); assert.equal(r.said, want, JSON.stringify({ why: r.why, data: r.data?.first, doubt: r.doubt })); more?.(r); t.diagnostic(`${r.runs} runs, ${r.ms} ms. ${r.why ?? ''}`); });
