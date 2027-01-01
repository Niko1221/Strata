// One life of an app that looks for improvements (goal-better-crash.test.mjs): the real loop, rows, acts and saves; the model is a play. It ends when so many looks are done, or in the middle.
//   node goal-better-life.mjs <folder> <looks>      KILL_AT=<n>: the process ends at the n-th place where the power can go. SEED: it ends at random moments
import { appendFileSync, existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { sleep, world } from './goal-versions-rig.mjs';

const [base, total] = [process.argv[2], Number(process.argv[3])], at = Number(process.env.KILL_AT || 0), seed = Number(process.env.SEED || 0), die = () => process.kill(process.pid, 'SIGKILL'); let hits = 0, L = null;
const had = name => { const f = join(base, 'did.txt'), all = existsSync(f) ? readFileSync(f, 'utf8').split('\n') : []; if (all.includes(name)) return true; appendFileSync(f, name + '\n'); return false; }, random = i => { const x = Math.sin(i * 7919 + seed * 104729) * 10000; return x - Math.floor(x); };
/** What the i-th look brings: 0 nothing, 1 and 4 a goal that is reached, 2 one that breaks the project, 3 one that nothing proves. */
const WAY = [0, 1, 2, 4, 3, 0, 1, 2];
async function play(S, o) {
  if (seed && random(o.goal.seq * 31 + (o.look?.angle ?? 0)) < 0.15 && !had(`kill ${o.goal.seq} ${o.look?.angle}`)) setTimeout(die, random(o.goal.seq) * 100);
  if (o.look) {
    const i = o.look.angle, way = i < total ? WAY[i % WAY.length] : 0, file = `tests/t${i}.test.txt`; if (!o.goal.start) o.onCall('start', { before: null, old: [], green: [] });
    if (i % 5 === 3 && !had(`typed ${i}`)) L.put('mine.txt', `typed ${i}`); await S.write('junk.txt', 'junk'); await S.write('a.txt', 'tried out'); if (!way) return S.fail('none', { note: null });
    await S.write(file, 'red'); const r = await o.onCall('clear', { keep: file }); if (!r.ok) throw new Error('held'); o.onCall('end', { label: 'found', found: { goal: `way ${way} of ${i}`, check: `node ${file}`, before: { state: 'failed', key: 'k' + i }, nameOnly: false } });
    return { end: 'ended', phase: 'complete', ...o.goal.result };
  }
  const [, way, , i] = o.goal.text.split(' '); if (o.goal.by !== 'look') { await S.write('all.txt', 'start\n'); return S.done(); } await S.sh(() => { L.put('sub/junk.txt', 'x'); L.put('a.txt', 'half'); });
  if (way === '2') return S.fail('same-failure'); if (way === '3') return S.fail('unproved', { note: 'An old test was changed: tests/a.mjs' }); await S.sh(() => { L.del('sub/junk.txt'); L.put('a.txt', 'v0'); }); await S.write('all.txt', [...new Set([...L.get('all.txt').trim().split('\n'), i])].join('\n') + '\n'); return S.done({ label: 'own' });      // a session that is taken up again finds its line
}
L = world({ after() {} }, play, { base, files: existsSync(join(base, 'did.txt')) ? {} : { 'a.txt': 'v0' }, now: Date.now, point: () => { if (++hits === at) die(); } });
if (!L.run() && !L.chain.rows.runs(false).length) L.say('continuous start'); else L.chain.start(0); appendFileSync(join(base, 'did.txt'), 'open\n');
for (const end = Date.now() + 100_000; ;) {
  const r = L.run(); if (r?.state === 'resting' && !r.op) { if ((r.angle ?? 0) >= total) break; await L.chain.page('look', { chatId: 'c' }); } if (Date.now() > end || r?.state === 'paused' || r?.state === 'done') { console.log(JSON.stringify({ stuck: r, logs: L.logs.slice(-5) })); process.exit(3); } await L.chain.tick(); await sleep(1);
}
const run = L.run(), goals = L.chain.rows.goals(run.id), files = Object.fromEntries(readdirSync(L.dir, { recursive: true }).map(f => String(f).replaceAll('\\', '/')).filter(f => /\.\w+$/.test(f)).map(f => [f, L.get(f)]));
console.log(JSON.stringify({ files, hits, op: run.op, looks: run.angle, ways: WAY, checks: run.checks.map(c => c.by), goals: goals.map(g => [g.text, g.state, g.n, g.end]) })); await L.close(); process.exit(0);
