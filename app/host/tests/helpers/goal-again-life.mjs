// One life of an app that looks at each reached goal once more (goal-better-crash.test.mjs): the real loop, rows, acts and saves; the model is a play. It ends when the list is done, or in the middle.
//   node goal-again-life.mjs <folder> <goals>      KILL_AT=<n>: the process ends at the n-th place where the power can go. SEED: in the looks and in the repairs the person or the power comes in between
import { appendFileSync, existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { sleep, world } from './goal-versions-rig.mjs';

const [base, total] = [process.argv[2], Number(process.argv[3])], at = Number(process.env.KILL_AT || 0), seed = Number(process.env.SEED || 0), die = () => process.kill(process.pid, 'SIGKILL'), notes = join(base, 'did.txt'); let hits = 0, L = null, away = false, skipped = 0; const jobs = [];
const lines = () => (existsSync(notes) ? readFileSync(notes, 'utf8').trim().split('\n') : []), note = name => appendFileSync(notes, name + '\n'), random = s => { const x = Math.sin([...s].reduce((a, c) => a * 31 + c.charCodeAt(0), seed) % 1e6) * 10000; return x - Math.floor(x); };
/** x-die: the power goes a moment behind the act. wait-x: the session of the look breaks first, so nothing works when the act comes. close: a normal end of the app. */
export const ACTS = ['kill', 'pause', 'stop', 'mode', 'version', 'typed', 'clear', 'clear-die', 'pause-die', 'close', 'delete', 'wait-pause', 'wait-clear', 'wait-mode', 'wait-clear-die', 'wait-close'];
/** What a look tried out is gone. */
const clean = where => { if (L.get('a.txt') !== 'v0' || L.get('junk.txt')) note(`DIRTY ${where}: ${L.get('a.txt')} ${L.get('junk.txt')}`); };
/** Somebody comes in between, at most once at each place. What it gives is the end of the session. */
async function between(place) {
  if (!seed || random(place) > 0.6 || lines().some(l => l.startsWith(place + ' '))) return false; const act = ACTS[Math.floor(random(place + '!') * ACTS.length)]; note(`${place} ${act}`);
  const [first, ...more] = act.split('-'), cut = { end: 'stopped' }, soon = () => setTimeout(die, Math.floor(random(place + '?') * 300));
  if (first === 'wait') { away = true; setTimeout(() => { const [next, last] = more; if (next === 'close') void close(place); else if (next === 'mode') L.chain.mode('c', 'manual'); else L.say(next); if (last) soon(); else setTimeout(() => { away = false; }, 50); }, 60); return { end: 'broken', by: 'app', why: 'gone' }; }
  if (more.length) { L.say(first); soon(); return cut; } if (act === 'close') { void close(place); return cut; } if (act === 'delete') { jobs.push(L.chain.discard('c').then(() => clean('delete ' + place))); return cut; }
  if (act === 'kill') die(); else if (act === 'pause') void L.chain.pause('c'); else if (act === 'stop') L.say('stop'); else if (act === 'mode') L.chain.mode('c', 'manual'); else if (act === 'clear') L.say('clear');
  else if (act === 'version') void L.chain.page('back', { chatId: 'c', n: L.run().at }).catch(e => note('refused ' + e.message)); else { L.say(`goal ${total + lines().filter(l => l.endsWith(' typed')).length - 1}`); return false; }
  while (act === 'version' && L.run().state !== 'paused') await sleep(1); return cut;      // the click has to look at the versions first
}
/** Its limit is far away: a busy computer is no fault. Where only a repair is open, there is nothing to take back. */
const close = async place => { const looks = L.chain.goalOf('c')?.look != null; await L.chain.home(20_000); if (looks) clean('close ' + place); die(); };
/** What the looks at goal i bring: 0 nothing, 1 and 3 a find that is repaired, 2 one that is not. */
async function play(S, o) {
  let cut; const of = o.goal.of && L.chain.rows.goal(o.goal.of), i = Number((of || o.goal).text.split(' ')[1]);
  if (o.goal.start == null && !of) clean(o.goal.text); if (o.look) {
    if (o.goal.start == null) clean(`look at ${i}`);
    const nth = 1, finds = Math.min(1, i % 4), file = `tests/t${i}-${nth}.test.txt`; if (!o.goal.start) o.onCall('start', { before: null, old: [], green: [] });
    await S.write('junk.txt', 'junk'); await S.write('a.txt', 'tried out'); if ((cut = await between(`look ${i} ${nth}`))) return cut; if (nth > finds) { note(`met ${i}`); return S.fail('nothing', { note: null }); }
    await S.write(file, 'red'); const r = await o.onCall('clear', { keep: file }); if (!r.ok) throw new Error('held'); o.onCall('end', { label: 'found', found: { goal: `find ${i} ${nth}`, check: `node ${file}`, before: { state: 'failed', key: `k${i}${nth}` }, nameOnly: false } }); return { end: 'ended', phase: 'complete', ...o.goal.result };
  }
  if (!of) { if (L.run().opts.mode === 'manual') note(`look ${i} 1 mode`); await S.write(`g${i}.txt`, `${i}`); return S.done(); }
  await S.write('a.txt', 'half'); if ((cut = await between(`repair ${o.goal.text}`))) return cut; if (i % 4 === 2) return S.fail('same-failure'); await S.write('a.txt', 'v0'); await S.write(`f${i}-${o.goal.text.split(' ')[2]}.txt`, 'mended'); return S.done({ label: 'own' });
}
L = world({ after() {} }, play, { base, again: true, ready: () => (away ? 'Waiting for the model' : null), files: existsSync(notes) ? {} : { 'a.txt': 'v0' }, now: () => Date.now() + skipped, point: () => { if (++hits === at) die(); } }); if (!existsSync(notes)) note('open');
const wanted = () => Array.from({ length: total + lines().filter(l => l.endsWith(' typed')).length }, (_, i) => i).filter(i => !L.get(`g${i}.txt`)), begin = () => L.say(wanted().map((i, k) => `${k + 1}. goal ${i}`).join('\n').replace(/^1\. (.*)$/, '$1'));
if (!L.run() && !L.chain.rows.runs(false).length) begin(); else L.chain.start(0);
for (const end = Date.now() + 100_000; ;) {
  const r = L.run(); if (!r) { if (!wanted().length) break; await sleep(100); try { begin(); } catch (e) { if (Date.now() > end) throw e; } continue; }
  if (r.state === 'done' && !r.op) break; if (Date.now() > end || (r.state === 'paused' && !/^You /.test(r.why))) { console.log(JSON.stringify({ stuck: r, logs: L.logs.slice(-5) })); process.exit(3); }
  if (r.state === 'paused' && !L.chain.working()) try { L.chain.resume('c'); } catch { /* it still moves */ } await L.chain.tick(); if (!away && r.waitUntil > Date.now() + skipped) skipped = r.waitUntil - Date.now(); if (r.opts.mode === 'manual' && !L.chain.goalOf('c')) L.chain.mode('c', 'bypass'); await sleep(1);
}
for (const end = Date.now() + 20_000; Date.now() < end && L.chain.rows.runs(false).some(r => r.op || r.tidy);) await sleep(20); await Promise.all(jobs); await sleep(300); const files = Object.fromEntries(readdirSync(L.dir, { recursive: true }).map(f => String(f).replaceAll('\\', '/')).filter(f => /\.\w+$/.test(f)).map(f => [f, L.get(f)])), goals = [];
for (const run of L.chain.rows.runs(false)) goals.push(...(await L.points.list({ ...run, base: null })).goals.map(g => ({ ...g, all: L.chain.rows.goals(run.id).length })));
console.log(JSON.stringify({ files, hits, did: lines(), goals: goals.map(g => [g.text, g.word, g.why]), looks: L.chain.rows.runs(false).flatMap(r => L.chain.rows.goals(r.id)).filter(g => g.look != null && g.state !== 'dropped').length, more: L.run()?.more ?? null })); await L.close(); process.exit(0);
