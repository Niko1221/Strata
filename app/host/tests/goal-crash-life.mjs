// One life of an app that works through many goals (goal-crash.test.mjs). It ends when all are done, or in the middle: every tenth goal brings an accident.
//   node goal-crash-life.mjs <folder> <goals>
import { appendFileSync, existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { hold, sleep, world } from './helpers/goal-versions-rig.mjs';

const [base, total] = [process.argv[2], Number(process.argv[3])], had = name => { const f = join(base, 'did.txt'), all = existsSync(f) ? readFileSync(f, 'utf8').split('\n') : []; if (all.includes(name)) return true; appendFileSync(f, name + '\n'); return false; };
const windows = process.platform === 'win32', seed = Number(process.env.SEED || 1), random = i => { const x = Math.sin(i * 7919 + seed * 104729) * 10000; return x - Math.floor(x); };
let L = null; const after = [];
async function play(S, o) {
  const i = Number(o.goal.text.split(' ')[1]), fault = i % 10 === 0 ? ['host', 'harness', 'held', 'person'][(i / 10) % 4] : null, bad = i % 5 === 0, file = `f${i % 7}.txt`;      // goals with an accident are not reached: their work has to go back whatever happens
  if (fault === 'host' && !had(`kill ${i}`)) setTimeout(() => process.kill(process.pid, 'SIGKILL'), random(i) * 120);      // in the session, in the act behind it, or in the next goal
  if ((fault === 'person' || fault === 'host') && !had(`typed ${i}`)) L.put(`mine${i % 3}.txt`, `typed during goal ${i}`);
  if (bad) for (const k of 'abcdef') await S.write(`bad${i}${k}.txt`, 'rubbish');      // files that no later goal writes over: one that stays is seen at the end
  await S.write(file, `goal ${i}`); await S.sh(async () => { L.put('sub/new' + (i % 4) + '.txt', `goal ${i}`); if (bad) L.put('junk.txt', String(i)); });
  if (bad) { await S.write(`mine${i % 3}.txt`, 'rubbish'); await S.write('all.txt', 'rubbish'); }
  if (fault === 'harness' && !had(`end ${i}`)) { await S.link.before('open'); L.put(file, 'half'); await S.host.onExit(); return { end: 'broken', by: 'process', reached: true, why: 'The agent process stopped.' }; }
  if (fault === 'held' && windows && !had(`held ${i}`)) { const free = await hold(join(L.dir, file)); after.push(sleep(400).then(free)); }
  if (bad) return S.fail(i % 3 ? 'same-failure' : 'idle');
  if (i % 7 === 3 && o.goal.part === 1) return S.fail('steps-used', { progress: true });
  const all = L.get('all.txt') ?? ''; if (!all.endsWith(`${i}\n`)) await S.write('all.txt', `${all}${i}\n`); return S.done();      // killed between this line and its end, the same session goes on and knows that it is written
}
L = world({ after() {} }, play, { base, now: Date.now });
if (!L.run() && !had('list')) L.say(Array.from({ length: total }, (_, i) => `${i + 1}. goal ${i + 1}`).join('\n')); else L.chain.start(0);
for (const end = Date.now() + 200_000; L.run()?.state !== 'done' || L.run().op;) { if (Date.now() > end || L.run().state === 'paused') { console.log(JSON.stringify({ stuck: L.chain.view('c'), logs: L.logs.slice(-5) })); process.exit(3); } await L.chain.tick(); await sleep(2); if (L.run().held) await sleep(100); }
await Promise.all(after); const run = L.run(), page = await L.list(), goals = L.chain.rows.goals(run.id), files = Object.fromEntries(readdirSync(L.dir, { recursive: true }).map(f => String(f).replaceAll('\\', '/')).filter(f => /\.\w+$/.test(f)).map(f => [f, L.get(f)]));
console.log(JSON.stringify({ files, base: run.base, op: run.op, kept: run.kept, sessions: L.sessions.length, goals: goals.map(g => ({ i: Number(g.text.split(' ')[1]), seq: g.seq, state: g.state, end: g.end, n: g.n, from: g.from, tries: g.tries.length })), back: page.goals.filter(g => g.back).map(g => g.n), changes: readdirSync(join(base, 'data')), left: existsSync(join(base, 'data/goal-changes')) ? readdirSync(join(base, 'data/goal-changes')) : [] })); await L.close(); process.exit(0);
