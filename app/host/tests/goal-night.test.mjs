// A night of 60 goals and nobody there: the real app, the real Harness, a scripted model. The app and the Harness are killed, one goal ends the app each time, the
// model server is away, the computer sleeps for eight hours, the disk is full, a goal asks something, and a chat beside it wants an answer.
// In the morning every goal has its row, the files are those of the reached goals, nothing ran twice, and what the ended goals left on the disk is gone.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { CHECK, READ, finish, lab, skip, sleep, write } from './helpers/goal-rig.mjs';
const N = 60, HOST = 7, HARNESS = 14, POISON = 21, AWAY = 28, CHECKS = [55, 59], SLEEP = 35, DISK = 42, ASKS = 49, CHAT = 53, HOURS = 8 * 3_600_000;
/** The sessions on the disk. Not their files: on Linux the Harness leaves a session.lock beside each log. */
const count = dir => { try { return readdirSync(dir, { withFileTypes: true }).filter(e => e.isDirectory()).reduce((n, e) => n + (e.name.startsWith('session-') ? 1 : count(join(dir, e.name))), 0); } catch { return 0; } };

test(`a night of ${N} goals with kills, an outage, a sleep, a full disk and a question`, { skip, timeout: 900_000 }, async t => {
  const said = join(tmpdir(), `night-${process.pid}.json`), say = x => writeFileSync(said, JSON.stringify(x)), did = new Set(), once = i => !did.has(i) && !!did.add(i); say({});
  const L = await lab({ env: { NODE_OPTIONS: `--import ${new URL('./helpers/night-clock.mjs', import.meta.url).href}`, NIGHT_FILE: said } }), from = Date.now(), seen = new Set(), notes = []; let kills = 0, chat = null, jump = 0, run = null;
  const small = () => L.model.requests.filter(r => r.down && !r.tools.length).length, note = x => { notes.push(`${Math.round((Date.now() - from) / 1000)} s ${x}`); if (process.env.NIGHT_SAY) console.log(notes.at(-1)); };
  L.play(/^night: /, async (k, api) => {
    const i = Number(/^night: (\d+)/.exec(L.asked.at(-1).goal)[1]), steps = CHECKS.includes(i) ? [READ, write('a.txt', i), finish()] : [write(`n${i}.txt`, i), finish()];
    if (k === 1) {
      if (i === POISON || (i === HOST && once(i))) { kills++; note(`goal ${i}: the app is killed`); await L.killHost(); return; }
      if (i === HARNESS && once(i)) { note('the Harness is killed'); await L.killHarness(); return; }
      if (i === AWAY && once(i)) { note('the model server is away'); L.down = 400; return api.fail(400, 'away'); }
      if (i === SLEEP && once(i)) { note('the computer sleeps for eight hours'); say({ jump: jump = HOURS }); await sleep(600); }
      if (i === DISK && once(i)) { note('the disk is full'); say({ jump, full: true }); await sleep(300); }
      if (i === CHAT && once(i)) chat = L.open('beside').then(Q => Q.send('Are you there?'));
    }
    return i === ASKS ? 'Which colour should it have?' : steps[Math.min(k, steps.length - 1)];
  });
  try {
    await L.start(); const P = await L.open('night', { attach: false, files: { 'a.txt': '0', 't.mjs': CHECK, 'mine.txt': 'mine' } });
    await P.send('/goal ' + Array.from({ length: N }, (_, i) => `${i + 1}. night: ${i + 1}${CHECKS.includes(i + 1) ? `\n   check: node t.mjs ${i + 1}` : ''}`).join('\n')); P.close();
    for (let last = 0, still = Date.now(); ;) {
      if (L.child.exitCode !== null || L.child.signalCode !== null) await L.start();
      try { run = (await L.goal('night'))?.run ?? run; } catch { continue; } if (run.why && !seen.has(run.why)) { seen.add(run.why); note(`${run.state}: ${run.why}`); }
      if (L.down && small() >= 2) { L.down = 0; note('the model server is back'); } if (did.has(DISK) && /disk/.test(run.why ?? '')) say({ jump });
      if (['done', 'paused'].includes(run.state)) break; if (run.rows.length > last) { last = run.rows.length; still = Date.now(); if (process.env.NIGHT_SAY && !(last % 5)) note('goal ' + last); } assert.ok(Date.now() - still < 120_000, `goal ${last} does not end: ${run.state} ${run.why}\n${notes.join('\n')}\n${L.said().slice(-4).join('\n')}\n${L.logs.at(-1).slice(-1500)}`); await sleep(150);
    }
    const seconds = Math.round((Date.now() - from) / 1000); t.diagnostic(`${seconds} s, ${kills} kills, ${L.asked.length} requests of goals, ${small()} small questions\n${notes.join('\n')}`);
    const bad = { [POISON]: ['parked', 'crash'], [ASKS]: ['parked', 'question'] }; assert.deepEqual([run.state, run.why], ['done', null]);
    assert.deepEqual(run.rows.map(r => [r.seq, r.state, r.end]), Array.from({ length: N }, (_, i) => [i + 1, ...(bad[i + 1] ?? ['reached', null])]), 'each goal once, in its order');
    for (const r of run.rows) if (![HOST, HARNESS, POISON, AWAY, ASKS].includes(r.seq)) assert.equal(r.steps, CHECKS.includes(r.seq) ? 3 : 2, `goal ${r.seq}: nothing was done twice`); assert.equal(kills, 3);
    const files = Array.from({ length: N }, (_, i) => i + 1).filter(i => !bad[i] && !CHECKS.includes(i)).map(i => `n${i}.txt`); assert.deepEqual(readdirSync(P.folder).sort(), ['a.txt', 'mine.txt', 't.mjs', ...files].sort()); for (const f of files) assert.equal(P.file(f), f.slice(1, -4)); assert.deepEqual([P.file('a.txt'), P.file('mine.txt')], ['59', 'mine']);
    for (const why of [/did not answer|does not answer|away|refused/i, /disk is almost full/]) assert.ok([...seen].some(s => why.test(s)), `the bar said ${why}: ${[...seen].join(' | ')}`);
    assert.match((await chat).text, /TALK ok/); assert.equal((await L.get('/api/chat/active')).woken.filter(w => w.chatId === 'night').length, N, 'the page of the morning hears of every goal');
    const v = await L.get('/api/goal/versions?chatId=night'); assert.ok(v.goals.filter(g => g.back).length >= 3 && v.goals.filter(g => g.back).length <= 5, 'the first and the latest three can come back'); assert.equal(v.goals.length, N);
    // What a week would pile up: the logs of ended goals go with each rest of the Harness, the rows stay small.
    const logs = count(join(L.root, 'data/agent/home/sessions')); assert.ok(logs > 0 && logs <= 24, `${logs} sessions: those since the rest at goal 42 and the chat beside, 20. Without the rests there are 40`); const rows = statSync(join(L.root, 'data/continuous-goals/runs.sqlite')).size; assert.ok(rows < 1_000_000, `${rows} bytes of rows`); t.diagnostic(`${logs} sessions, ${rows} bytes of rows`);
  } finally { await L.close(); }
});
