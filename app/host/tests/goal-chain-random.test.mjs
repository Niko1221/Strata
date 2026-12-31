// Random runs of the loop with a scripted session (RUNS=10000 SEED=1): outage, kill, pause, clear, a second chat, a clock that jumps, sleep, a full disk, a word after the end, the Stop button of the page (also with a full disk, or never confirmed), a mode that changes, a check that ends the app, a chat that goes first, a rest of the Harness.
// Time passes only through the timer of the chain itself: a run that nothing would wake stands still here and is found.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createGoalChain, PARTS, STEPS } from '../server/agent/goal-chain.mjs';
const RUNS = Number(process.env.RUNS ?? 25), SEED = Number(process.env.SEED ?? 1), opts = { mode: 'bypass' }, HOUR = 3600e3, never = new Promise(() => {});
const exec = DatabaseSync.prototype.exec; DatabaseSync.prototype.exec = function (s) { return exec.call(this, s.replace('synchronous=FULL', 'synchronous=OFF').replace('journal_mode=TRUNCATE', 'journal_mode=MEMORY')); };      // no power goes here, and the disk is not what is measured
const dice = a => () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

async function world(root, seed, sum) {
  const rnd = dice(seed), hit = p => rnd() < p, pick = a => a[Math.floor(rnd() * a.length)], chats = ['c', 'd'], dirs = chats.map(c => join(root, `${seed}-${c}`)); dirs.forEach(d => mkdirSync(d));
  let clock = 1e9, timer = null, life = 0, chain = null, down = 0, calm = false, busy = null, texts = 0, trouble = 0, late = null, jam = 0, resumes = 0; let wrong = null; const must = (x, why) => { if (!x) wrong ??= why; };      // a throw inside a session would only be a trouble for the chain
  const modes = new Map(), stood = new Set(), deaths = new Map(); const said = [], replies = new Map(), tries = new Map(), asks = [];
  const real = { setTimeout: globalThis.setTimeout, clearTimeout: globalThis.clearTimeout };
  globalThis.setTimeout = (fn, ms = 0) => (timer = { fn, at: clock + ms, unref() {} }); globalThis.clearTimeout = x => { if (x === timer) timer = null; };
  const open = () => {
    const me = ++life; timer = null; busy = null;
    chain = createGoalChain({ root: join(root, `${seed}`), now: () => clock, point: s => { if (s === 'before commit' && (jam ? jam-- : !calm && hit(.004))) { trouble++; throw Object.assign(new Error('no space'), { code: 'ENOSPC' }); } },
      ask: async () => { if (me !== life) return never; asks.push(clock); return clock >= down; },
      ahead: () => (calm || !hit(.05) ? null : pick(['wait', 'stop'])), rest: async () => { must(!busy, 'the Harness rests inside a goal'); return hit(.5); },
      stopGoal: async () => { if (busy) { busy.ours = true; if (!hit(.2)) busy.stop = true; } }, leaveGoal: async () => { if (hit(.05) && !calm) throw new Error('no session'); },
      runGoal: o => session(o, me) });
  };
  async function session(o, me) {
    if (me !== life) return never; must(!busy, 'two sessions at once'); must(!chain.rows.goal(o.goal.id).endedAt, 'an ended goal runs again'); must(!stood.has(o.run.chat), 'it goes on by itself after Stop');
    must(o.run.opts.mode === modes.get(o.run.chat) && o.run.opts.mode !== 'plan', 'a goal works in another mode than its chat, or in Read only'); busy = { stop: false, o }; const id = o.goal.id, out = x => { busy = null; late = o; return x; }; tries.set(id, (tries.get(id) ?? 0) + 1);
    if (o.goal.result) return out({ end: 'ended', ...o.goal.result });      // as goal-turn.mjs does
    const deadly = parseInt(id.slice(0, 2), 16) < 20, gate = async () => { o.onCall('gate', true); o.onCall('claim', 'done'); if (!deadly) return void o.onCall('gate', false); trouble++; deaths.set(id, (deaths.get(id) ?? 0) + 1); await reopen('kill'); };      // a check that ends the app each time
    const finish = async r => { try { o.onCall('end', r); } catch { trouble++; return out({ end: 'broken', by: 'engine', why: 'the row could not be written' }); } if (!calm && hit(.1)) { await upset(); if (me !== life) return never; } return out({ end: 'ended', ...r }); };      // the words of the end are on the disk before the session ends
    const held = async () => { try { await gate(); if (me !== life) return never; o.onCall('claim', null); } catch { trouble++; return out({ end: 'broken', by: 'engine', why: 'the row could not be written' }); } };
    if (o.goal.claimed) { const r = await held(); if (r) return r; }      // as the plugin does: the gate first, no request
    for (;;) {
      await null; if (me !== life) return never; if (busy.stop) { trouble++; if (!busy.ours && !busy.said) { stood.add(o.run.chat); if (hit(.5)) jam = 1; } return out(busy.said && hit(.3) ? { end: 'broken', by: 'engine', reached: true, why: 'not confirmed' } : { end: 'stopped' }); }
      if (clock < down || (!calm && hit(.03))) { trouble++; return out({ end: 'broken', by: hit(.5) ? 'engine' : 'process', reached: hit(.7), why: 'gone' }); }
      if ((o.goal.partSteps ?? 0) >= o.max) { return finish({ phase: 'blocked', code: 'steps-used', progress: hit(.7), files: hit(.5) ? ['f'] : [] }); }
      if (o.onCall('first')) { clock += 1000; continue; }      // a chat goes first: no reply, nothing used up
      clock += 1 + Math.floor(rnd() * 20_000); replies.set(id, (replies.get(id) ?? 0) + 1); o.onStep({ steps: o.goal.steps + 1, partSteps: (o.goal.partSteps ?? 0) + 1 });
      if (!calm && hit(.06)) { await upset(); if (me !== life) return never; }
      if (hit(.1)) { const r = await held(); if (r) return r; }
      if (hit(.05)) return finish({ label: 'look', why: 'x', files: [], ...(hit(.5) ? { phase: 'complete' } : { phase: 'blocked', code: 'stuck' }) });
    }
  }
  const say = chat => { const n = 1 + Math.floor(rnd() * 3), words = Array.from({ length: n }, () => `t${++texts}`); try { chain.add(chat, n === 1 ? words[0] : words.map((w, i) => `${i + 1}. ${w}`).join('\n'), { dir: dirs[chats.indexOf(chat)], opts }); said.push(...words); stood.delete(chat); modes.set(chat, 'bypass'); } catch (e) { if (e.code !== 'ENOSPC') throw e; } };
  /** A start of the app. A stop that the disk had not taken is lost then: nobody can know it. */
  const pause = chat => chain.pause(chat).catch(e => { if (e.message !== 'No goal is running.') throw e; });      // between the last goal and "done" nothing is left to pause
  async function reopen(how) { if (how === 'kill') chain.rows.close(); else chain.close(); open(); for (const c of stood) if (chain.get(c)?.state !== 'paused') stood.delete(c); chain.start(hit(.5) ? 60_000 : 0); }
  const again = chat => { resumes++; chain.resume(chat, opts); stood.delete(chat); modes.set(chat, 'bypass'); };
  async function upset() {
    const chat = pick(chats), run = chain.get(chat), safe = p => Promise.resolve().then(p).catch(e => { if (e.code !== 'ENOSPC') throw e; }); trouble++;
    switch (pick(['down', 'kill', 'close', 'pause', 'resume', 'clear', 'more', 'jump', 'back', 'both', 'late', 'button', 'mode'])) {
      case 'down': down = clock + rnd() * 12 * HOUR; break;
      case 'kill': await reopen('kill'); break;
      case 'close': await reopen('close'); break;
      case 'button': if (busy) { busy.stop = true; if (hit(.7)) { busy.said = true; stood.add(busy.o.run.chat); busy.o.onCall('stop'); } } break;      // the bridge may be an old one that only ends the session
      case 'mode': for (const m of hit(.5) ? ['plan'] : hit(.5) ? ['manual', 'bypass'] : ['manual']) { chain.mode(chat, m); modes.set(chat, m); } break;
      case 'pause': if (run) await safe(() => pause(chat)); break;
      case 'both': if (run) await safe(async () => { await pause(chat); again(chat); }); break;
      case 'resume': if (run) await safe(() => again(chat)); break;
      case 'clear': if (run) await safe(() => { const p = chain.clear(chat); if (hit(.5)) say(chat); return p; }); break;      // half of them with a new goal while the old session still stops
      case 'more': say(chat); break;
      case 'jump': clock += rnd() * 48 * HOUR; break;
      case 'back': clock -= rnd() * 48 * HOUR; break;
      case 'late': if (late && !busy) { late.onStep({ steps: 999 }); assert.throws(() => late.onCall('claim', 'late')); } break;
    }
  }
  const live = r => ['working', 'waiting'].includes(r.state), all = () => chats.map(c => chain.get(c)).filter(Boolean);
  /** Only the timer moves the world on. */
  const pass = async () => { if (!timer) return false; const x = timer; timer = null; clock = Math.max(clock, x.at); x.fn(); do await new Promise(setImmediate); while (busy || chain.working()); assert.equal(wrong, null); return true; };
  try {
    open(); say('c'); if (hit(.5)) say('d');
    for (let i = 0; i < 60; i++) { if (hit(.25)) await upset(); if (!await pass()) assert.ok(!all().some(live), 'a run stands and nothing wakes it'); }
    calm = true; down = Math.min(down, clock + 12 * HOUR); if (down < clock) down = 0;
    for (let i = 0; i < 4000; i++) {
      if (await pass()) continue; assert.ok(!all().some(live), 'a run stands and nothing wakes it'); for (const r of all()) { assert.ok(r.state === 'done' || (r.state === 'paused' && r.why), JSON.stringify([r.state, r.why])); assert.equal(chain.rows.run(r.id).state, r.state, 'the row says something else'); }
      const p = chats.filter(c => chain.get(c)?.state === 'paused'); if (!p.length) break; p.forEach(again);
    }
    assert.ok(all().every(r => r.state === 'done'), 'it does not end: ' + JSON.stringify(all().map(r => [r.state, r.why, r.waitUntil - clock])));
    const runs = chain.rows.runs(false), goals = runs.flatMap(r => chain.rows.goals(r.id)), kept = [...goals.map(g => g.text), ...runs.flatMap(r => r.list.map(x => x.text))].sort();
    assert.deepEqual(kept, said.sort(), 'a goal is lost or there twice'); assert.ok(goals.every(g => g.endedAt), 'a goal without an end'); assert.ok(goals.every(g => g.steps < 999));
    for (const n of replies.values()) assert.ok(n <= STEPS * PARTS, `${n} replies`); for (const n of tries.values()) assert.ok(n <= PARTS + trouble + 2, `${n} sessions, ${trouble} troubles`);
    for (const n of deaths.values()) assert.ok(n <= 2 * (1 + resumes + texts), `the app ended ${n} times in one gate`); sum.deaths = (sum.deaths ?? 0) + deaths.size;
    sum.goals += goals.length; sum.replies += [...replies.values()].reduce((a, b) => a + b, 0); sum.asks += asks.length; sum.trouble += trouble;
  } catch (e) { e.message = `seed ${seed}: ${e.message}`; throw e; } finally { life++; chain.close(); Object.assign(globalThis, real); }
}

test(`${RUNS} random runs: each ends, none stands still, no goal twice, none lost, requests within the budget`, async t => {
  const root = mkdtempSync(join(tmpdir(), 'random-')), sum = { goals: 0, replies: 0, asks: 0, trouble: 0 }; t.after(() => rmSync(root, { recursive: true, force: true, maxRetries: 5 }));
  for (let i = 0; i < RUNS; i++) { await world(root, SEED + i, sum); if (i % 50 === 49) for (let k = i - 49; k <= i; k++) for (const x of ['', '-c', '-d']) rmSync(join(root, `${SEED + k}${x}`), { recursive: true, force: true, maxRetries: 5 }); }
  t.diagnostic(JSON.stringify(sum));
});
