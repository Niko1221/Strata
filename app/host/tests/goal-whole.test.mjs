// The real chain, the real goal-turn and the real plugin together, over the stand-in of the Harness: what each does right alone may fail between them.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fin, rig, sh, w, wire } from './goal-plugin-rig.mjs';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { createGoalRunner } from '../server/agent/goal-turn.mjs';
const rest = ms => new Promise(r => setTimeout(r, ms)), never = new Promise(() => {}), TWO = '1. one\n   check: node t.js\n2. two\n   check: node t.js', live = L => ['working', 'waiting'].includes(L.chain.get('c').state);
/** `model(H, n)`: the scripted model of the nth session. `onCheck(H, L)`: a check starts now. L.die('app' | 'engine') ends it there. `confirms: false`: the Harness never confirms a stop. */
function world(t, model, { onCheck = () => {}, goals = TWO, confirms = true } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'whole-')), dir = join(root, 'p'); mkdirSync(dir); writeFileSync(join(dir, 't.js'), ''); t.after(() => { L.chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); });
  const L = { clock: 1e9, life: 0, ends: 0, sets: [], replies: 0, state: 'red', chain: null }, rounds = new Map(); let now = null;
  const bridge = me => { const open = new Map(); return { status: () => ({}), endGoal: async () => {}, goalOutcome: async id => { const s = open.get(id); return s && !s.dead ? { goal: s.H.goal, state: await s.H.get() } : null; },
    stop: async id => { const s = open.get(id); if (!s) return; s.goal.onCall('stop'); await rest(5); s.cut(); },      // the exported stop of the bridge: first the word for the run, then the session
    runTurn: async o => {
      if (me !== L.life) return never; const H = L.H = rig(t, { state: L.state }), stop = new AbortController(), s = { H, goal: o.goal, dead: false }, last = { taken: false, mode: 'bypass', requestId: 'r' }; open.set(o.chatId, s); L.sets.push(o.goal.set); H.signal = stop.signal; H.goal.roundsStarted = rounds.get(o.chatId) ?? 0; rounds.set(o.chatId, 1);
      H.event = e => { if (me !== L.life || s.dead) return; if (e.type === 'assistant/message') L.replies++; o.goal.onEvent(e); }; wire.host = (c, d) => { if (me !== L.life || s.dead) throw new Error('The app is gone'); o.goal.onCall(c, d); };
      return { detached: true, ended: new Promise(r => {
        s.cut = () => { stop.abort(); H.goal.phase = 'paused'; setTimeout(() => r(confirms ? { reason: { kind: 'aborted' }, ...last } : { failure: 'The assistant did not confirm that it stopped.', ...last }), 20); };
        L.die = what => { H.hang = true; L.ends++; setImmediate(() => stop.abort()); if (what === 'app') { L.life++; L.chain.rows.close(); } else { s.dead = true; r({ failure: 'The agent process stopped.', ...last }); } }; H.onCheck = () => onCheck(H, L);
        void H.set(o.goal.set).then(() => H.play(model(H, L.sets.length))).then(() => { L.state = H.state; if (!stop.signal.aborted) r(last); }, () => {});
      }) };
    } }; };
  L.open = () => { L.chain = createGoalChain({ root: join(root, 'data'), now: () => L.clock, ask: async () => true, ...createGoalRunner({ agent: bridge(L.life) }) }); };
  L.put = x => L.chain.command('c', x, { dir, opts: { mode: 'bypass' } }); L.rows = () => L.chain.view('c').run.rows; L.open(); L.put(goals); return L;
}
const until = async f => { for (const e = Date.now() + 20_000; !f();) { assert.ok(Date.now() < e, String(f)); await rest(3); } };

test('a check that ends the app: two ends a goal, two such goals pause the run, whether it dies in the first check, behind an edit or in the gate', async t => {
  for (const [name, list, after, replies] of [['at the start', [w(), fin()], 0, 0], ['behind the first edit', [w(), fin()], 1, 1], ['in the gate', [sh('x'), fin()], 2, 2]]) {
    const L = world(t, H => H.list(...list), { onCheck: (H, L) => { if (L.replies >= after) L.die('app'); } }); for (let i = 0; i < 12 && live(L); i++) { const n = L.ends; await until(() => L.ends > n || !live(L)); if (L.ends > n) { L.open(); L.clock += 60_000; L.chain.start(0); } }
    assert.deepEqual([L.chain.get('c').state, L.rows()[0].end, L.replies], ['paused', 'crash', replies], name); assert.ok(L.ends <= 4, `${name}: ${L.ends} ends`); if (!after) assert.match(L.chain.get('c').why, /Two goals in a row/);
  }
});
test('a check that ends the Harness: the same, and the next goal has its turn', async t => {
  const L = world(t, H => H.list(w(), fin()), { onCheck: (H, L) => L.die('engine') }); for (let i = 0; i < 40 && live(L); i++) { await L.chain.tick(); await rest(3); L.clock += 3e5; } assert.deepEqual([L.ends, L.rows().map(r => r.end), L.chain.get('c').state], [4, ['crash', 'crash'], 'paused']);
});
test('Stop while the check behind a good edit runs: the file is known after Resume, right work is reached, half a work holds the list', async t => {
  for (const state of ['green', 'red']) {
    let once = true; const L = world(t, (H, n) => H.list(...(n === 1 ? [w('a.js'), fin()] : [fin(state === 'red' ? 'stuck' : 'done', 'I need the key.')])), { goals: '1. one\n   check: node t.js\n2. two', onCheck: (H, L) => { if (L.replies === 1 && once) { once = false; H.hang = true; L.put('stop'); } } });
    await until(() => !live(L) && !L.chain.working()); assert.deepEqual([L.chain.get('c').why, L.chain.goalOf('c').files], ['You stopped it', ['a.js']]); L.state = state; L.put('resume'); await until(() => L.rows()[0]?.end || L.rows()[0]?.label); assert.deepEqual(L.sets[1].files, ['a.js']); assert.equal(L.rows()[0].state, state === 'red' ? 'parked' : 'reached');
    if (state === 'red') { await until(() => !live(L)); assert.match(L.chain.get('c').why, /still in your files/); assert.equal(L.rows().length, 1); }
  }
});
test('the Stop button, and the Harness never confirms it: no further session until the person says so', async t => {
  let pressed = false; const L = world(t, H => H.list(w(), fin()), { confirms: false, onCheck: (H, L) => { if (!pressed) { pressed = true; H.hang = true; L.put('stop'); } } }); await until(() => pressed && !L.chain.working()); for (let i = 0; i < 5; i++) { L.clock += 3e5; await L.chain.tick(); } assert.deepEqual([L.sets.length, L.chain.get('c').state, L.chain.get('c').why], [1, 'paused', 'You stopped it, but the end of the session was not confirmed: The assistant did not confirm that it stopped.']);
});
