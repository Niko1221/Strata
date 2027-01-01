// The switch of the goal engine. Off (the default) = the app is the app of before: same profile, same requests, no folder, the old /goal.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { buildProfile } from '../server/agent/profile.mjs';
import { lab, skip } from './helpers/goal-rig.mjs';
const rowsOf = patch => JSON.parse(patch.split('\n').slice(1).join('\n')), added = rows => rows.flatMap(r => r.insert ?? []).filter(r => /goal$/.test(r.id)).map(r => r.id);
/** The rows without the two of the engine. */
const without = rows => rows.map(r => (r.insert ? { ...r, insert: r.insert.filter(x => !['preset-goal', 'strata-goal'].includes(x.id)) } : r)).filter(r => !r.insert || r.insert.length);

test('the profile: absent and false are the same text, true adds exactly the preset and the plugin', () => {
  const o = { local: [{ id: 'a', modelId: 'm', baseUrl: 'http://127.0.0.1:9/v1', context: 32768 }], connections: [] }, off = buildProfile(o), on = buildProfile({ ...o, goalEngine: true });
  assert.equal(buildProfile({ ...o, goalEngine: false }).patch, off.patch); assert.doesNotMatch(off.patch, /preset-goal|strata-goal/);
  assert.deepEqual(added(rowsOf(on.patch)), ['preset-goal', 'strata-goal']); assert.deepEqual(without(rowsOf(on.patch)), rowsOf(off.patch));
});

test('the switch in Settings counts from the next start; the environment decides over it', { skip, timeout: 300_000 }, async () => {
  const L = await lab({ env: { STRATA_GOAL_ENGINE: '' } }), get = () => L.get('/api/agent/goal-engine'), engine = async () => (await L.get('/api/goal?chatId=x')).engine === true, again = async env => { await L.stop(); L.env.STRATA_GOAL_ENGINE = env; await L.start(); };
  try {
    await L.start(); assert.deepEqual([await get(), await engine()], [{ on: false, running: false, fixed: false }, false], 'off by default');
    assert.equal((await L.post('/api/agent/goal-engine', { on: 'yes' })).status, 400); assert.deepEqual((await L.post('/api/agent/goal-engine', { on: true })).body, { on: true, running: false, fixed: false }); assert.equal(await engine(), false, 'not before the next start');
    await again(''); assert.deepEqual([await get(), await engine()], [{ on: true, running: true, fixed: false }, true]); assert.equal(existsSync(join(L.root, 'data/continuous-goals')), true);
    await again('0'); assert.deepEqual([await get(), await engine()], [{ on: true, running: false, fixed: true }, false]); assert.equal((await L.post('/api/agent/goal-engine', { on: false })).status, 409);
    await again(''); await L.post('/api/agent/goal-engine', { on: false }); await again(''); assert.deepEqual([await get(), await engine()], [{ on: false, running: false, fixed: false }, false]);
  } finally { await L.close(); }
});

/** Names of folders, ports, ids and times are masked, nothing else. */
export function masked(text, root) {
  const forms = [root, root.replaceAll('\\', '/'), JSON.stringify(root).slice(1, -1), JSON.stringify(JSON.stringify(root).slice(1, -1)).slice(1, -1)].sort((a, b) => b.length - a.length); let s = text; for (const f of forms) s = s.replaceAll(f, 'ROOT');
  return s.replace(/api-[0-9a-f]{8}-[0-9a-f]{3}/g, 'api-ID').replace(/STRATA_API_KEY_[0-9A-F]{8}_[0-9A-F]{3}/g, 'KEY').replace(/\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d/g, 'TIME').replace(/127\.0\.0\.1:\d+/g, 'HOST').replace(/[0-9a-f]{8}-[0-9a-f-]{27}/g, 'ID').replace(/[0-9a-f]{32,64}/g, 'HEX');
}
/** One plain chat of two messages in a host: what the app writes for the Harness and what the model gets. */
export async function look(env, host) {
  const L = await lab({ env, ...(host && { host }) });
  try {
    await L.start(); const P = await L.open('one'); await P.send('SAY:hello'); await P.send('SAY:again'); const agent = join(L.root, 'data/agent'), files = readdirSync(agent, { recursive: true }).map(String).filter(f => /profile-.*\.patch\.yml$/.test(f));
    const requests = L.model.requests.map(r => masked(r.raw, L.root)); const pause = await P.send('/goal pause');
    return { patch: files.map(f => masked(readFileSync(join(agent, f), 'utf8'), L.root)), requests, tools: L.model.requests.map(r => r.tools), folder: existsSync(join(L.root, 'data/continuous-goals')), night: Object.keys(await L.get('/api/agent/goals-night')).length, pause: pause.end?.message ?? pause.text };
  } finally { await L.close(); }
}
test('a real host with the switch off: no folder, no row, the old answer; with it on, an ordinary chat sends the same requests', { skip, timeout: 600_000 }, async () => {
  const off = await look({ STRATA_GOAL_ENGINE: '' }), on = await look({ STRATA_GOAL_ENGINE: '1' });
  assert.equal(off.patch.length, 1); assert.doesNotMatch(off.patch[0], /preset-goal|strata-goal/); assert.equal(off.folder, false); assert.match(off.pause, /no goal/i); assert.equal(on.folder, true); assert.deepEqual([off.night, on.night > 0], [0, true], 'the switches for the night');
  assert.deepEqual(on.tools, off.tools); assert.ok(off.tools.every(t => t.includes('find_tools')) && off.requests.every(r => r.includes('update_goal')), 'the old goal tools, listed by name'); assert.ok(on.tools.every(t => !t.includes('finish')));
  assert.equal(on.requests.length, off.requests.length); for (const [i, r] of off.requests.entries()) assert.equal(on.requests[i], r, 'request ' + (i + 1));
});
