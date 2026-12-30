// Which ordinary actions change the start of a Claude conversation (the binding rule), at the real 1M window where the pruner never runs?
import test from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fakeProvider, rig, errorOf, brief } from './rmc-rig.mjs';

const last = body => { const m = body.messages.at(-1); return Array.isArray(m.content) ? m.content : [{ type: 'text', text: m.content }]; };
const script = ({ body }) => (last(body).some(b => b.type === 'tool_result') ? { think: true, text: 'Read.' } : (body.tools ?? []).length && !/summar|condens|compact/i.test(JSON.stringify(last(body))) ? { think: true, tool: { name: 'read', args: { file_path: 'a.txt' } } } : { think: true, text: 'Summary: a.txt was read, it says READY.' });
async function setup(t) {
  const fake = await fakeProvider({ protocol: 'anthropic', script });
  const r = await rig(t, fake, { conn: { protocol: 'anthropic' }, model: { id: 'claude-opus-5-6', contextMax: 1_000_000, maxOutput: 128_000 } });
  writeFileSync(join(r.ws, 'a.txt'), Array.from({ length: 300 }, (_, k) => `line ${k} READY`).join('\n'));
  const note = async (what, f) => { console.log(what, '| statuses', fake.requests.map(x => x.status).join(' '), '|', brief(errorOf(f) ?? f.at(-1))); return errorOf(f); };
  return { fake, r, note };
}
test('three messages in one mode', async t => {
  const { r, note } = await setup(t);
  for (const m of ['one', 'two', 'three']) assert.equal(await note(m, await r.run(m)), null);
});
test('a mode change between two messages', async t => {
  const { r, note } = await setup(t);
  assert.equal(await note('bypass', await r.run('one')), null);
  assert.equal(await note('plan', await r.run('two', { mode: 'plan' })), null);
  assert.equal(await note('manual', await r.run('three', { mode: 'manual' })), null);
});
test('a goal, then a message', async t => {
  const { r, note } = await setup(t);
  assert.equal(await note('goal', await r.run(null, { goal: { action: 'create', objective: 'read a.txt', maxRounds: 3 } })), null);
  assert.equal(await note('after', await r.run('two')), null);
});
test('/compact, then a message', async t => {
  const { fake, r, note } = await setup(t);
  for (const m of ['one', 'two', 'three', 'four']) assert.equal(await note(m, await r.run(m)), null);
  const at = fake.requests.length, out = [];
  try { await r.bridge.compactCommand({ chatId: 'c', onFrame: f => out.push(f), workspacePath: r.ws, mode: 'bypass', choice: { connectionId: 'paid', modelId: 'claude-opus-5-6' } }); } catch (e) { out.push({ type: 'thrown', message: e.message }); }
  console.log('compact frames', JSON.stringify(out).slice(0, 500), '| requests', fake.requests.slice(at).map(x => `${x.status}`).join(' '));
  const f = await r.run('five');
  console.log('roles after compact', JSON.stringify(fake.requests.at(-1).body.messages.map(m => `${m.role}:${[m.content].flat().map(b => b.type ?? 'str').join('+')}`)));
  assert.equal(await note('after compact', f), null);
});
