// Claims claude-edited-history-refused and (in its first half) anthropic-limits-ignored: a long Claude chat after DSH pruned old tool results.
import test from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fakeProvider, rig, errorOf, brief, marks } from './rmc-rig.mjs';

const FILES = 12;
const step = ({ body }) => { const done = body.messages.filter(m => m.role === 'assistant').length; return done < FILES ? { think: true, tool: { name: 'read', args: { file_path: `f${done}.txt` } } } : { think: true, text: 'All files read.' }; };
async function setup(t, model = {}) {
  const fake = await fakeProvider({ protocol: 'anthropic', script: step });
  const r = await rig(t, fake, { conn: { protocol: 'anthropic', kind: 'provider', provider: 'anthropic', name: 'Anthropic' }, model: { id: 'claude-opus-5-6', name: 'Claude Opus 5.6', ...model } });
  for (let i = 0; i < FILES; i++) writeFileSync(join(r.ws, `f${i}.txt`), Array.from({ length: 700 }, (_, k) => `file ${i} line ${k} ${'x'.repeat(48)}`).join('\n'));
  return { fake, r };
}
const show = (name, fake) => {
  console.log(name, 'status:chars:marks', fake.requests.map(x => `${x.status}:${x.chars}:${marks(x.body)}`).join(' '));
  const cut = fake.requests.findIndex(x => JSON.stringify(x.body).includes('tool result middle pruned'));
  console.log(name, 'first request with a pruned result:', cut, 'request before it had', fake.requests[cut - 1]?.chars, 'characters; betas', JSON.stringify(fake.requests[0].headers['anthropic-beta']), 'thinking', JSON.stringify(fake.requests[0].body.thinking), 'output_config', JSON.stringify(fake.requests[0].body.output_config));
  return cut;
};

test('anthropic: a chat goes on after old tool results were pruned (window not known)', async t => {
  const { fake, r } = await setup(t);
  const first = await r.run('Read all files'); show('assumed window', fake);
  const at = fake.requests.length, second = await r.run('Continue');
  console.log('turn 1 end', brief(errorOf(first) ?? first.at(-1)), '\nturn 2 end', brief(errorOf(second) ?? second.at(-1)), 'statuses', fake.requests.slice(at).map(x => x.status).join(' '));
  assert.equal(errorOf(first), null); assert.equal(errorOf(second), null);
});

test('anthropic: with the real 1M window nothing is pruned at this size', async t => {
  const { fake, r } = await setup(t, { contextMax: 1_000_000, maxOutput: 128_000 });
  const f = await r.run('Read all files'); const cut = show('1M window', fake);
  console.log('end', brief(errorOf(f) ?? f.at(-1)));
  assert.equal(errorOf(f), null); assert.equal(cut, -1);
});
