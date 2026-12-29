// Claims openai-reasoning-lost-second-request, no-effort (Responses half), keyless (Responses half), cache-miss (Responses half).
import test from 'node:test';
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fakeProvider, rig, errorOf, textOf, brief } from './rmc-rig.mjs';

const isTool = body => (body.input ?? []).at(-1)?.type === 'function_call_output';
test('responses: a reasoning model survives its first tool result, and the next message works', async t => {
  const fake = await fakeProvider({ protocol: 'openai-responses', script: ({ body }) => (isTool(body) ? { think: true, text: 'The file says READY.' } : { think: true, tool: { name: 'read', args: { file_path: 'a.txt' } } }) });
  const r = await rig(t, fake, { conn: { protocol: 'openai-responses', kind: 'provider', provider: 'openai', name: 'OpenAI' }, model: { id: 'gpt-5', name: 'gpt-5' } });
  writeFileSync(join(r.ws, 'a.txt'), 'READY\n');
  const first = await r.run('Read a.txt'), second = await r.run('And again?');
  const b = fake.requests[0].body;
  console.log('request 1: include', JSON.stringify(b.include), 'reasoning', JSON.stringify(b.reasoning), 'store', b.store, 'max_output_tokens', b.max_output_tokens);
  console.log('replayed reasoning in request 2:', JSON.stringify((fake.requests[1]?.body.input ?? []).filter(x => x.type === 'reasoning')));
  console.log('statuses', fake.requests.map(x => x.status).join(' '));
  console.log('turn 1 end', brief(errorOf(first) ?? first.at(-1)), '\nturn 2 end', brief(errorOf(second) ?? second.at(-1)));
  assert.equal(errorOf(first), null); assert.match(textOf(first), /READY/); assert.equal(errorOf(second), null);
});

test('responses: the same with a goal', async t => {
  const fake = await fakeProvider({ protocol: 'openai-responses', script: ({ body }) => (isTool(body) ? { think: true, text: 'step done' } : { think: true, tool: { name: 'read', args: { file_path: 'a.txt' } } }) });
  const r = await rig(t, fake, { conn: { protocol: 'openai-responses', kind: 'provider', provider: 'openai', name: 'OpenAI' }, model: { id: 'gpt-5', name: 'gpt-5' } });
  writeFileSync(join(r.ws, 'a.txt'), 'READY\n');
  const f = await r.run(null, { goal: { action: 'create', objective: 'read a.txt', maxRounds: 2 } });
  console.log('statuses', fake.requests.map(x => x.status).join(' '), '| end', brief(errorOf(f) ?? f.at(-1)), '| goal', JSON.stringify(await r.goal()));
  assert.equal(errorOf(f), null);
});

test('responses: a model without reasoning (gpt-4o) gets no reasoning field', async t => {
  const fake = await fakeProvider({ protocol: 'openai-responses', script: () => ({ text: 'hi' }) });
  const r = await rig(t, fake, { conn: { protocol: 'openai-responses', kind: 'provider', provider: 'openai', name: 'OpenAI' }, model: { id: 'gpt-4o', name: 'gpt-4o' } });
  const f = await r.run('hello'); const b = fake.requests[0].body;
  console.log('gpt-4o: include', JSON.stringify(b.include), 'reasoning', JSON.stringify(b.reasoning), 'max_output_tokens', b.max_output_tokens);
  assert.equal(errorOf(f), null); assert.equal(b.include, undefined); assert.equal(b.reasoning, undefined);
});

test('responses: gpt-5 with thinking Off (it cannot stop thinking) still survives its tool results', async t => {
  const fake = await fakeProvider({ protocol: 'openai-responses', script: ({ body }) => (isTool(body) ? { think: true, text: 'done' } : { think: true, tool: { name: 'read', args: { file_path: 'a.txt' } } }) });
  const r = await rig(t, fake, { conn: { protocol: 'openai-responses', kind: 'provider', provider: 'openai', name: 'OpenAI' }, model: { id: 'gpt-5', name: 'gpt-5' } });
  writeFileSync(join(r.ws, 'a.txt'), 'READY\n');
  const f = await r.run('Read a.txt', { thinking: 'Off' });
  console.log('gpt-5 Off: reasoning', JSON.stringify(fake.requests[0].body.reasoning), 'include', JSON.stringify(fake.requests[0].body.include), 'statuses', fake.requests.map(x => x.status).join(' '));
  assert.equal(errorOf(f), null);
});
