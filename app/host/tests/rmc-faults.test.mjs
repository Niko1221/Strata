// Claims paid-in-stream-faults-end-goal and credit-empty-raw-json: which provider faults are tried again, and what the person reads.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fakeProvider, rig, errorOf, textOf, brief } from './rmc-rig.mjs';

const A = 'anthropic', R = 'openai-responses', C = 'openai-chat';
// [name, protocol, the fault, must it be tried again]
const CASES = [
  ['anthropic HTTP 529 (control)', A, { status: 529, error: { type: 'overloaded_error', message: 'Overloaded' } }, true],
  ['anthropic in-stream overloaded_error', A, { streamError: { type: 'overloaded_error', message: 'Overloaded' } }, true],
  ['anthropic in-stream api_error', A, { streamError: { type: 'api_error', message: 'Internal server error' } }, true],
  ['responses in-stream server_is_overloaded', R, { streamError: { code: 'server_is_overloaded', message: 'Our servers are currently overloaded. Please try again later.' } }, true],
  ['responses response.failed server_error', R, { streamError: { failed: { code: 'server_error', message: 'The server had an error while processing your request. Sorry about that!' } } }, true],
  ['chat in-stream overloaded', C, { streamError: { message: 'Overloaded', type: 'overloaded_error', code: 'overloaded' } }, true],
];
for (const [name, protocol, fault, again] of CASES) test(name, async t => {
  const fake = await fakeProvider({ protocol, script: ({ n }) => (n === 0 ? fault : { text: 'Recovered.' }) });
  const r = await rig(t, fake, { conn: { protocol }, model: { id: 'm' } });
  const f = await r.run(null, { goal: { action: 'create', objective: 'say recovered', maxRounds: 1 } });
  console.log(name, '| requests', fake.requests.length, '|', brief(errorOf(f) ?? f.at(-1)), '| goal', JSON.stringify((await r.goal())?.phase));
  if (again) { assert.equal(errorOf(f), null); assert.match(textOf(f), /Recovered/); }
});

for (const [name, protocol, fault] of [
  ['anthropic 400 credit balance', A, { status: 400, error: { type: 'invalid_request_error', message: 'Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.' } }],
  ['anthropic 402 billing_error', A, { status: 402, error: { type: 'billing_error', message: 'There is a problem with your billing.' } }],
  ['openrouter 402', C, { status: 402, error: { type: '402', message: 'This request requires more credits, or fewer max_tokens. You requested up to 32768 tokens, but can only afford 1200.' } }],
  ['openai 429 insufficient_quota (control)', R, { status: 429, error: { type: 'insufficient_quota', message: 'You exceeded your current quota, please check your plan and billing details.' } }],
]) test(name, async t => {
  const fake = await fakeProvider({ protocol, script: () => fault });
  const r = await rig(t, fake, { conn: { protocol }, model: { id: 'm' } });
  const f = await r.run(null, { goal: { action: 'create', objective: 'say recovered', maxRounds: 1 } });
  const e = errorOf(f);
  console.log(name, '| requests', fake.requests.length, '|', brief(e ?? f.at(-1)), '| goal', JSON.stringify((await r.goal())?.phase));
  assert.match(String(e?.code), /QUOTA/); assert.doesNotMatch(e.message, /[{}]/);
});
