// Pictures that a model server refuses are left out of the requests of that chat to that model (plugins/strata-context.mjs). The whole way with the real host: host-around-agent.test.mjs.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { apply } from '../server/agent/plugins/strata-context.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { BOUND, fakeProvider, load, rig, textOf } from './rmc-rig.mjs';

const skip = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok ? false : 'STRATA_HARNESS_DIR is not set to a built Harness';
const picture = (id, more) => ({ id: 'm-' + id, role: 'user', content: [{ type: 'text', text: 'Look.' }, { type: 'image', attachment: { attachmentId: id }, ...more }] });
/** The plugin over an adapter that answers with what `reply` gives for the pictures of a request: a failure, or null for an answer. */
async function chat(provider, reply) {
  const sent = [], adapter = { modelOf: () => ({ contextWindow: 65536, maxTokens: 8192 }), async *streamWithSnapshot(options) {
    const pictures = options.messages.flatMap(m => m.content.filter(b => b.type === 'image').map(b => b.attachment.attachmentId)), failure = reply(pictures, options.messages); sent.push(pictures.join(' '));
    if (!failure) yield { type: 'text-delta', index: 0, text: 'Seen.' };
    yield { type: 'finish', reason: failure ? { kind: 'error', failure } : { kind: 'stop' } };
  } }, llm = { adapters: new Map([[provider, { adapter }]]), prepareCall: async () => ({ stream: options => adapter.streamWithSnapshot(options) }) };
  const events = {}; apply({ llm, inject: () => {}, on: (name, fn) => { events[name] = fn; } }); const { stream } = await llm.prepareCall({ provider });
  const ask = async (messages, model = 'm') => { sent.length = 0; let end; for await (const c of stream({ provider, model, sessionId: 's', messages })) end = c.type === 'finish' ? c.reason : end; return [sent.join(' | '), end.kind]; };
  return Object.assign(ask, { count: () => sent.length, close: () => events['session/disposed']({ id: 's' }) });
}

test('a model on this computer and one of a provider: the older half goes first, and only for this model', async () => {
  for (const provider of ['strata-local', 'strata-api']) {
    const ask = await chat(provider, p => (p.includes('b') ? { code: 'INVALID_REQUEST', message: '400: could not decode' } : null)), three = ['a', 'b', 'c'].map(id => picture(id));
    assert.deepEqual(await ask(three), ['a b c | c', 'stop'], provider); assert.deepEqual(await ask([...three, picture('d')]), ['c d', 'stop']);
    assert.deepEqual(await ask([picture('a'), picture('c')], 'other'), ['a c', 'stop'], 'another model gets them'); assert.deepEqual(await ask([picture('b', { offloaded: true })]), ['b', 'error'], 'one that does not travel is not the reason');
  }
});

test('a request that is too long: pictures that fill more than half of it go, the older half first, and the chat lives on', async () => {
  const full = { code: 'INVALID_REQUEST', message: "400: This model's maximum context length is 16384 tokens" }, photo = (id, text) => ({ id: 'm-' + id, role: 'user', content: [{ type: 'text', text: text ?? 'Look.' }, { type: 'image', attachment: { attachmentId: id, width: 2048, height: 1536 } }] });
  const ask = await chat('strata-local', p => (p.length > 2 ? full : null)), four = ['a', 'b', 'c', 'd'].map(id => photo(id));
  assert.deepEqual(await ask(four), ['a b c d | c d', 'stop']); assert.deepEqual(await ask([...four, { id: 'w', role: 'user', content: [{ type: 'text', text: 'And why?' }] }]), ['c d', 'stop'], 'words alone are answered at once');
  const long = await chat('strata-local', () => full); assert.deepEqual(await long([photo('a', 'x'.repeat(20_000))]), ['a', 'error'], 'beside so many words a summary makes the room');
});

test('an error of the server itself may pass: its words or the third one in a row count, and a full window not for a small picture', async () => {
  let failure = { code: 'SERVER', message: '500: Internal Server Error' }; const ask = await chat('strata-api', p => (p.length ? failure : null));
  for (const id of ['a', '', 'b', 'b']) assert.deepEqual(await ask(id ? [picture(id)] : []), [id, id ? 'error' : 'stop'], 'an answer begins the count again');
  assert.deepEqual(await ask([picture('b')]), ['b | ', 'stop']);
  failure = { code: 'PI_AI_ERROR', message: 'Internal server error' }; assert.deepEqual(await ask([picture('c')]), ['c', 'error'], 'one that the Harness did not name');
  failure = { code: 'INVALID_REQUEST', message: "400: This model's maximum context length is 8192 tokens" }; assert.deepEqual(await ask([picture('c'), { id: 'w', role: 'user', content: [{ type: 'text', text: 'x'.repeat(6000) }] }]), ['c', 'error']);
  failure = { code: 'SERVER', message: '500: image input is not supported' }; assert.deepEqual(await ask([picture('c')]), ['c | ', 'stop']);
});

test('a chat that was closed begins anew: errors before do not count, and thinking that was refused is sent once more', async () => {
  const failure = { code: 'SERVER', message: '500: Internal Server Error' }, ask = await chat('strata-api', () => failure);
  await ask([picture('a')]); await ask([picture('a')]); ask.close(); assert.deepEqual(await ask([picture('a')]), ['a', 'error'], 'the first error, not the third');
  const answer = { id: 'm-t', role: 'assistant', source: { provider: 'strata-api', model: 'm', replayState: { blocks: ['signed'] } }, content: [{ type: 'reasoning', text: 'Hm.' }, { type: 'text', text: 'Yes.' }] };
  const claude = await chat('strata-api', (_, messages) => (/Hm\./.test(JSON.stringify(messages)) ? { code: 'INVALID_REQUEST', message: BOUND(1, 0) } : null)), requests = async () => { const end = (await claude([answer]))[1]; return [claude.count(), end]; };
  assert.deepEqual(await requests(), [2, 'stop']); assert.deepEqual(await requests(), [1, 'stop']);
  claude.close(); assert.deepEqual(await requests(), [2, 'stop']);
});

test('the pictures were not the reason: they stay, and what was left out before stays out', async () => {
  let every = false; const ask = await chat('strata-api', p => (every || p.includes('a') ? { code: 'INVALID_REQUEST', message: '400: no' } : null));
  assert.deepEqual(await ask([picture('a')]), ['a | ', 'stop']); every = true; assert.deepEqual(await ask([picture('a'), picture('b')]), ['b | ', 'error']);
  every = false; assert.deepEqual(await ask([picture('a'), picture('b')]), ['b', 'stop']);
  ask.close(); assert.deepEqual(await ask([picture('a'), picture('b')]), ['a b | b', 'stop'], 'a chat that is opened again tries them once more');
});

test('the note for the person does not harm the saved chat: after a restart it goes on', { skip, timeout: 120_000 }, async t => {
  const fake = await fakeProvider({ protocol: 'openai-chat', script: ({ body }) => (/"image_url"/.test(JSON.stringify(body)) ? { status: 400, error: { message: 'Could not process image' } } : { text: 'ANSWER' }) });
  const r = await rig(t, fake, { conn: { protocol: 'openai-chat' }, model: { vision: true, contextMax: 64000 } });
  const images = [{ name: 'a.png', url: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==' }];
  assert.match(textOf(await r.run('LOOK AT IT', { images })), /^\s*The model server refused one or more pictures of this chat, so this answer was written without them\.\s+ANSWER$/);
  await r.bridge.close();
  const { createAgentBridge } = await load('server/agent/agent-bridge.mjs'), again = createAgentBridge({ dataDir: r.dir, localInstances: () => [], connections: () => [r.connection], env: process.env, startTimeoutMs: 90_000 }); t.after(() => again.close());
  const frames = []; await again.runTurn({ chatId: 'c', message: 'GO ON', workspacePath: r.ws, mode: 'bypass', choice: { connectionId: 'paid', modelId: 'm' }, onFrame: f => frames.push(f) });
  assert.match(textOf(frames), /ANSWER$/, JSON.stringify(frames.at(-1))); assert.match(JSON.stringify(fake.requests.at(-1).body.messages), /LOOK AT IT.*A picture stood here.*ANSWER.*GO ON/, 'it is the same session');
});
