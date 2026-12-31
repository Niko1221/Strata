// One odd reply must not end a chat for good. The model server here is as strict as online providers are: it refuses a request whose history holds a call
// with a name outside [A-Za-z0-9_-]{1,64}, arguments that are no JSON object, or half a sign, in the arguments too. After each odd reply the next message is answered.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setImmediate } from 'node:timers/promises';
import { zstdCompressSync, zstdDecompressSync } from 'node:zlib';
import { GatewayClient } from '../server/agent/gateway-client.mjs';
import { followSession } from '../server/agent/session-follow.mjs';
import * as streamRepair from '../server/agent/plugins/strata-stream-repair.mjs';
import { buildTitleMessages } from '../server/chat-title.mjs';
import { proxyCompletion } from '../server/inference.mjs';
import { createModelProviders } from '../server/model-providers.mjs';
import { runVisualBrowserTurn } from '../server/visual-agent-loop.mjs';
import { DONE, live, piece, rig, sse, textOf } from './helpers/stream-rig.mjs';

const half = v => (typeof v === 'string' ? !v.isWellFormed() : !!v && typeof v === 'object' && Object.values(v).some(half));
function refused(body) {
  if (half(body)) return 'half a sign';
  for (const { function: f } of body.messages.flatMap(m => m.tool_calls ?? [])) {
    if (!/^[\w-]{1,64}$/.test(f.name)) return `name ${f.name}`;
    try { const args = JSON.parse(f.arguments); if (args.constructor !== Object) return 'arguments'; if (half(args)) return 'half a sign in the arguments'; } catch { return 'arguments'; }
  }
}
const call = (name, args = '{}', id = 'q1') => piece({ tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: args } }] }) + piece({}, 'tool_calls');
const usage = more => piece({ content: 'Fine.' }, 'stop') + `data: ${JSON.stringify({ id: 'c', choices: [], usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15, ...more } })}\n\n`;
const file = '{"file_path":"a.txt"}';
const cases = {
  dot: call('multi_tool_use.parallel'), colon: call('default_api:read', file), umlaut: call('lösche'), empty: call(''), long: call('read_' + 'x'.repeat(20_000)), proto: call('__proto__'), number: call(5),
  fraction: usage({ prompt_tokens: 12.5 }), minus: usage({ completion_tokens: -3 }), text: usage({ prompt_tokens: 7000, prompt_tokens_details: { cached_tokens: '3' } }),   // 6997 and "3" are 69973: too much for this window
  speed: usage({ prompt_tokens: 7000, completion_tokens_per_sec: 12.5, cost: 0.01, prompt_tokens_details: { cached_tokens: null } }), escape: call('write', String.raw`{"file_path":"half.js","content":"/[\ud800-\udbff]/ // Gr\u00fc\u00dfe \ud83d\ude00"}`),
  choice: piece({ content: 'Fine.' }) + 'data: {"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop","usage":{"prompt_tokens":7000,"cached_tokens":"3","completion_tokens":5}}]}\n\n',
  object: call('read', { file_path: 'a.txt' }), id: call('read', file, 5), card: call('read', '{"file_path":{"toString":5}}'),
};

test('after an odd reply the chat goes on', { ...live, timeout: 120_000 }, async t => {
  const why = [], played = [];
  const r = await rig(t, (n, body, res) => {
    const no = refused(body), name = /CASE (\w+)/.exec(body.messages.slice(body.messages.findLastIndex(m => m.role === 'assistant') + 1).map(textOf).join(' '))?.[1];
    if (name) played.push(name);
    if (no) { why.push(no); res.writeHead(400, { 'content-type': 'application/json' }); return res.end(JSON.stringify({ error: { message: 'invalid request: ' + no, type: 'invalid_request_error' } })); }
    sse(res, cases[name] || piece({ content: 'Answered.' }, 'stop'));
  });
  writeFileSync(join(r.ws, 'a.txt'), 'one\ntwo\n');
  const say = async (chatId, message) => { const from = r.frames.length, end = await r.say('runTurn', { chatId, message }), said = r.frames.slice(from); return { end, text: said.filter(f => f.type === 'delta').map(f => f.text).join(''), cards: said.filter(f => f.type === 'agent-tool').map(f => f.tool) }; };
  for (const name of Object.keys(cases)) await t.test(name, async () => {
    const first = await say(name, 'CASE ' + name); assert.equal(played.at(-1), name);
    if (name === 'card') { assert.match(first.end.message, /stopped unexpectedly/, 'plain words, and the host lives'); assert.match(r.log.join('\n'), /session\/follow could not be read: TypeError/, 'it stands in the log'); } else assert.equal(first.end.type, 'done', first.end.message);
    assert.ok(first.cards.every(c => c.verb && /^[\w-]{1,64}$/.test(c.name)), 'each card says what it does');
    if (cases[name].includes('"usage"')) assert.deepEqual([first.end.tokensIn, first.end.usageSource], name === 'speed' ? [7000, 'reported'] : [null, 'unavailable'], 'only counts are counted');
    if (['object', 'id', 'escape'].includes(name)) assert.equal(first.cards.at(-1).state, 'done', 'the call is a good one: it ran');
    const next = await say(name, 'And now?'); assert.deepEqual([next.end.type, next.text, why.splice(0)], ['done', 'Answered.', []], next.end.message);
  });
});

/** The log is many compressed frames, one behind the other; each begins with the same four bytes. */
function editLog(dir, change) {
  const root = join(dir, 'agent/home/sessions'), name = readdirSync(root, { recursive: true }).find(f => /session\.v\d+\.jsonl\.zstd$/.test(f)), data = readFileSync(join(root, name)), parts = [];
  for (let i = 0, next; i >= 0 && i < data.length; i = next) { next = data.indexOf(Buffer.from([0x28, 0xb5, 0x2f, 0xfd]), i + 4); parts.push(zstdDecompressSync(data.subarray(i, next < 0 ? data.length : next)).toString('utf8')); }
  const edited = parts.map(change); assert.notDeepEqual(edited, parts); writeFileSync(join(root, name), Buffer.concat(edited.map(p => zstdCompressSync(p))));
}
for (const [what, change] of [['a count that is none', text => text.replace(/"inputTokens":\d+/g, '"inputTokens":12.5')], ['a broken line', text => text.replace('"type":"assistant/message"', '"type":')]]) test(`a chat whose log holds ${what} goes on from what the person sees`, live, async t => {
  const r = await rig(t, (n, body, res) => sse(res, piece({ content: 'Answered.' }, 'stop'))), history = [{ role: 'user', content: 'My dog is called Bello.' }, { role: 'assistant', content: 'Answered.' }];
  await r.say('runTurn', { message: 'My dog is called Bello.' }); await r.again(dir => editLog(dir, change));
  await assert.rejects(r.say('runTurn', { message: 'And now?', history }), { code: 'session-damaged' }, 'the person reads what to do'); assert.match(r.log.join('\n'), /is damaged and was set aside/);
  assert.equal((await r.say('runTurn', { message: 'And now?', history })).type, 'done'); assert.match(JSON.stringify(r.seen.at(-1).body.messages), /Bello/);
});
test('a chat whose log holds a call from an older version that providers refuse works again', live, async t => {
  const why = [], r = await rig(t, (n, body, res) => { why.push(refused(body)); sse(res, body.messages.some(m => m.role === 'tool') || n > 2 ? piece({ content: 'Answered.' }, 'stop') : ['{}', String.raw`{"q":"\ud83d"}`].map((args, index) => piece({ tool_calls: [{ index, id: 'q' + index, type: 'function', function: { name: index ? 'half' : 'no_such_tool', arguments: args } }] })).join('') + piece({}, 'tool_calls')); });
  await r.say('runTurn', { message: 'My dog is called Bello.' });
  await r.again(dir => editLog(dir, text => text.replaceAll('"no_such_tool"', '"multi_tool_use.parallel"')));
  assert.equal((await r.say('runTurn', { message: 'What is my dog called?' })).type, 'done'); assert.deepEqual(r.seen.at(-1).body.messages.flatMap(m => m.tool_calls ?? []).map(c => [c.function.name, c.function.arguments]), [['multi_tool_use_parallel', '{}'], ['half', '{"q":"\ufffd"}']]); assert.deepEqual(why.filter(Boolean), []);
});

test('half a sign goes out as a whole one, whoever wrote it; written code and whole signs stay', async t => {
  const hooks = {}, first = globalThis.fetch, sent = []; t.after(() => { globalThis.fetch = first; });
  globalThis.fetch = async (url, init) => { sent.push(init.body); return new Response(piece({ content: 'a' }, 'stop') + DONE); };
  streamRepair.apply({ on: (name, f) => { hooks[name] = f; } });
  const ask = body => fetch('http://x/v1/chat/completions', { method: 'POST', body: JSON.stringify(body) }).then(r => r.text());
  await ask({ tools: [{ description: 'plain \ud83d half \udc00\udc00' }], messages: ['\\ud83d', '\\\ud83d', '😀'] }); await ask({ messages: ['whole 😀'] });
  assert.deepEqual(sent.map(x => JSON.parse(x)), [{ tools: [{ description: 'plain \ufffd half \ufffd\ufffd' }], messages: ['\\ud83d', '\\\ufffd', '😀'] }, { messages: ['whole 😀'] }]);
  hooks.dispose();
});

// Chat mode asks the model from the host itself, without the Harness and its plugins.
test('half a sign goes out as a whole one in Chat mode too, from each place that asks a model', async t => {
  const first = globalThis.fetch, directory = mkdtempSync(join(tmpdir(), 'half-')), sent = []; t.after(() => { globalThis.fetch = first; rmSync(directory, { recursive: true, force: true }); });
  const answer = { 'openai-chat': piece({ content: 'Fine.' }, 'stop') + DONE, 'openai-responses': 'data: {"type":"response.output_text.delta","delta":"Fine."}\n\ndata: {"type":"response.completed"}\n\n', anthropic: 'data: {"type":"content_block_delta","delta":{"text":"Fine."}}\n\ndata: {"type":"message_stop"}\n\n' };
  let protocol = 'openai-chat'; const play = globalThis.fetch = async (url, init) => { sent.push(JSON.parse(init.body)); return new Response(answer[protocol]); };
  const words = { message: 'cut \ud83d', history: [{ role: 'user', content: 'older \ud83d' }, { role: 'assistant', content: 'whole 😀' }], systemPrompt: 'rules \udc00' }, service = createModelProviders({ directory, fetchImpl: play });
  const check = (what, n = 1) => { assert.equal(sent.length, n, what); for (const body of sent.splice(0)) { assert.equal(half(body), false, what); for (const s of ['cut \ufffd', 'older \ufffd', 'whole 😀', 'rules \ufffd']) assert.ok(JSON.stringify(body).includes(s), what + ': ' + s); } };
  await proxyCompletion({ baseUrl: 'http://x/v1', ...words, onFrame() {} }); check('own engine');
  for (protocol of Object.keys(answer)) {
    const { id } = service.save({ kind: 'custom', name: protocol, baseUrl: 'http://x/v1', protocol, models: [{ id: 'm' }] }).connections.at(-1);
    await service.stream({ selection: { connectionId: id, modelId: 'm' }, ...words, onFrame() {} }); check(protocol);
  }
  protocol = 'openai-chat'; await runVisualBrowserTurn({ visualBrowser: { getState: () => null }, sessionId: 'c', ...words, endpoint: { baseUrl: 'http://x/v1', modelId: 'm', label: 'M' }, onFrame() {}, fetcher: play }); check('browser beside the chat');
  for (const pad of ['', 'a']) assert.equal(half(buildTitleMessages(pad + '😀'.repeat(300), pad + '😀'.repeat(300))), false, 'the title of the chat');
});

test('a usage of the other two kinds of server that holds no counts stays out of the log too', async () => {
  const kept = []; for await (const c of streamRepair.repair((async function* () { for (const inputTokens of [12.5, -3, '3', 7]) yield { type: 'usage', usage: { inputTokens, outputTokens: 5 } }; })())) kept.push(c.usage.inputTokens);
  assert.deepEqual(kept, [7]);
});

test('an item that the app cannot read ends its own stream, not the whole app', async t => {
  let socket; const first = globalThis.WebSocket; t.after(() => { globalThis.WebSocket = first; });
  globalThis.WebSocket = class { readyState = 0; constructor() { socket = this; } send() {} close() { this.readyState = 3; } };
  const client = new GatewayClient({ baseUrl: 'http://127.0.0.1:9', token: 'x', log: text => told.push(text) }), errors = [], seen = [], told = []; t.after(() => client.close());
  const bad = client.openStream('session/follow', {}, { onItem: v => v.name.startsWith('x'), onError: e => errors.push(e.message) }), good = client.openStream('session/follow', {}, { onItem: v => seen.push(v) });
  socket.readyState = 1; socket.onopen(); await setImmediate();
  for (const s of [bad, good]) socket.onmessage({ data: JSON.stringify({ type: 'item', streamId: s.streamId, value: { name: 5 } }) });
  assert.deepEqual(errors, ['an event could not be read']); assert.match(told.join(), /session\/follow could not be read: TypeError: v\.name\.startsWith/); assert.deepEqual(seen, [{ name: 5 }]);
  // The connection broke and more than one page is missing: what is read later comes in another way.
  const rows = (from, to) => Array.from({ length: to - from + 1 }, (_, i) => ({ type: 'event', event: { seq: from + i } })), snapshot = (from, cursor) => ({ type: 'snapshot', header: { id: 's' }, cursor, records: rows(from, cursor), hasMore: from > 0 });
  client.rpc = async (method, { request }) => ({ records: rows(0, request.beforeSeq - 1) }); told.length = errors.length = 0;
  followSession(client, { address: { kind: 'session', sessionId: 's' } }, { onItem: item => { if (item.records.some(r => r.event.seq === 2)) item.name.startsWith('x'); }, onError: e => errors.push(e.message) }); await setImmediate();
  for (const value of [snapshot(0, 0), snapshot(5, 6)]) socket.onmessage({ data: JSON.stringify({ type: 'item', streamId: 's3', value }) });
  await setImmediate(); assert.deepEqual(errors, ['an event could not be read']); assert.match(told.join(), /session\/follow could not be read: TypeError/);
});
