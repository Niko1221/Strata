/**
 * The window and the longest reply of a saved connection, and what the host says at a limit:
 *  - a server that did not answer the question about its window is asked again after 15 seconds; a definite "no" waits 5 minutes as before;
 *  - an Anthropic connection saved without limits is asked for them, in its own way (x-api-key, one model by its ID);
 *  - a server whose model list hangs holds up no message when everything the turn needs is saved;
 *  - a plain chat asks for no longer reply than the window has room for, and one whose answer was cut at the length limit says so;
 *  - a summary threshold the Harness refuses (its kept part is 0.16) is not accepted;
 *  - a request that is too big is a 413 on the routes with their own error answer too.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer as createHttp } from 'node:http';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createVisionProbe } from '../server/vision-probe.mjs';
import { createModelProviders } from '../server/model-providers.mjs';
import { setCompactionChoice, thresholdRatio } from '../server/agent/profile.mjs';
import { withPlainStatus } from '../server/agent/status.mjs';
import { storeFailure } from '../server/chat-store.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const ok = body => ({ ok: true, status: 200, json: async () => body });
const no = status => ({ ok: false, status, json: async () => ({}) });
const own = { id: 'c', kind: 'custom', protocol: 'openai-chat', baseUrl: 'http://127.0.0.1:1/v1' };

test('a question about the window that was not answered is asked again after 15 seconds', async () => {
  const props = { default_generation_settings: { n_ctx: 32768 } };
  const down = {
    'nothing listens yet': () => { throw new Error('refused'); },
    'the server refuses while it loads': () => no(503),
    'a llama-server that loads lists its model and refuses /props': url => (/props/.test(url) ? no(503) : ok({ data: [{ id: 'm' }] })),
  };
  for (const [name, loading] of Object.entries(down)) {
    let now = 1_000_000, up = false, asked = 0;
    const probe = createVisionProbe({ now: () => now, fetcher: async url => { asked++; return up ? ok(/props/.test(url) ? props : { data: [{ id: 'm' }] }) : loading(url); } });
    await probe.check(own, 'm');
    up = true; const first = asked;
    now += 10_000; await probe.check(own, 'm');
    assert.equal(asked, first, `${name}: not with every message`);
    now += 6_000; await probe.check(own, 'm');
    assert.equal(probe.knownContext(own, 'm'), 32768, name);
    const second = asked; now += 200_000; await probe.check(own, 'm');
    assert.equal(asked, second, `${name}: an answer holds`);
  }
});

test('a server that answers without a window is asked every 5 minutes, and a look that fails keeps what it said before', async () => {
  let now = 1_000_000, asked = 0, up = true;
  const row = { id: 'm', max_output_tokens: 4096, capabilities: { vision: false }, supported_parameters: ['reasoning'] };
  const probe = createVisionProbe({ now: () => now, fetcher: async url => { asked++; if (!up) throw new Error('refused'); return /props/.test(url) ? no(404) : ok({ data: [row] }); } });
  await probe.check(own, 'm');
  const first = asked; now += 60_000; await probe.check(own, 'm');
  assert.equal(asked, first, 'a clear "no" is an answer');
  up = false; now += 300_000;
  assert.equal(await probe.check(own, 'm'), false, 'it does not read pictures, also while it restarts');
  assert.ok(asked > first);
  assert.deepEqual([probe.knownThinks(own, 'm'), probe.knownOutput(own, 'm')], [true, 4096]);
});

test('a late look that failed does not wipe what another look got meanwhile', async () => {
  let hung; const answer = { data: [{ id: 'm', context_length: 32768, max_output_tokens: 4096, supported_parameters: ['reasoning'] }] };
  const probe = createVisionProbe({ fetcher: async () => (hung ? ok(answer) : new Promise((_, no) => { hung = no; })) });
  const early = probe.check(own, 'm');
  await probe.check(own, 'm');
  hung(new Error('timed out')); await early;
  assert.deepEqual([probe.knownContext(own, 'm'), probe.knownThinks(own, 'm'), probe.knownOutput(own, 'm')], [32768, true, 4096]);
});

test('the model list asks again after a look that failed, one look at a time, and not after an answer; with a saved window it waits 5 minutes', async () => {
  let now = 1_000_000, up = false;
  const probe = createVisionProbe({ now: () => now, fetcher: async url => { if (!up) throw new Error('refused'); return /props/.test(url) ? no(404) : ok({ data: [{ id: 'm' }] }); } });
  const look = conn => { const may = probe.mayAsk(conn, 'm'); return may ? probe.check(conn, 'm').then(() => true) : false; };
  assert.equal(probe.mayAsk(own, 'm'), true);
  const first = look(own); assert.equal(probe.mayAsk(own, 'm'), false, 'a look is on its way'); await first;
  now += 10_000; assert.equal(await look(own), false);
  up = true; now += 6_000; assert.equal(await look(own), true);
  now += 3_600_000; assert.equal(await look(own), false, 'the server said that it does not know');
  up = false; const typed = { ...own, id: 'typed', models: [{ id: 'm', contextMax: 32768 }] };
  assert.equal(await look(typed), true); now += 200_000; assert.equal(await look(typed), false); now += 100_000; assert.equal(await look(typed), true);
});

const CLAUDE = { type: 'model', id: 'claude-opus-5-6', display_name: 'Claude Opus 5.6', max_input_tokens: 1_000_000, max_tokens: 128_000, capabilities: { image_input: { supported: true }, thinking: { supported: true, types: { adaptive: { supported: true } } } } };

test('an Anthropic model is asked for by its ID, with the headers of that API; an older server is asked for its list', async () => {
  const conn = { id: 'a', kind: 'provider', protocol: 'anthropic', baseUrl: 'https://api.anthropic.com/v1', apiKey: 'k' };
  const seen = [];
  const probe = createVisionProbe({ fetcher: async (url, init) => { seen.push([url, init.redirect]); assert.equal(init.headers['x-api-key'], 'k'); assert.ok(init.headers['anthropic-version']); assert.equal(init.headers.authorization, undefined); return ok(CLAUDE); } });
  assert.equal(await probe.check(conn, 'claude-opus-latest'), true, 'an alias gets the row of its model');
  assert.deepEqual([probe.knownContext(conn, 'claude-opus-latest'), probe.knownOutput(conn, 'claude-opus-latest'), probe.knownThinks(conn, 'claude-opus-latest')], [1_000_000, 128_000, true]);
  assert.deepEqual(seen, [['https://api.anthropic.com/v1/models/claude-opus-latest', 'error']], 'one question, and the key never follows a redirect');
  const rows = [...Array.from({ length: 30 }, (_, i) => ({ id: `other-${i}` })), CLAUDE];   // in pages of 20, as the real one
  const older = createVisionProbe({ fetcher: async url => { const u = new URL(url); return u.pathname.endsWith('/models') ? ok({ data: rows.slice(0, Number(u.searchParams.get('limit') ?? 20)) }) : no(404); } });
  await older.check(conn, CLAUDE.id);
  assert.equal(older.knownContext(conn, CLAUDE.id), 1_000_000);
});

test('a plain chat that was cut says so before it ends; a whole or a stopped answer gets no such line', () => {
  const run = done => { const out = []; const f = withPlainStatus(x => out.push(x)); f({ type: 'start' }); f({ type: 'delta', text: 'Half of the' }); f({ requestId: 'r', ...done }); f.dispose(); return out.filter(x => x.type !== 'status'); };
  const cut = run({ type: 'done', finishReason: 'length', tokensOut: 8192 });
  assert.deepEqual(cut.map(f => f.type), ['start', 'delta', 'delta', 'done']);
  assert.match(cut[2].text, /^\n\nThe reply reached its length limit \(8,192 tokens\) and was cut off\. Say “continue” to go on\.$/);
  assert.equal(cut[2].requestId, 'r');
  assert.ok(cut[2].key && Array.isArray(cut[2].values), 'the page can say it in the language of the person');
  for (const done of [{ type: 'done', finishReason: 'stop' }, { type: 'done', finishReason: 'length', cancelled: true }, { type: 'error', message: 'x' }]) assert.equal(run(done).length, 3);
});

test('a reply that was cut while the model still thought is a cut reply, not a model without text', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'strata-limits-')); t.after(() => rmSync(directory, { recursive: true, force: true }));
  const stream = reason => new Response(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { reasoning_content: 'hm' }, finish_reason: reason }] })}\n\ndata: [DONE]\n\n`);
  let reason = 'length';
  const s = createModelProviders({ directory, fetchImpl: async () => stream(reason) });
  const c = s.save({ kind: 'custom', name: 'A', baseUrl: 'http://127.0.0.1:1/v1', protocol: 'openai-chat', models: [{ id: 'm' }] }).connections[0];
  const say = () => s.stream({ selection: { connectionId: c.id, modelId: 'm' }, message: 'x', onFrame: () => {} });
  assert.equal((await say()).finishReason, 'length');
  reason = 'stop'; await assert.rejects(say, /returned no final answer/);
});

/** A provider with one saved model, and what it was asked last. `reply` gives the events of the stream. */
function plainChat(t, protocol, reply, known = {}, model = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'strata-limits-')); t.after(() => rmSync(directory, { recursive: true, force: true }));
  let asked;
  const s = createModelProviders({ directory, ...known, fetchImpl: async (_, init) => { asked = JSON.parse(init.body); return new Response(reply().map(d => `data: ${JSON.stringify(d)}\n\n`).join('')); } });
  const c = s.save({ kind: 'custom', name: 'A', baseUrl: 'http://127.0.0.1:1/v1', protocol, models: [{ id: 'm', ...model }] }).connections[0];
  return async (message, history = []) => ({ ...await s.stream({ selection: { connectionId: c.id, modelId: 'm' }, message, history, onFrame: () => {} }), asked });
}
const claudeSays = stop_reason => [{ type: 'content_block_delta', delta: { text: 'Half' } }, { type: 'message_delta', delta: { stop_reason } }, { type: 'message_stop' }];
const openaiSays = finish_reason => [{ choices: [{ index: 0, delta: { content: 'Half' } }] }, { choices: [{ index: 0, delta: {}, finish_reason }] }];

test('every word of a server for "cut off" counts as cut, the others do not', async t => {
  let word; const claude = plainChat(t, 'anthropic', () => claudeSays(word)), openai = plainChat(t, 'openai-chat', () => openaiSays(word));
  for (const [say, cut, whole] of [[claude, ['max_tokens', 'model_context_window_exceeded'], ['end_turn', 'stop_sequence']], [openai, ['length', 'max_tokens', 'model_length'], ['stop']]]) {
    for (word of cut) assert.equal((await say('x')).finishReason, 'length', word);
    for (word of whole) assert.equal((await say('x')).finishReason, 'stop', word);
  }
});

test('a plain chat asks Anthropic for no longer reply than the window has room for', async t => {
  const window = 200_000, longest = 64_000, long = Array.from({ length: 29 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'word '.repeat(4000) }));
  const known = { knownOutput: () => longest, knownContext: () => window }, say = plainChat(t, 'anthropic', () => claudeSays('end_turn'), known);
  assert.equal((await say('short')).asked.max_tokens, longest);
  const { asked } = await say('go on', long);   // about 145,000 tokens
  assert.ok(asked.max_tokens >= 8192 && Math.ceil(JSON.stringify(asked.messages).length / 4) + asked.max_tokens <= window, String(asked.max_tokens));
  const cjk = (await say('go on', [{ role: 'user', content: '字'.repeat(145_000) }])).asked.max_tokens;
  assert.ok(cjk >= 8192 && 145_000 + cjk <= window, String(cjk));
  // numbers the person saved are fitted too, and a small one is never raised
  assert.ok((await plainChat(t, 'anthropic', () => claudeSays('end_turn'), {}, { contextMax: window, maxOutput: longest })('go on', long)).asked.max_tokens < longest);
  assert.equal((await plainChat(t, 'anthropic', () => claudeSays('end_turn'), known, { maxOutput: 1000 })('go on', long)).asked.max_tokens, 1000);
  assert.equal((await plainChat(t, 'anthropic', () => claudeSays('end_turn'))('go on', long)).asked.max_tokens, 8192, 'nothing is known');
});

test('the lowest summary threshold is 0.17: below it the Harness does not start a chat', () => {
  try {
    for (const low of [0.1, 0.15, 0.16]) {
      setCompactionChoice({ thresholdRatio: low });
      assert.equal(thresholdRatio({}), 0.8, `saved ${low} by an older version`);
      setCompactionChoice({});
      assert.equal(thresholdRatio({ STRATA_COMPACTION_THRESHOLD_RATIO: String(low) }), 0.8, `environment ${low}`);
    }
    setCompactionChoice({ thresholdRatio: 0.17 });
    assert.equal(thresholdRatio({}), 0.17);
  } finally { setCompactionChoice({}); }
});

test('a chat file over the limit is a 413 as well', () => {
  const failure = storeFailure(Object.assign(new Error('That upload is too big.'), { status: 413, code: 'too-big' }));
  assert.deepEqual([failure.status, failure.code, failure.message], [413, 'too-big', 'That upload is too big.']);
});

/* ---------------------------------------------------------------- the real host --- */

const HARNESS = process.env.STRATA_HARNESS_DIR && resolveHarness({ env: process.env }).ok ? process.env.STRATA_HARNESS_DIR : null;
const freePort = () => new Promise(r => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => r(p)); }); });

/**
 * Anthropic's API as far as it counts here: a key is needed, one model by its ID (any that begins with "claude-"), a streamed answer; "long" is cut
 * at the limit. Under /own it is a server of the OpenAI style whose list names a longest reply as big as the window. `looks`: what was asked for.
 */
async function anthropic() {
  const requests = [], looks = [];
  const server = createHttp(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    const json = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.url.startsWith('/own/')) {
      if (req.method === 'GET') { looks.push(req.url); return req.url === '/own/v1/models' ? json(200, { data: [{ id: 'own', context_length: 32768, max_completion_tokens: 32768 }] }) : json(404, {}); }
      requests.push(JSON.parse(raw)); res.writeHead(200, { 'content-type': 'text/event-stream' });
      for (const d of [{ choices: [{ index: 0, delta: { role: 'assistant', content: 'hi' } }] }, { choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 9, completion_tokens: 2 } }]) res.write(`data: ${JSON.stringify({ id: 'x', ...d })}\n\n`);
      return res.end('data: [DONE]\n\n');
    }
    if (!req.headers['x-api-key'] || !req.headers['anthropic-version']) return json(401, { type: 'error', error: { type: 'authentication_error', message: 'x-api-key header is required' } });
    if (req.method === 'GET') { const id = /^\/v1\/models\/(claude-.+)$/.exec(req.url)?.[1]; looks.push(id ?? req.url); return id ? json(200, { ...CLAUDE, id }) : json(404, {}); }
    if (!req.url.startsWith('/v1/messages')) return json(404, {});
    const body = JSON.parse(raw); requests.push(body);
    const stop_reason = JSON.stringify(body.messages.at(-1)).includes('long') ? 'max_tokens' : 'end_turn';
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const ev = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`);
    ev('message_start', { message: { id: 'msg', type: 'message', role: 'assistant', model: body.model, content: [], stop_reason: null, usage: { input_tokens: 9, output_tokens: 1 } } });
    ev('content_block_start', { index: 0, content_block: { type: 'text', text: '' } });
    ev('content_block_delta', { index: 0, delta: { type: 'text_delta', text: 'The first half' } });
    ev('content_block_stop', { index: 0 });
    ev('message_delta', { delta: { stop_reason, stop_sequence: null }, usage: { output_tokens: 20 } });
    ev('message_stop', {}); res.end();
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${server.address().port}/v1`, own: `http://127.0.0.1:${server.address().port}/own/v1`, requests, looks, close: () => new Promise(r => { server.closeAllConnections(); server.close(r); }) };
}

const SHELL = 'a'.repeat(40);   // what the window program shows
async function startHost(t) {
  const home = mkdtempSync(join(tmpdir(), 'strata-limits-')), ws = join(home, 'workspace'); mkdirSync(ws);
  mkdirSync(join(home, 'data')); writeFileSync(join(home, 'data', 'state.json'), JSON.stringify({ agentChat: { thresholdRatio: 0.1 } }));   // saved by an older version
  const port = await freePort(), base = `http://127.0.0.1:${port}`;
  const env = { ...process.env, STRATA_HOME: home, STRATA_PORT: String(port), STRATA_WORKSPACE: ws, STRATA_REAL_ENGINE: '0', STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'), LOCALAPPDATA: join(home, 'Local'), APPDATA: join(home, 'Roaming'), USERPROFILE: home, HOME: home, TEMP: home, TMP: home,
    STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()), STRATA_SHUTDOWN_TOKEN: SHELL };
  const child = spawn(process.execPath, [resolve(import.meta.dirname, '..', 'server', 'index.mjs')], { env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  let log = ''; child.stdout.on('data', d => { log += d; }); child.stderr.on('data', d => { log += d; });
  t.after(async () => {
    if (child.exitCode === null) {
      if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }); else child.kill('SIGTERM');
      if (child.exitCode === null && child.signalCode === null) await new Promise(r => child.once('exit', r));
    }
    try { rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ }
  });
  for (let i = 0; i < 400; i++) {
    try { if ((await fetch(`${base}/api/health`)).ok) break; } catch { /* not up yet */ }
    if (child.exitCode !== null) throw new Error(`the host exited: ${log.slice(-500)}`);
    await new Promise(r => setTimeout(r, 100));
  }
  const send = async (method, path, body) => { const res = await fetch(base + path, { method, headers: { 'content-type': 'application/json', 'x-strata-client': 'ui', 'x-strata-shutdown': SHELL }, ...(method === 'GET' ? {} : { body: typeof body === 'string' ? body : JSON.stringify(body) }) }); const text = await res.text(); return { status: res.status, text }; };
  const chat = async body => (await send('POST', '/api/chat/stream', { history: [], ...body })).text.split('\n').filter(Boolean).map(l => JSON.parse(l));
  return { send, chat, ws };
}

test('route: a saved Anthropic connection without limits runs with its real ones, a cut answer says so, and limits are refused with their own code', { timeout: 180_000 }, async t => {
  const api = await anthropic(); t.after(() => api.close());
  const host = await startHost(t);
  const saved = await host.send('POST', '/api/model-providers', { kind: 'custom', name: 'Claude', baseUrl: api.url, protocol: 'anthropic', apiKey: 'k', models: [{ id: CLAUDE.id }] });
  assert.equal(saved.status, 200);
  const remoteModel = { connectionId: JSON.parse(saved.text).connections[0].id, modelId: CLAUDE.id };

  const plain = await host.chat({ sessionId: 'plain', message: 'something long', remoteModel, agent: false });
  assert.equal(plain.find(f => f.type === 'start').contextMax, 1_000_000);
  assert.equal(api.requests[0].max_tokens, 128_000);
  assert.match(plain.filter(f => f.type === 'delta').map(f => f.text).join(''), /^The first half\n\nThe reply reached its length limit \(20 tokens\) and was cut off\./);
  assert.equal(plain.at(-1).type, 'done');

  // The list of the page asks for a model that nobody has used yet. The others are saved so that the list has nothing to ask (window, pictures and thinking are known).
  const typed = { contextMax: 1_000_000, vision: true, reasoning: true };
  await host.send('POST', '/api/model-providers', { kind: 'custom', name: 'More', baseUrl: api.url, protocol: 'anthropic', apiKey: 'k',
    models: [{ id: 'claude-listed' }, ...['plain', 'agent', 'skip'].map(id => ({ id: `claude-${id}`, ...typed })), { id: 'claude-typed', ...typed, maxOutput: 8000 }] });
  await host.send('POST', '/api/model-providers', { kind: 'custom', name: 'Own', baseUrl: api.own, protocol: 'openai-chat', models: [{ id: 'typed', ...typed }] });
  const all = JSON.parse((await host.send('GET', '/api/model-providers')).text).connections, use = (name, modelId) => ({ connectionId: all.find(c => c.name === name).id, modelId });
  await t.waitFor(() => assert.ok(api.looks.includes('claude-listed')), { timeout: 10_000 });
  assert.deepEqual(api.looks.filter(x => /plain|agent|skip|typed|own/.test(x)), []);
  await host.chat({ sessionId: 'p2', message: 'hi', remoteModel: use('More', 'claude-plain'), agent: false });
  assert.equal(api.requests.at(-1).max_tokens, 128_000, 'a plain chat asks for what is not saved');
  for (const [name, id] of [['More', 'claude-typed'], ['Own', 'typed']]) assert.equal((await host.chat({ sessionId: `t-${id}`, message: 'hi', remoteModel: use(name, id), agent: false })).at(-1).type, 'done');
  assert.deepEqual(api.looks.filter(x => /typed|own/.test(x)), [], 'nothing is missing: no question, so a list that hangs holds up no message');

  const old = JSON.parse((await host.send('GET', '/api/agent/compaction')).text);
  assert.deepEqual([old.choice.thresholdRatio, old.source.thresholdRatio, old.effective.thresholdRatio], [null, 'default', 0.8], 'a saved 0.1 of an older version counts as Automatic');
  assert.equal((await host.send('POST', '/api/agent/compaction', { thresholdRatio: 0.16 })).status, 400);
  assert.equal((await host.send('POST', '/api/agent/compaction', { thresholdRatio: 0.17 })).status, 200);
  if (HARNESS) {   // with the lowest threshold: the Harness takes it
    const agent = await host.chat({ sessionId: 'agent', message: 'hello', remoteModel, workspaceId: null, mode: 'bypass' });
    assert.equal(agent.find(f => f.type === 'start')?.contextMax, 1_000_000, JSON.stringify(agent.filter(f => f.type === 'error')));
    assert.equal(api.requests.at(-1).max_tokens, 128_000);
    const ask = async (chatId, model) => { const frames = await host.chat({ sessionId: chatId, message: 'hello', remoteModel: model, workspaceId: null, mode: 'bypass' }); assert.equal(frames.at(-1).type, 'done', JSON.stringify(frames.at(-1))); return api.requests.at(-1); };
    assert.equal((await ask('agent-2', use('More', 'claude-agent'))).max_tokens, 128_000, 'the agent asks for what is not saved');
    await ask('agent-3', use('More', 'claude-typed'));
    assert.ok(!api.looks.includes('claude-typed'), 'nothing is missing: no question');
    // a server of the person whose list names the whole window as its longest reply: a quarter of a small window is kept for the reply, and with an empty chat it may take half
    await host.send('POST', '/api/model-providers', { kind: 'custom', name: 'Home', baseUrl: api.own, protocol: 'openai-chat', models: [{ id: 'own' }] });
    const home = JSON.parse((await host.send('GET', '/api/model-providers')).text).connections.find(c => c.name === 'Home');
    const req = await ask('agent-4', { connectionId: home.id, modelId: 'own' });
    assert.equal(req.max_tokens ?? req.max_completion_tokens, 16_384);
    const skip = await host.send('POST', '/api/timeskip/start', { prompt: 'hello', workspace: host.ws, remoteModel: use('More', 'claude-skip') });
    assert.equal(skip.status, 200, skip.text); assert.ok(api.looks.includes('claude-skip'), 'Time-skip asks as well');
    await host.send('POST', '/api/timeskip/stop', { id: JSON.parse(skip.text).run.id });
  } else t.diagnostic('without STRATA_HARNESS_DIR: only the plain chat was tried');

  const big = JSON.stringify({ x: 'x'.repeat(4.2 * 1024 * 1024) });
  for (const [method, path] of [['POST', '/api/tasks'], ['PATCH', '/api/tasks/some-task'], ['PUT', '/api/agent/tools'], ['POST', '/api/agent/tools/custom'], ['PATCH', '/api/agent/tools/custom/one'], ['POST', '/api/model-providers'],
    ['POST', '/api/local-models/inspect'], ['POST', '/api/serving/share'], ['POST', '/api/serving/tunnel'], ['POST', '/api/workspaces/pick'], ['PATCH', '/api/native'], ['POST', '/api/app/drop'], ['POST', '/api/monitor/snapshot']]) {
    const res = await host.send(method, path, path.endsWith('snapshot') ? JSON.stringify({ x: 'x'.repeat(25.2 * 1024 * 1024) }) : big);
    assert.deepEqual([path, res.status], [path, 413]); assert.match(res.text, /This request is too big/);
  }
  assert.equal((await host.send('POST', '/api/tasks', {})).status, 400, 'a task that is only wrong stays a 400');
});
