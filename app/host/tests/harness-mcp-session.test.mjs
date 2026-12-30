// #6014, the desktop agent's side: an MCP server at an address that was restarted (the UE5 editor) forgot the session, and every tool
// call failed with "-32600 Unknown session id ...; client should reinitialize" until the model was unloaded. The staged Harness's MCP
// client is patched at staging (app/desktop/scripts/harness-mcp-session.mjs). The fixture is the exact MIT-licensed
// @deepseek-ai/dsh-mcp-client 0.2.1-alpha.3 lib/index.js (the same DeepSeek licence as fixtures/dsh-tool-fs-search-LICENSE), run here with
// its imports stubbed and a fake MCP server behind a fake SDK client: the module's own connection, reconnect and tool code is tested.
import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { runInNewContext } from 'node:vm';
import { HARNESS_MCP_SESSION_PATCH, patchStagedHarnessMcpSession, patchedMcpSource } from '../../desktop/scripts/harness-mcp-session.mjs';
import { mcpRows } from '../server/agent/profile.mjs';

const original = readFileSync(new URL('./fixtures/dsh-mcp-client-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const UNKNOWN = sid => `Error POSTing to endpoint: {"jsonrpc":"2.0","id":6,"error":{"code":-32600,"message":"Unknown session id '${sid}' for 'tools/call'; client should reinitialize"}}`;

/** A fake MCP server: sessions it knows, the calls it ran, and whether a call errors otherwise. */
function fakeServer() {
  return { sessions: new Set(), next: 1, ran: [], initialized: 0, restart() { this.sessions.clear(); }, failWith: null };
}

/** The module's code in a fresh context with its imports stubbed; returns its internal startConnection and the reconnect policy helper. */
function load(source, server) {
  const chain = new Proxy(function () {}, { get: () => chain, apply: () => chain });
  class Client {
    constructor() { this.onclose = undefined; this.transport = undefined; }
    async connect(transport) { if (server.away) throw new Error('fetch failed'); this.transport = transport; this.session = `s-${server.next++}`; server.sessions.add(this.session); server.initialized++; }
    getInstructions() { return ''; }
    getServerCapabilities() { return { tools: {} }; }
    async listTools() { return { tools: [{ name: 'echo', inputSchema: { type: 'object', properties: { text: { type: 'string' } } } }] }; }
    async callTool({ name, arguments: args }) {
      if (!server.sessions.has(this.session)) throw new Error(UNKNOWN(this.session));
      if (server.failWith) throw server.failWith;
      server.ran.push({ name, args, session: this.session });
      return server.answer ?? { content: [{ type: 'text', text: `ran ${args.text}` }] };
    }
    async close() { const t = this.transport; this.transport = undefined; if (t) this.onclose?.(); }
  }
  class StreamableHTTPClientTransport { constructor(url) { this.url = String(url); } async close() {} }
  const code = source.replace(/^import .*;\n/gm, '').replace(/^export \{[^}]*\};?\s*$/m, '') + '\n({ startConnection, resolveReconnectPolicy });';
  return runInNewContext(code, {
    z: chain, scopeOf: () => undefined, MAX_TIMER_DELAY_MS: 2 ** 31 - 1, Client, StreamableHTTPClientTransport,
    specTypeSchemas: { CallToolResult: { '~standard': { validate: value => ({ value }) } } },
    assertNever: v => { throw new Error(String(v)); }, StdioClientTransport: class {}, scrubbedParentEnv: () => ({}), createHash,
    isDeepStrictEqual: (a, b) => JSON.stringify(a) === JSON.stringify(b), isImageAdmissionError: () => false, assertSupportedJsonSchema: () => {},
    process, Buffer, URL, console, setTimeout, clearTimeout, Promise, Date,
  });
}

async function connect(t, source, { away = false, reconnect = { initialDelayMs: 20, maxDelayMs: 200, maxAttempts: 3 } } = {}) {
  const server = Object.assign(fakeServer(), { away }), mod = load(source, server), tools = new Map(), log = [];
  const ctx = { logger: { info: m => log.push(m), warn: m => log.push(m), error: m => log.push(m) }, tools: { register: d => { tools.set(d.name, d); return () => tools.delete(d.name); } } };
  const conn = mod.startConnection(ctx, { serverName: 'ue5', transport: 'streamable-http', url: 'http://127.0.0.1:9/mcp', toolCallTimeoutMs: 60000 },
    mod.resolveReconnectPolicy(reconnect, 'test'));
  t.after(() => conn.dispose());
  await conn.ready;
  const call = async text => { const tool = tools.get('mcp__ue5__echo'); assert.ok(tool, 'the tool is registered'); return tool.execute({ text }, { signal: AbortSignal.timeout(5000) }); };
  return { server, tools, log, call };
}
const until = async (check, ms = 2000) => { const end = Date.now() + ms; while (!check()) { if (Date.now() > end) return false; await new Promise(r => setTimeout(r, 10)); } return true; };

test('the pinned source and the patch: one exact place for every edit, and a second run refuses', () => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_MCP_SESSION_PATCH.beforeSha256, 'the fixture is the pinned file');
  assert.throws(() => patchedMcpSource(patchedMcpSource(original)), /expected exactly one/);
});

test('unpatched (the bug): after the server restarts, every call fails and the session is never renewed', async t => {
  const { server, call } = await connect(t, original);
  assert.equal((await call('a')).content[0].text, 'ran a');
  server.restart();
  for (const text of ['b', 'c']) await assert.rejects(call(text), /Unknown session id/);
  await new Promise(r => setTimeout(r, 200));
  await assert.rejects(call('d'), /Unknown session id/);
  assert.equal(server.initialized, 1);
});

test('patched: the refused call fails once, the client starts a new session, the next call runs; nothing runs twice', async t => {
  const { server, call, log, tools } = await connect(t, patchedMcpSource(original));
  assert.equal((await call('a')).content[0].text, 'ran a');
  server.restart();
  await assert.rejects(call('b'), /nothing was done.* try once more in a moment/, 'the refused call is not sent again');
  assert.ok(await until(() => server.initialized === 2 && tools.has('mcp__ue5__echo')), 'a new initialize and a new tool list');
  assert.equal((await call('c')).content[0].text, 'ran c');
  assert.deepEqual(server.ran.map(r => r.args.text), ['a', 'c'], 'b never ran, c ran once');
  assert.notEqual(server.ran[0].session, server.ran[1].session);
  assert.ok(log.some(m => /no longer knows this session/.test(m)), log.join('\n'));
});

test('patched: a 404 answer counts as an expired session too', async t => {
  const { server, call } = await connect(t, patchedMcpSource(original));
  server.failWith = Object.assign(new Error('Error POSTing to endpoint (HTTP 404): Session not found'), { code: 404 });
  await assert.rejects(call('x'), /nothing was done/);
  server.failWith = null;
  assert.ok(await until(() => server.initialized === 2));
  assert.equal((await call('y')).content[0].text, 'ran y');
});

test('patched: other failures keep the session (a tool error, a timeout-like failure)', async t => {
  const { server, call } = await connect(t, patchedMcpSource(original));
  server.failWith = new Error('Request timed out');
  await assert.rejects(call('x'), /timed out/);
  server.failWith = Object.assign(new Error('MCP error -32602: Invalid params for tool echo'), { code: -32602 });
  await assert.rejects(call('y'), /Invalid params/);
  await new Promise(r => setTimeout(r, 150));
  assert.equal(server.initialized, 1, 'no reconnect');
  server.failWith = null;
  assert.equal((await call('z')).content[0].text, 'ran z');
});

test('the text of an embedded resource and a structured answer without content reach the model', async t => {
  const answers = [[{ content: [{ type: 'text', text: 'Prices:' }, { type: 'resource', resource: { uri: 'shop://prices', text: 'apple 1' } }] }, 'Prices:\napple 1'], [{ content: [], structuredContent: { apple: 1 } }, '{"apple":1}']];
  for (const [source, right] of [[original, false], [patchedMcpSource(original), true]]) {
    const { server, call, tools } = await connect(t, source);
    for (const [answer, text] of answers) { server.answer = answer; const shown = tools.get('mcp__ue5__echo').output.render({}, await call('a'))[0].text; assert.equal(shown === text, right, shown); }
    server.answer = { content: [{ type: 'resource', resource: { uri: 'shop://picture', blob: 'AAAA' } }] }; assert.match((await call('a'), tools.get('mcp__ue5__echo').output.render({}, await call('a'))[0].text), /^\[embedded resource unsupported/);
  }
});

test('patched: two calls refused at once start one new session', async t => {
  const { server, call } = await connect(t, patchedMcpSource(original));
  server.restart();
  const results = await Promise.allSettled([call('p'), call('q')]);
  assert.deepEqual(results.map(r => r.status), ['rejected', 'rejected']);
  assert.ok(await until(() => server.initialized === 2));
  await new Promise(r => setTimeout(r, 150));
  assert.equal(server.initialized, 2, 'one reconnect, not two');
  assert.equal((await call('r')).content[0].text, 'ran r');
});

test('a server that was away for ten minutes comes back by itself: the setting that the app writes never gives up', async t => {
  mock.timers.enable({ apis: ['setTimeout', 'Date'], now: 0 }); t.after(() => mock.timers.reset());
  const pass = async seconds => { for (let i = 0; i < seconds; i++) { mock.timers.tick(1000); await new Promise(r => setImmediate(r)); } };
  const [{ config }] = mcpRows({ ue5: { url: 'http://127.0.0.1:9/mcp' } }, {});
  for (const lost of [false, true]) {   // away at the start, or lost later
    const { server, tools, log, call } = await connect(t, patchedMcpSource(original), { away: !lost, reconnect: config.reconnect ?? {} });
    if (lost) { server.away = true; server.restart(); await assert.rejects(call('a')); }
    await pass(600); server.away = false; await pass(61);
    assert.ok(tools.has('mcp__ue5__echo'), log.at(-1)); assert.equal((await call('b')).content[0].text, 'ran b');
  }
});

function staged(t, { source = original, manifest = { name: '@deepseek-ai/dsh-mcp-client', version: '0.2.1-alpha.3' } } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-harness-mcp-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = join(root, HARNESS_MCP_SESSION_PATCH.file);
  mkdirSync(join(file, '..'), { recursive: true });
  writeFileSync(file, source); writeFileSync(join(root, 'node_modules', '@deepseek-ai', 'dsh-mcp-client', 'package.json'), JSON.stringify(manifest));
  return { root, file };
}

test('staging: patched once and recorded; another version, other bytes or a second run refuse', t => {
  const f = staged(t);
  assert.deepEqual(patchStagedHarnessMcpSession(f.root), { ...HARNESS_MCP_SESSION_PATCH, afterSha256: sha256(readFileSync(f.file)) });
  assert.throws(() => patchStagedHarnessMcpSession(f.root), /unexpected lib\/index\.js SHA-256/);
  assert.throws(() => patchStagedHarnessMcpSession(staged(t, { manifest: { name: '@deepseek-ai/dsh-mcp-client', version: '0.2.1-alpha.4' } }).root), /expected @deepseek-ai\/dsh-mcp-client 0\.2\.1-alpha\.3/);
  assert.throws(() => patchStagedHarnessMcpSession(staged(t, { source: original + ' ' }).root), /unexpected lib\/index\.js SHA-256/);
});

test('staging: a linked file or a changed text is refused and stays as it is; the pin names exactly these bytes', t => {
  const f = staged(t); linkSync(f.file, f.file + '.other');
  assert.throws(() => patchStagedHarnessMcpSession(f.root), /unlinked staged module/);
  assert.equal(readFileSync(f.file, 'utf8'), original);
  assert.throws(() => patchedMcpSource(original.replace('mode: "auto"', 'mode: "legacy"')), /expected exactly one/);
  const pin = JSON.parse(readFileSync(new URL('../../desktop/harness-pin.json', import.meta.url), 'utf8')), { id, package: name, file } = HARNESS_MCP_SESSION_PATCH;
  assert.deepEqual(pin.patches.find(p => p.package === name), { id, package: name, file, afterSha256: sha256(Buffer.from(patchedMcpSource(original))) });
});
