// Tool servers that hang, end, come back, change their list or answer nonsense, against the Harness's MCP client with the real SDK, real
// processes and real sockets (loopback). Each case runs on the file as DeepSeek ships it (the bug) and on the patched text
// (app/desktop/scripts/harness-mcp-session.mjs). The two waits of the patch, 10 s for a start and 30 s for a sign of life, are shortened here.
import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { patchedMcpSource } from '../../desktop/scripts/harness-mcp-session.mjs';

const root = process.env.STRATA_HARNESS_DIR, live = { skip: root ? false : 'Set STRATA_HARNESS_DIR to a staged Harness.' };
const original = readFileSync(new URL('./fixtures/dsh-mcp-client-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const once = (s, a, b) => { assert.equal(s.split(a).length, 2, a); return s.replace(a, () => b); };
const patched = once(once(patchedMcpSource(original), 'timeout: 3e4 }', 'timeout: 700 }'), '}, 1e4).unref()', '}, 600).unref()');
const SERVER = fileURLToPath(new URL('./helpers/bad-tool-server.mjs', import.meta.url));

const dir = mkdtempSync(join(tmpdir(), 'strata-tool-servers-')), pids = new Set();
if (root) {
  // the module finds its imports through a link to the staged packages; nothing is written into the staged Harness
  symlinkSync(join(root, 'node_modules'), join(dir, 'node_modules'), 'junction');
  mkdirSync(join(dir, 'm'));
  writeFileSync(join(dir, 'm', 'shipped.mjs'), original); writeFileSync(join(dir, 'm', 'patched.mjs'), patched);
}
const alive = pid => { try { process.kill(pid, 0); return true; } catch { return false; } };
after(() => {
  for (const pid of pids) if (alive(pid)) try { process.kill(pid); } catch { /* already gone */ }
  if (root) unlinkSync(join(dir, 'node_modules'));   // the link first, never what it points to
  rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
});
const wait = ms => new Promise(r => setTimeout(r, ms));
const until = async (f, ms = 8000) => { const end = Date.now() + ms; for (;;) { const v = await f(); if (v) return v; if (Date.now() > end) return null; await wait(20); } };
let count = 0;
const file = name => join(dir, `${++count}-${name}`);
const rows = f => { const out = existsSync(f) ? readFileSync(f, 'utf8').trim().split('\n').filter(Boolean).map(x => JSON.parse(x)) : []; for (const r of out) pids.add(r.pid); return out; };
const starts = f => rows(f).filter(r => r.ev === 'start').length;
const lines = f => existsSync(f) ? readFileSync(f, 'utf8').trim().split('\n').length : 0;

/** One plugin instance of the module with a small stand-in for the Harness around it. */
async function mount(t, which, config) {
  const mod = await import(pathToFileURL(join(dir, 'm', which + '.mjs')));
  const log = [], tools = new Map(), effects = [], began = Date.now(); let resources;
  const say = (...a) => log.push(a.join(' '));
  const ctx = { logger: { info: say, warn: say, error: say }, on() {}, get() {}, fiber: { uid: 1 }, effect(f) { effects.push(f()); },
    inject([name], f) { if (name === 'mcpResources') f({ mcpResources: { register: (_server, r) => { resources = r; } } }); },
    tools: { register(d) { assert.ok(d.parameters, d.name); tools.set(d.name, d); return () => { if (tools.get(d.name) === d) tools.delete(d.name); }; } } };
  ctx.root = ctx;
  const ready = mod.apply(ctx, mod.Config({ serverName: 's', reconnect: { initialDelayMs: 100, maxDelayMs: 400 }, ...config })).then(() => Date.now() - began);
  let closed; const close = () => closed ??= (async () => { for (const e of effects.reverse()) await e?.(); })();
  t.after(close);
  const call = (name, args = {}, signal = new AbortController().signal) => { const d = tools.get('mcp__s__' + name); return d ? d.execute(args, { signal }).then(v => v.content.map(c => c.text).join('')) : Promise.reject(Error('not registered: ' + name)); };
  return { log, tools, ready, call, close, resources: () => resources, names: () => [...tools.keys()].map(n => n.slice(8)) };
}
const program = (log, flags = [], more = {}) => ({ transport: 'stdio', command: process.execPath, args: [SERVER, log, ...flags], ...more });
const web = (port, more = {}) => ({ transport: 'streamable-http', url: `http://127.0.0.1:${port}/mcp`, ...more });
const read = p => p.then(v => v, e => 'ERROR ' + e.message);
const UNKNOWN = /The action may have been done/;

/** A web tool server. `answer(entry)` may take a request over: true = handled. */
async function site(t, answer = () => false) {
  const seen = [], sessions = new Set(); let next = 0;
  const server = createServer(async (req, res) => {
    if (req.method !== 'POST') { res.writeHead(405); return res.end(); }
    let raw = ''; for await (const c of req) raw += c;
    const { id, method, params } = JSON.parse(raw), json = (status, body, headers = {}) => { res.writeHead(status, { 'content-type': 'application/json', ...headers }); res.end(typeof body === 'string' ? body : JSON.stringify(body)); };
    seen.push(params?.name ?? method);
    if (await answer({ id, method, params, req, res, json, known: sessions.has(req.headers['mcp-session-id']) })) return;
    if (id === undefined) { res.writeHead(202); return res.end(); }
    const out = (result, headers) => json(200, { jsonrpc: '2.0', id, result }, headers);
    if (method === 'initialize') { const s = `id-${++next}`; sessions.add(s); return out({ protocolVersion: params.protocolVersion, capabilities: { tools: {}, resources: {} }, serverInfo: { name: 'web', version: '1' } }, { 'mcp-session-id': s }); }
    if (method === 'tools/list') return out({ tools: ['pid', 'order'].map(name => ({ name, inputSchema: { type: 'object', properties: {} } })) });
    if (method === 'resources/list') return out({ resources: [] });
    if (method === 'tools/call') return out({ content: [{ type: 'text', text: 'ran ' + params.name }] });
    json(200, { jsonrpc: '2.0', id, error: { code: -32601, message: 'Method not found' } });
  });
  const listen = port => new Promise(r => server.listen(port, '127.0.0.1', () => r(server.address().port)));
  const close = () => new Promise(r => { server.closeAllConnections(); server.close(() => r()); });
  t.after(close);
  return { seen, sessions, port: await listen(0), listen, close, count: name => seen.filter(x => x === name).length };
}

// First in this file: the patched module changes the SDK for the whole process, so the shipped one must run before it is loaded.
test('Windows: a server behind a .cmd that ignores the end of its input stays (shipped), or ends with its shell (patched)', { skip: live.skip || (process.platform === 'win32' ? false : 'Windows only') }, async t => {
  for (const which of ['shipped', 'patched']) {
    const log = file('log'), cmd = file('server.cmd'); writeFileSync(cmd, `@echo off\r\n"${process.execPath}" "${SERVER}" %*\r\n`);
    const m = await mount(t, which, { transport: 'stdio', command: cmd, args: [log, 'keep'] }); await m.ready;
    assert.ok(await until(() => m.names().includes('pid'), 20000), m.log.join('\n'));   // a busy PC starts the shell and the program slower than the shortened limit
    await m.call('pid'); await m.close(); await wait(500);
    const left = [...new Set(rows(log).map(r => r.pid))].filter(alive);
    assert.equal(left.length > 0, which === 'shipped', `${which}: ${left.length} left`);
    for (const pid of left) spawnSync('taskkill', ['/PID', String(pid), '/F'], { windowsHide: true });
  }
});

test('a server that never answers holds the start up (shipped), or only for the limit (patched); a slow one joins later', live, async t => {
  const shipped = await mount(t, 'shipped', program(file('log'), ['silent']));
  assert.equal(await Promise.race([shipped.ready, wait(2500).then(() => 'waiting')]), 'waiting');
  const began = Date.now(), many = await Promise.all(['silent', 'silent', 'silent', 'slow=2500'].map(flag => mount(t, 'patched', program(file('log'), [flag]))));
  await Promise.all(many.map(m => m.ready));
  assert.ok(Date.now() - began < 2400, `four servers wait side by side: ${Date.now() - began} ms`);
  assert.ok(many[0].log.some(l => /no answer after 10 s/.test(l)), many[0].log.join('\n'));
  assert.equal(many[3].tools.size, 0);
  assert.ok(await until(() => many[3].tools.size), 'the slow one arrives by itself');
  assert.match(await many[3].call('pid'), /^\d+$/);
});

test('a program is started twice for each start (shipped), or once (patched), also after it was away', live, async t => {
  const a = file('log'), s = await mount(t, 'shipped', program(a)); await s.ready;
  assert.equal(starts(a), 2);
  const b = file('log'), flag = file('here'), p = await mount(t, 'patched', program(b, ['down=' + flag])); await p.ready;
  assert.equal(p.tools.size, 0);
  await wait(300); writeFileSync(flag, '');
  assert.ok(await until(() => p.tools.size), p.log.join('\n'));
  const before = starts(b); await read(p.call('die'));
  assert.ok(await until(() => p.call('pid').then(() => true, () => false)));
  assert.equal(starts(b) - before, 1, 'one new process for one restart');
});

test('patched: a program that speaks only the newest protocol is ready at the first try, and is asked again after a hang', live, async t => {
  const log = file('log'), m = await mount(t, 'patched', program(log, ['newonly'], { toolCallTimeoutMs: 400 }));
  assert.ok(await until(() => m.names().includes('pid'), 20000), m.log.join('\n')); assert.ok(!m.log.some(l => /attempt failed|retrying/.test(l)), m.log.join('\n'));
  const pid = await m.call('pid'); await read(m.call('stick'));
  assert.ok(await until(() => m.call('pid').then(v => v !== pid, () => false), 15000), m.log.join('\n'));
});

test('a program that hangs in one call stays dead (shipped), or is started again (patched)', live, async t => {
  for (const which of ['shipped', 'patched']) {
    const m = await mount(t, which, program(file('log'), [], { toolCallTimeoutMs: 400 })); await m.ready;
    const pid = await m.call('pid'); await read(m.call('stick'));
    const back = await until(() => m.call('pid').then(v => v !== pid, () => false), which === 'shipped' ? 5000 : 15000);
    assert.equal(!!back, which === 'patched', `${which}\n${m.log.join('\n')}`);
  }
});

test('patched: a program that is only slow, or knows no ping, is not ended; other calls in it go on', live, async t => {
  const m = await mount(t, 'patched', program(file('log'), ['noping'], { toolCallTimeoutMs: 400 })); await m.ready;
  const pid = await m.call('pid');
  assert.match(await read(m.call('sleep', { ms: 900 })), UNKNOWN);
  await wait(1500);
  assert.equal(await m.call('pid'), pid);
});

test('a program that hangs is started again after Stop too (patched)', live, async t => {
  const m = await mount(t, 'patched', program(file('log'), [], { toolCallTimeoutMs: 60000 })); await m.ready;
  const pid = await m.call('pid'), stop = new AbortController(), stuck = read(m.call('stick', {}, stop.signal)); await wait(100); stop.abort();
  assert.match(await stuck, UNKNOWN);
  assert.ok(await until(() => { const c = new AbortController(); setTimeout(() => c.abort(), 500); return m.call('pid', {}, c.signal).then(v => v !== pid, () => false); }, 8000), m.log.join('\n'));
});

test('patched: a program that does one call after the other is not ended while it works', live, async t => {
  const m = await mount(t, 'patched', program(file('log'), ['serial'], { toolCallTimeoutMs: 1000 })); await m.ready;
  const pid = await m.call('pid'), all = await Promise.all([1, 2, 3].map(() => read(m.call('sleep', { ms: 700 }))));
  assert.equal(all[0], 'slept'); assert.match(all[2], UNKNOWN);
  await wait(2000);   // the sign of life waits in its queue behind the third call
  assert.equal(await m.call('pid'), pid, m.log.join('\n'));
});

test('patched: a program that ends at the old handshake is asked for the newest protocol at once', live, async t => {
  const later = { reconnect: { initialDelayMs: 60000, maxDelayMs: 60000 } };   // an ordinary next try would come too late for this test
  const m = await mount(t, 'patched', program(file('log'), ['newonly=exit'], later));
  assert.ok(await until(() => m.names().includes('pid'), 20000), m.log.join('\n'));
  assert.ok(!m.log.some(l => /attempt failed/.test(l)), 'a server that works is not logged as failed: ' + m.log.join('\n'));
  const down = await mount(t, 'patched', program(file('log'), ['down=' + file('never')], later));
  assert.ok(await until(() => down.log.some(l => /failed; retrying/.test(l)), 20000), down.log.join('\n'));
  assert.equal(down.log.filter(l => /attempt failed/.test(l)).length, 1, 'one that fails both times is, once: ' + down.log.join('\n'));
});

test('patched: an answer that hides an unknown end says so', live, async t => {
  const orders = file('orders'), m = await mount(t, 'patched', program(file('log'), ['late'])); await m.ready;
  assert.match(await read(m.call('order', { file: orders })), UNKNOWN); assert.equal(lines(orders), 1);
});

test('patched: a web tool that answers 404 or speaks of its own session keeps the connection and the other calls', live, async t => {
  for (const error of [{ code: -32000, message: 'GitHub answered 404: no such issue', data: { status: 404 } }, { code: -32000, message: 'Browser session "tab-9" not found' }]) {
    const s = await site(t, async ({ id, params, json }) => { if (params?.name === 'pid') { json(200, { jsonrpc: '2.0', id, error }); return true; } if (params?.name === 'order') await wait(500); return false; });
    const m = await mount(t, 'patched', web(s.port)); await m.ready;
    const other = read(m.call('order')); await wait(50);
    assert.ok((await read(m.call('pid'))).includes(error.message));
    assert.equal(await other, 'ran order', 'the other call is not lost');
    await wait(600); assert.equal(s.count('initialize'), 1, error.message);
  }
});

test('a call without an answer reads like any error (shipped), or says that the action may have been done (patched); it is sent once', live, async t => {
  for (const which of ['shipped', 'patched']) {
    const log = file('log'), orders = file('orders'), m = await mount(t, which, program(log, [], { toolCallTimeoutMs: 400 })); await m.ready;
    const late = await read(m.call('order', { file: orders, ms: 700 })), stop = new AbortController(), stopped = read(m.call('order', { file: orders, ms: 300 }, stop.signal));
    await wait(80); stop.abort({ reason: 'x' });
    const told = await stopped, died = await read(m.call('die')), away = await read(m.call('pid'));
    await wait(1200);
    assert.equal(lines(orders), 2, 'two orders, each once');
    assert.equal(UNKNOWN.test(late), which === 'patched', late);
    assert.equal(UNKNOWN.test(told), which === 'patched', told);
    assert.equal(/object Object/.test(told), which === 'shipped', told);
    assert.equal(UNKNOWN.test(died), which === 'patched', died);
    if (which === 'patched') assert.match(away, /not connected right now, so nothing was done/);
  }
});

test('patched: a web server that breaks off, sends broken JSON or a gateway error: the call is sent once and its end is called unknown; a refusal stays a refusal', live, async t => {
  let how; const s = await site(t, ({ method, res, json }) => {
    if (method !== 'tools/call' || how === 'ok') return false;
    if (how === 'cut') res.destroy(); else if (how === 'broken') json(200, '{"jsonrpc":"2.0","id":3,"resu'); else if (how === 'gateway') json(502, 'Bad Gateway'); else if (how === 'session') json(502, 'The upstream session was terminated'); else json(400, 'Bad Request: no such order');
    return true;
  });
  const m = await mount(t, 'patched', web(s.port)); await m.ready;
  for (how of ['cut', 'broken', 'gateway', 'session']) { const text = await read(m.call('order')); assert.match(text, UNKNOWN, how); }
  how = 'refused'; let no;   // the words about a session made a new connection: a call before it is there says that nothing was done, and the count below proves it
  await until(async () => /no such order/.test(no = await read(m.call('order')))); assert.match(no, /no such order/); assert.doesNotMatch(no, UNKNOWN);
  assert.equal(s.count('order'), 5, 'nothing was sent twice');
  await s.close(); await read(m.call('order'));   // this one may still go out on the old socket, so its end is unknown
  assert.match(await read(m.call('order')), /nothing was done/);
});

test('a web server that forgot the session and says only 404: never renewed (shipped), one new session, nothing sent twice (patched)', live, async t => {
  for (const which of ['shipped', 'patched']) for (const by of ['tool', 'resource']) {
    const s = await site(t, ({ method, json, known }) => { if (method === 'initialize' || method === 'server/discover' || known) return false; json(404, 'Not Found'); return true; });
    const m = await mount(t, which, web(s.port)); await m.ready;
    assert.equal(await m.call('pid'), 'ran pid'); s.sessions.clear();
    if (by === 'tool') assert.match(await read(m.call('order')), which === 'shipped' ? /Not Found/ : /nothing was done\. It is being connected again/);
    else await assert.rejects(m.resources().request({ method: 'resources/list' }, { signal: new AbortController().signal }), /Not Found/);
    const back = await until(() => s.count('initialize') === 2, which === 'shipped' ? 1500 : 8000);
    assert.equal(!!back, which === 'patched', `${which} ${by}\n${m.log.join('\n')}`);
    if (back) { assert.ok(await until(() => m.call('pid').then(v => v === 'ran pid', () => false))); assert.equal(s.count('initialize'), 2); }
    assert.equal(s.count('order'), by === 'tool' ? 1 : 0);
  }
});

test('text in an embedded resource, structured content alone and a big picture are lost (shipped), or reach the model (patched)', live, async t => {
  const resource = { type: 'resource', resource: { uri: 'file:///a.txt', text: 'the words of the file' } }, data = Buffer.alloc(6e6, 7).toString('base64');
  const answers = { order: { content: [resource] }, pid: { content: [], structuredContent: { price: 42 } } };
  const s = await site(t, ({ id, method, params, json }) => method === 'tools/call' ? (json(200, { jsonrpc: '2.0', id, result: params.arguments.big ? { content: [{ type: 'image', mimeType: 'image/png', data }] } : answers[params.name] }), true) : false);
  for (const which of ['shipped', 'patched']) {
    const m = await mount(t, which, web(s.port)); await m.ready;
    const model = async (name, args = {}) => { const d = m.tools.get('mcp__s__' + name), exec = { signal: new AbortController().signal }, value = await d.execute(args, exec), content = d.output.render(args, value); return (d.projectContent(exec, { value, content }) ?? content).map(c => c.text).join(''); };
    const all = [await model('order'), await model('pid'), await model('order', { big: 1 })], ok = which === 'patched';
    assert.equal(all[0].includes('the words of the file'), ok, all[0]); assert.equal(all[1].includes('{"price":42}'), ok, all[1]);
    assert.equal(!/call stack/.test(all[2]), ok, all[2]);
  }
});

test('patched: the word "session" in an answer of a local program restarts nothing', live, async t => {
  for (const flags of [['protoerror'], []]) {
    const m = await mount(t, 'patched', program(file('log'), flags)); await m.ready;
    const pid = await m.call('pid'), other = read(m.call('sleep', { ms: 600 }));
    assert.match(await read(m.call('lost')), /ERROR .*session "tab-9" not found/);
    assert.equal(await other, 'slept'); assert.equal(await m.call('pid'), pid);
  }
});

test('one faulty entry hides every tool of the server (shipped), or only itself (patched)', live, async t => {
  for (const list of ['noschema', 'typeless', 'output', 'nameless', 'twice']) for (const which of ['shipped', 'patched']) {
    const m = await mount(t, which, program(file('log'), ['list=' + list])); await m.ready; await (which === 'shipped' ? wait(300) : until(() => m.names().includes('pid')));
    assert.equal(m.names().includes('pid'), which === 'patched', `${list} ${which}: ${m.log.join('\n')}`);
    if (which === 'shipped') continue;
    assert.equal(m.tools.size, ['noschema', 'typeless', 'output'].includes(list) ? 8 : 7);
    assert.ok(m.log.some(l => /faulty definition|more than once/.test(l)), m.log.join('\n'));
    if (list === 'typeless') assert.deepEqual(m.tools.get('mcp__s__faulty').parameters, { type: 'object', properties: { ms: { type: 'number' } } });
    if (list === 'noschema') assert.match(await m.call('faulty', { a: 1 }), /ran faulty \{"a":1\}/);
  }
});

test('patched: an empty next page (null) hides nothing', live, async t => {
  const m = await mount(t, 'patched', program(file('log'), ['cursor'])); await m.ready;
  assert.equal(m.tools.size, 7, m.log.join('\n'));
});

test('patched: a healthy list is handed on unchanged, and a changed list is taken over', live, async t => {
  const lists = [];
  for (const which of ['shipped', 'patched']) {
    const m = await mount(t, which, program(file('log'))); await m.ready;
    lists.push([...m.tools.values()].map(d => [d.name, d.description, d.parameters, d.output.schema]));
    await m.call('grow'); assert.ok(await until(() => m.names().includes('new1')));
    assert.equal(m.tools.size, 8); assert.match(await m.call('new1'), /ran new1/);
  }
  assert.deepEqual(lists[0], lists[1], 'the model sees the same tools as before');
});
