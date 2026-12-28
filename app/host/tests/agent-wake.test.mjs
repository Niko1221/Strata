// A turn the Harness starts by itself after ours ended (a background command finished) is noticed, once, and only then.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { watchForWake, WAKE_EVENTS } from '../server/agent/wake-watch.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

function fakeGateway() {
  const g = { opened: [], closed: 0, handlers: null };
  g.openStream = (method, params, handlers) => { g.opened.push({ method, params }); g.handlers = handlers; return { close: () => { g.closed++; } }; };
  g.snapshot = cursor => g.handlers.onItem({ type: 'snapshot', cursor, records: [] });
  g.event = (seq, type, data = {}) => g.handlers.onItem({ type: 'event', event: { seq, type, data } });
  return g;
}

test('a job completion notice after the turn ended wakes the chat once, with its sequence number', () => {
  const gw = fakeGateway(); const woke = [];
  watchForWake({ gw, sessionId: 's1', onWake: seq => woke.push(seq) });
  assert.deepEqual(gw.opened[0].params.request.address, { kind: 'session', sessionId: 's1' });
  gw.snapshot(40);
  gw.event(41, 'turn/start', { source: { kind: 'tool-jobs', form: 'notice' } });
  gw.event(42, 'user/message');
  assert.deepEqual(woke, [41]);
  assert.equal(gw.closed, 1, 'the idle watch ends when the real turn takes over');
});

test('what happened before the watch opened, and events that open no turn, never wake it', () => {
  const gw = fakeGateway(); const woke = [];
  watchForWake({ gw, sessionId: 's1', onWake: seq => woke.push(seq) });
  gw.event(5, 'turn/start');
  gw.snapshot(10);
  gw.event(10, 'turn/start');
  gw.event(11, 'usage');
  gw.event(12, 'agent/inbox/spliced');
  assert.deepEqual(woke, []);
  gw.event(13, 'step/start');
  assert.deepEqual(woke, [13]);
});

test('a lost stream or the time limit closes the watch without waking anything', async () => {
  const lost = fakeGateway(); const woke = [];
  watchForWake({ gw: lost, sessionId: 's', onWake: s => woke.push(s) });
  lost.snapshot(1);
  lost.handlers.onError(new Error('gone'));
  lost.event(2, 'turn/start');
  assert.deepEqual(woke, []);
  assert.equal(lost.closed, 1);

  const slow = fakeGateway();
  watchForWake({ gw: slow, sessionId: 's', onWake: s => woke.push(s), maxMs: 20 });
  slow.snapshot(1);
  await new Promise(r => setTimeout(r, 60));
  assert.equal(slow.closed, 1);
  slow.event(2, 'turn/start');
  assert.deepEqual(woke, []);
});

test('a turn that began while the socket was away is found in the snapshot of the re-opened stream', () => {
  const gw = fakeGateway(); const woke = [];
  watchForWake({ gw, sessionId: 's', onWake: s => woke.push(s) });
  gw.snapshot(10);
  // The gateway client re-opens the follow after a reconnect: a fresh snapshot, with what happened meanwhile in its records.
  gw.handlers.onItem({ type: 'snapshot', cursor: 14, records: [
    { type: 'event', event: { seq: 9, type: 'turn/start', data: {} } },
    { type: 'event', event: { seq: 11, type: 'usage', data: {} } },
    { type: 'event', event: { seq: 12, type: 'turn/start', data: {} } },
    { type: 'event', event: { seq: 13, type: 'user/message', data: {} } },
  ] });
  assert.deepEqual(woke, [12], 'the first new turn, once; nothing from before the watch opened');
  assert.equal(gw.closed, 1);
});

test('closing it by hand is final', () => {
  const gw = fakeGateway(); const woke = [];
  const w = watchForWake({ gw, sessionId: 's', onWake: s => woke.push(s) });
  gw.snapshot(1);
  w.close(); w.close();
  gw.event(2, 'turn/start');
  assert.deepEqual(woke, []);
  assert.equal(gw.closed, 1);
  assert.ok(WAKE_EVENTS.has('turn/start'));
});

test('ALL-15: job/settled without Harness auto-start fires onJobSettled fallback after settleGraceMs; Harness auto-start cancels fallback', async () => {
  // Case 1: Harness does NOT auto-start a turn after job/settled -> fallback fires once
  const gw1 = fakeGateway();
  const wakes1 = [], settled1 = [];
  watchForWake({ gw: gw1, sessionId: 's-bg', settleGraceMs: 40, onWake: seq => wakes1.push(seq), onJobSettled: ev => settled1.push(ev) });
  gw1.snapshot(10);
  gw1.event(11, 'job/settled', { jobId: 'job-99', exitCode: 0 });
  assert.deepEqual(settled1, [], 'waits settleGraceMs first');
  await new Promise(r => setTimeout(r, 90));
  assert.equal(wakes1.length, 0);
  assert.equal(settled1.length, 1);
  assert.equal(settled1[0].data.jobId, 'job-99');
  assert.equal(gw1.closed, 1);

  // Case 2: Harness DOES auto-start turn/start within settleGraceMs -> onWake wins, fallback never fires
  const gw2 = fakeGateway();
  const wakes2 = [], settled2 = [];
  watchForWake({ gw: gw2, sessionId: 's-bg2', settleGraceMs: 80, onWake: seq => wakes2.push(seq), onJobSettled: ev => settled2.push(ev) });
  gw2.snapshot(20);
  gw2.event(21, 'job/settled', { jobId: 'job-100', exitCode: 0 });
  gw2.event(22, 'turn/start', { source: { kind: 'tool-jobs' } });
  await new Promise(r => setTimeout(r, 120));
  assert.deepEqual(wakes2, [22]);
  assert.deepEqual(settled2, []);
  assert.equal(gw2.closed, 1);
});

test('ALL-15 bridge: job/settled fallback wakes and resumes an idle chat when Harness does not auto-start a follow-up turn', { timeout: 30_000 }, async t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-wake-settled-'));
  const ws = join(root, 'ws'); mkdirSync(ws, { recursive: true });
  const hdir = join(root, 'harness');
  mkdirSync(join(hdir, 'lib'), { recursive: true });
  mkdirSync(join(hdir, 'node_modules'), { recursive: true });
  writeFileSync(join(hdir, 'package.json'), JSON.stringify({ name: 'fake-settled-harness', version: '0.0.0-test', type: 'module' }));
  writeFileSync(join(hdir, 'lib', 'bin.js'), `
import { createServer } from 'node:http';
import { createHash, randomUUID } from 'node:crypto';
const token = randomUUID().replace(/-/g, '');
const sessions = new Map();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const append = (s, type, data) => {
  const event = { seq: s.events.length + 1, type, data, time: Date.now() };
  s.events.push(event);
  for (const f of s.followers) f({ type: 'event', event });
  return event;
};
const stream = (s, frame) => { for (const f of s.followers) f({ type: 'assistant-stream', frame }); };
const snapshot = s => ({ type: 'snapshot', cursor: s.events.length, hasMore: false, header: {}, projections: {}, records: s.events.map(event => ({ type: 'event', event })), assistantStream: { revision: 1 } });

async function play(s, requestId, text) {
  s.turn += 1;
  const turnNum = s.turn;
  append(s, 'turn/start', { turn: turnNum });
  append(s, 'user/message', { source: { kind: 'user', rpcId: requestId }, content: [{ type: 'text', text }] });
  append(s, 'step/start', { turn: turnNum, step: 1 });
  if (turnNum === 1) {
    append(s, 'job/registered', { jobId: 'job-bg-1' });
    append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'thinking', text: 'running build' }] } });
    append(s, 'step/end', { turn: turnNum, step: 1 });
    append(s, 'turn/end', { turn: turnNum, reason: { kind: 'completed' } });
    // Emit job/settled shortly after without auto-starting a Harness turn
    await sleep(120);
    append(s, 'job/settled', { jobId: 'job-bg-1', exitCode: 0 });
    return;
  }
  const ans = 'Background build succeeded cleanly.';
  stream(s, { type: 'chunk', attemptId: 'att-' + turnNum, index: 0, chunk: { type: 'text-delta', index: 0, text: ans } });
  append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: ans }] } });
  append(s, 'step/end', { turn: turnNum, step: 1 });
  append(s, 'turn/end', { turn: turnNum, reason: { kind: 'completed' } });
}

function rpc(method, args) {
  const r = args.request ?? {};
  if (method === 'session/create') {
    const sessionId = randomUUID();
    sessions.set(sessionId, { events: [], followers: new Set(), permission: null, turn: 0 });
    return { sessionId };
  }
  if (method === 'session/projections') return { values: { permissions: { currentValue: sessions.get(r.sessionId)?.permission ?? null } } };
  if (method === 'commands/execute') {
    const m = /^\\/permission\\s+(\\S+)/.exec(args.line ?? '');
    if (m && sessions.get(args.agentId)) sessions.get(args.agentId).permission = m[1];
    return { result: { kind: 'success', text: /strata-gate/.test(args.line ?? '') ? 'strata-gate active' : '' } };
  }
  if (method === 'session/prompt') {
    const s = sessions.get(r.sessionId);
    void play(s, r.requestId, (r.content ?? []).map(p => p.text ?? '').join(''));
    return {};
  }
  return null;
}

function sendText(socket, text) {
  const data = Buffer.from(text);
  const head = data.length < 126 ? Buffer.from([0x81, data.length]) : Buffer.from([0x81, 126, data.length >> 8, data.length & 255]);
  if (!socket.destroyed) socket.write(Buffer.concat([head, data]));
}
function frames(socket, onText) {
  let buf = Buffer.alloc(0);
  socket.on('data', chunk => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (buf.length < 2) return;
      const op = buf[0] & 15; let len = buf[1] & 127; let at = 2;
      if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); at = 4; }
      const masked = (buf[1] & 128) !== 0;
      if (buf.length < at + (masked ? 4 : 0) + len) return;
      const mask = masked ? buf.subarray(at, at + 4) : null; at += masked ? 4 : 0;
      const payload = Buffer.from(buf.subarray(at, at + len));
      if (mask) for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
      buf = buf.subarray(at + len);
      if (op === 1) onText(payload.toString());
      else if (op === 8) { socket.end(Buffer.from([0x88, 0])); return; }
      else if (op === 9) socket.write(Buffer.concat([Buffer.from([0x8a, payload.length]), payload]));
    }
  });
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (req.method === 'GET' && url.pathname === '/') {
    if (url.searchParams.get('token') !== token) { res.writeHead(403).end(); return; }
    res.writeHead(302, { 'set-cookie': 'dsh-auth-fake=1; Path=/', location: '/' }).end();
    return;
  }
  if (req.method === 'POST' && url.pathname.startsWith('/api/')) {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      const result = { ok: true, value: rpc(url.pathname.slice(5), JSON.parse(body).payload?.args ?? {}) };
      res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ result }));
    });
    return;
  }
  res.writeHead(404).end();
});
server.on('upgrade', (req, socket) => {
  const accept = createHash('sha1').update(\`\${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11\`).digest('base64');
  socket.write(\`HTTP/1.1 101 Switching Protocols\\r\\nUpgrade: websocket\\r\\nConnection: Upgrade\\r\\nSec-WebSocket-Accept: \${accept}\\r\\n\\r\\n\`);
  const open = new Map();
  socket.on('close', () => { for (const stop of open.values()) stop(); open.clear(); });
  socket.on('error', () => {});
  frames(socket, text => {
    let m; try { m = JSON.parse(text); } catch { return; }
    if (m.type === 'cancel') { open.get(m.streamId)?.(); open.delete(m.streamId); return; }
    if (m.type !== 'open') return;
    const send = value => sendText(socket, JSON.stringify({ type: 'item', streamId: m.streamId, value }));
    if (m.endpoint !== 'session/follow') { open.set(m.streamId, () => {}); return; }
    const s = sessions.get(m.payload?.args?.request?.address?.sessionId);
    if (!s) return;
    send(snapshot(s));
    s.followers.add(send);
    open.set(m.streamId, () => s.followers.delete(send));
  });
});
server.listen(0, '127.0.0.1', () => { process.stdout.write(\`http://127.0.0.1:\${server.address().port}/?token=\${token}\\n\`); });
`, 'utf8');

  const wakes = [];
  const bridge = createAgentBridge({
    dataDir: join(root, 'data'),
    localInstances: () => [{ id: 'inst', label: 'Fake', baseUrl: 'http://127.0.0.1:9', modelId: 'fake-model', context: 32768 }],
    connections: () => [],
    env: { ...process.env, STRATA_HARNESS_DIR: hdir },
    startTimeoutMs: 20_000,
    jobSettleGraceMs: 60,
    onWake: (chatId, requestId) => wakes.push({ chatId, requestId }),
  });
  t.after(async () => { await bridge.close(); try { rmSync(root, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });

  const firstFrames = [];
  await bridge.runTurn({ chatId: 'bg-fallback', message: 'start build', workspacePath: ws, mode: 'bypass', onFrame: f => firstFrames.push(f) });
  assert.equal(firstFrames.at(-1).noteReason, 'background-job');

  const end = Date.now() + 8_000;
  while ((wakes.length < 1 || bridge.isRunning('bg-fallback')) && Date.now() < end) {
    await new Promise(r => setTimeout(r, 30));
  }
  assert.equal(wakes.length, 1, 'fallback wake fired once after job/settled');
  const resumed = [];
  assert.ok(bridge.attach({ chatId: 'bg-fallback', requestId: wakes[0].requestId, onFrame: f => resumed.push(f) }));
  const content = resumed.map(f => (f.type === 'resync' ? f.content : f.type === 'delta' ? f.text : '')).join('');
  assert.match(content, /Background build succeeded cleanly\./);
});

test('ALL-15 watchForWake: multi-job turns stay open across spaced settlements, handle bursts inside settleGraceMs, and cancel settle on new job/registered', async () => {
  const { BackgroundJobTracker } = await import('../server/agent/turn-guard.mjs');

  // Case 1: 2 jobs spaced apart (> settleGraceMs): job-1 settles -> stream stays open & no callback; job-2 settles later -> wakes once
  const gw1 = fakeGateway();
  const tracker1 = new BackgroundJobTracker();
  tracker1.observe({ seq: 1, type: 'job/registered', data: { jobId: 'job-1' } });
  tracker1.observe({ seq: 2, type: 'job/registered', data: { jobId: 'job-2' } });
  const settled1 = [];
  const w1 = watchForWake({
    gw: gw1,
    sessionId: 's-multi-spaced',
    settleGraceMs: 40,
    onJobEvent: ev => tracker1.observe(ev),
    hasOpenJobs: () => tracker1.hasOpen,
    onWake: () => {},
    onJobSettled: ev => settled1.push(ev),
  });
  gw1.snapshot(10);
  gw1.event(11, 'job/settled', { jobId: 'job-1', exitCode: 0 });
  await new Promise(r => setTimeout(r, 80));
  assert.equal(tracker1.count, 1, 'job-1 removed immediately while job-2 stays open');
  assert.equal(settled1.length, 0, 'must not fire onJobSettled while job-2 is still running');
  assert.equal(gw1.closed, 0, 'session/follow stream must stay open while job-2 is still running');
  assert.equal(w1.active, true);
  gw1.event(12, 'job/settled', { jobId: 'job-2', exitCode: 0 });
  await new Promise(r => setTimeout(r, 80));
  assert.equal(tracker1.hasOpen, false);
  assert.equal(settled1.length, 1, 'fires once after the last open job settles');
  assert.equal(settled1[0].data.jobId, 'job-2');
  assert.equal(gw1.closed, 1);

  // Case 2: 2 jobs bursting inside settleGraceMs (job-1 at t=0, job-2 at t=15ms with grace=80ms): neither settlement is dropped
  const gw2 = fakeGateway();
  const tracker2 = new BackgroundJobTracker();
  tracker2.observe({ seq: 1, type: 'job/registered', data: { jobId: 'burst-1' } });
  tracker2.observe({ seq: 2, type: 'job/registered', data: { jobId: 'burst-2' } });
  const settled2 = [];
  watchForWake({
    gw: gw2,
    sessionId: 's-multi-burst',
    settleGraceMs: 80,
    onJobEvent: ev => tracker2.observe(ev),
    hasOpenJobs: () => tracker2.hasOpen,
    onWake: () => {},
    onJobSettled: ev => settled2.push(ev),
  });
  gw2.snapshot(20);
  gw2.event(21, 'job/settled', { jobId: 'burst-1', exitCode: 0 });
  await new Promise(r => setTimeout(r, 15));
  gw2.event(22, 'job/settled', { jobId: 'burst-2', exitCode: 0 });
  await new Promise(r => setTimeout(r, 120));
  assert.equal(tracker2.hasOpen, false, 'both burst settlements observed immediately');
  assert.equal(settled2.length, 1, 'wakes once after both burst jobs settle');
  assert.equal(settled2[0].data.jobId, 'burst-2');
  assert.equal(gw2.closed, 1);

  // Case 3: job-1 settles, then job-3 registers within settleGraceMs -> cancels pending settle until job-3 settles
  const gw3 = fakeGateway();
  const tracker3 = new BackgroundJobTracker();
  tracker3.observe({ seq: 1, type: 'job/registered', data: { jobId: 'j1' } });
  const settled3 = [];
  watchForWake({
    gw: gw3,
    sessionId: 's-reregister',
    settleGraceMs: 60,
    onJobEvent: ev => tracker3.observe(ev),
    hasOpenJobs: () => tracker3.hasOpen,
    onWake: () => {},
    onJobSettled: ev => settled3.push(ev),
  });
  gw3.snapshot(30);
  gw3.event(31, 'job/settled', { jobId: 'j1', exitCode: 0 });
  await new Promise(r => setTimeout(r, 20));
  gw3.event(32, 'job/registered', { jobId: 'j3' });
  await new Promise(r => setTimeout(r, 80));
  assert.equal(tracker3.hasOpen, true);
  assert.equal(settled3.length, 0, 'new job/registered cancels pending settle timer');
  assert.equal(gw3.closed, 0);
  gw3.event(33, 'job/settled', { jobId: 'j3', exitCode: 0 });
  await new Promise(r => setTimeout(r, 100));
  assert.equal(tracker3.hasOpen, false);
  assert.equal(settled3.length, 1);
  assert.equal(settled3[0].data.jobId, 'j3');
  assert.equal(gw3.closed, 1);
});

test('ALL-15 bridge: two background jobs (both spaced > settleGraceMs and bursting < settleGraceMs) both wake cleanly once all settle', { timeout: 30_000 }, async t => {
  for (const scenario of [
    { name: 'spaced', firstDelayMs: 400, secondDelayMs: 140, graceMs: 50 },
    { name: 'burst', firstDelayMs: 400, secondDelayMs: 15, graceMs: 80 },
  ]) {
    const root = mkdtempSync(join(tmpdir(), `strata-wake-multi-${scenario.name}-`));
    const ws = join(root, 'ws'); mkdirSync(ws, { recursive: true });
    const hdir = join(root, 'harness');
    mkdirSync(join(hdir, 'lib'), { recursive: true });
    mkdirSync(join(hdir, 'node_modules'), { recursive: true });
    writeFileSync(join(hdir, 'package.json'), JSON.stringify({ name: 'fake-multi-harness', version: '0.0.0-test', type: 'module' }));
    writeFileSync(join(hdir, 'lib', 'bin.js'), `
import { createServer } from 'node:http';
import { createHash, randomUUID } from 'node:crypto';
const token = randomUUID().replace(/-/g, '');
const sessions = new Map();
const sleep = ms => new Promise(r => setTimeout(r, ms));
const append = (s, type, data) => {
  const event = { seq: s.events.length + 1, type, data, time: Date.now() };
  s.events.push(event);
  for (const f of s.followers) f({ type: 'event', event });
  return event;
};
const stream = (s, frame) => { for (const f of s.followers) f({ type: 'assistant-stream', frame }); };
const snapshot = s => ({ type: 'snapshot', cursor: s.events.length, hasMore: false, header: {}, projections: {}, records: s.events.map(event => ({ type: 'event', event })), assistantStream: { revision: 1 } });

async function play(s, requestId, text) {
  s.turn += 1;
  const turnNum = s.turn;
  append(s, 'turn/start', { turn: turnNum });
  append(s, 'user/message', { source: { kind: 'user', rpcId: requestId }, content: [{ type: 'text', text }] });
  append(s, 'step/start', { turn: turnNum, step: 1 });
  if (turnNum === 1) {
    append(s, 'job/registered', { jobId: 'job-a' });
    append(s, 'job/registered', { jobId: 'job-b' });
    append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'thinking', text: 'running two builds' }] } });
    append(s, 'step/end', { turn: turnNum, step: 1 });
    append(s, 'turn/end', { turn: turnNum, reason: { kind: 'completed' } });
    await sleep(${scenario.firstDelayMs});
    append(s, 'job/settled', { jobId: 'job-a', exitCode: 0 });
    await sleep(${scenario.secondDelayMs});
    append(s, 'job/settled', { jobId: 'job-b', exitCode: 0 });
    return;
  }
  const ans = 'Both ${scenario.name} background jobs completed.';
  stream(s, { type: 'chunk', attemptId: 'att-' + turnNum, index: 0, chunk: { type: 'text-delta', index: 0, text: ans } });
  append(s, 'assistant/message', { turn: turnNum, step: 1, message: { role: 'assistant', content: [{ type: 'text', text: ans }] } });
  append(s, 'step/end', { turn: turnNum, step: 1 });
  append(s, 'turn/end', { turn: turnNum, reason: { kind: 'completed' } });
}

function rpc(method, args) {
  const r = args.request ?? {};
  if (method === 'session/create') {
    const sessionId = randomUUID();
    sessions.set(sessionId, { events: [], followers: new Set(), permission: null, turn: 0 });
    return { sessionId };
  }
  if (method === 'session/projections') return { values: { permissions: { currentValue: sessions.get(r.sessionId)?.permission ?? null } } };
  if (method === 'commands/execute') {
    const m = /^\\/permission\\s+(\\S+)/.exec(args.line ?? '');
    if (m && sessions.get(args.agentId)) sessions.get(args.agentId).permission = m[1];
    return { result: { kind: 'success', text: /strata-gate/.test(args.line ?? '') ? 'strata-gate active' : '' } };
  }
  if (method === 'session/prompt') {
    const s = sessions.get(r.sessionId);
    void play(s, r.requestId, (r.content ?? []).map(p => p.text ?? '').join(''));
    return {};
  }
  return null;
}

function sendText(socket, text) {
  const data = Buffer.from(text);
  const head = data.length < 126 ? Buffer.from([0x81, data.length]) : Buffer.from([0x81, 126, data.length >> 8, data.length & 255]);
  if (!socket.destroyed) socket.write(Buffer.concat([head, data]));
}
function frames(socket, onText) {
  let buf = Buffer.alloc(0);
  socket.on('data', chunk => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (buf.length < 2) return;
      const op = buf[0] & 15; let len = buf[1] & 127; let at = 2;
      if (len === 126) { if (buf.length < 4) return; len = buf.readUInt16BE(2); at = 4; }
      const masked = (buf[1] & 128) !== 0;
      if (buf.length < at + (masked ? 4 : 0) + len) return;
      const mask = masked ? buf.subarray(at, at + 4) : null; at += masked ? 4 : 0;
      const payload = Buffer.from(buf.subarray(at, at + len));
      if (mask) for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
      buf = buf.subarray(at + len);
      if (op === 1) onText(payload.toString());
      else if (op === 8) { socket.end(Buffer.from([0x88, 0])); return; }
      else if (op === 9) socket.write(Buffer.concat([Buffer.from([0x8a, payload.length]), payload]));
    }
  });
}

const server = createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');
  if (req.method === 'GET' && url.pathname === '/') {
    if (url.searchParams.get('token') !== token) { res.writeHead(403).end(); return; }
    res.writeHead(302, { 'set-cookie': 'dsh-auth-fake=1; Path=/', location: '/' }).end();
    return;
  }
  if (req.method === 'POST' && url.pathname.startsWith('/api/')) {
    let body = '';
    req.on('data', c => { body += c; });
    req.on('end', () => {
      const result = { ok: true, value: rpc(url.pathname.slice(5), JSON.parse(body).payload?.args ?? {}) };
      res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ result }));
    });
    return;
  }
  res.writeHead(404).end();
});
server.on('upgrade', (req, socket) => {
  const accept = createHash('sha1').update(\`\${req.headers['sec-websocket-key']}258EAFA5-E914-47DA-95CA-C5AB0DC85B11\`).digest('base64');
  socket.write(\`HTTP/1.1 101 Switching Protocols\\r\\nUpgrade: websocket\\r\\nConnection: Upgrade\\r\\nSec-WebSocket-Accept: \${accept}\\r\\n\\r\\n\`);
  const open = new Map();
  socket.on('close', () => { for (const stop of open.values()) stop(); open.clear(); });
  socket.on('error', () => {});
  frames(socket, text => {
    let m; try { m = JSON.parse(text); } catch { return; }
    if (m.type === 'cancel') { open.get(m.streamId)?.(); open.delete(m.streamId); return; }
    if (m.type !== 'open') return;
    const send = value => sendText(socket, JSON.stringify({ type: 'item', streamId: m.streamId, value }));
    if (m.endpoint !== 'session/follow') { open.set(m.streamId, () => {}); return; }
    const s = sessions.get(m.payload?.args?.request?.address?.sessionId);
    if (!s) return;
    send(snapshot(s));
    s.followers.add(send);
    open.set(m.streamId, () => s.followers.delete(send));
  });
});
server.listen(0, '127.0.0.1', () => { process.stdout.write(\`http://127.0.0.1:\${server.address().port}/?token=\${token}\\n\`); });
`, 'utf8');

    const wakes = [];
    const bridge = createAgentBridge({
      dataDir: join(root, 'data'),
      localInstances: () => [{ id: 'inst', label: 'Fake', baseUrl: 'http://127.0.0.1:9', modelId: 'fake-model', context: 32768 }],
      connections: () => [],
      env: { ...process.env, STRATA_HARNESS_DIR: hdir },
      startTimeoutMs: 20_000,
      jobSettleGraceMs: scenario.graceMs,
      onWake: (chatId, requestId) => wakes.push({ chatId, requestId }),
    });
    t.after(async () => { await bridge.close(); try { rmSync(root, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });

    const firstFrames = [];
    await bridge.runTurn({ chatId: `bg-multi-${scenario.name}`, message: 'start two builds', workspacePath: ws, mode: 'bypass', onFrame: f => firstFrames.push(f) });
    assert.equal(firstFrames.at(-1).noteReason, 'background-job', scenario.name);

    const end = Date.now() + 8_000;
    while ((wakes.length < 1 || bridge.isRunning(`bg-multi-${scenario.name}`)) && Date.now() < end) {
      await new Promise(r => setTimeout(r, 30));
    }
    assert.equal(wakes.length, 1, `${scenario.name}: fallback wake fired once after both jobs settled`);
    const resumed = [];
    assert.ok(bridge.attach({ chatId: `bg-multi-${scenario.name}`, requestId: wakes[0].requestId, onFrame: f => resumed.push(f) }));
    const content = resumed.map(f => (f.type === 'resync' ? f.content : f.type === 'delta' ? f.text : '')).join('');
    assert.match(content, new RegExp(`Both ${scenario.name} background jobs completed\\.`));
  }
});
