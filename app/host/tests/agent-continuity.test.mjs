import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setImmediate } from 'node:timers/promises';
import { requestReceipts } from '../server/agent/request-receipts.mjs';
import { followSession } from '../server/agent/session-follow.mjs';
import { GatewayClient } from '../server/agent/gateway-client.mjs';

function directory(t) {
  const root = mkdtempSync(join(tmpdir(), 'strata-turns-'));
  t.after(() => rmSync(root, { force: true, recursive: true, maxRetries: 3 }));
  return root;
}

test('one committed request per chat, including competing writers and missing terminal receipts', t => {
  const root = directory(t);
  const a = requestReceipts(root), b = requestReceipts(root);
  try {
    const first = a.reserve('chatA', 'id');
    assert.equal(b.reserve('chatA', 'id'), null);
    assert.equal(first.take('other', 'id'), null);
    const submitted = first.take('chatA', 'id');
    assert.equal(first.take('chatA', 'id'), null);
    submitted.dispatch('first', 10);
    const second = b.reserve('chatB', 'id').take('chatB', 'id');
    second.dispatch('second', 21);
    second.finish('completed', 42);
    second.finish('interrupted');
    a.close(); b.close();
    assert.equal(a.reserve('chatA', 'id'), null);
    assert.equal(a.reserve('chatB', 'id'), null);
    assert.deepEqual({ ...a.receipt('chatA', 'id') }, { session: 'first', state: 'submitted', cursor: 10 });
    assert.deepEqual({ ...a.receipt('chatB', 'id') }, { session: 'second', state: 'completed', cursor: 42 });
    b.purge('chatA');
    assert.equal(a.receipt('chatA', 'id'), undefined);
    assert.equal(a.receipt('chatB', 'id').state, 'completed');
  } finally { a.close(); b.close(); }
});

test('unreadable admission database cannot silently reset the duplicate check: it is kept and reported, and new claims hold', t => {
  const root = directory(t), log = [];
  writeFileSync(join(root, 'requests.sqlite'), 'broken request receipts');
  const store = requestReceipts(root, line => log.push(line));
  try {
    assert.ok(store.reserve('A', 'req'));
    assert.equal(store.reserve('A', 'req'), null);
    assert.equal(store.receipt('A', 'req').state, 'reserved');
    const kept = readdirSync(root).find(f => f.startsWith('requests.sqlite.damaged-'));
    assert.equal(readFileSync(join(root, kept), 'utf8'), 'broken request receipts');
    assert.equal(log.length, 1); assert.match(log[0], /could not be read/);
  } finally { store.close(); }
});

const rows = (start, end) => Array.from({ length: end - start + 1 }, (_, i) =>
  ({ type: 'event', event: { seq: start + i, type: 'assistant/message' } }));
const snapshot = (start, cursor, fields = {}) => ({ type: 'snapshot', header: { id: 's' }, cursor, records: rows(start, cursor), hasMore: start > 0, ...fields });
const chunk = (index, text) => ({ type: 'assistant-stream', frame: { type: 'chunk', index, attemptId: 'reply', chunk: { type: 'text-delta', text } } });
function follow(rpc, address = { kind: 'session', sessionId: 's' }) {
  const items = [], errors = [];
  let push;
  const gw = { openStream(_, __, callbacks) { push = callbacks.onItem; return { close() {} }; }, rpc };
  const stream = followSession(gw, { address, assistantStream: true },
    { onItem: i => items.push(i), onError: e => errors.push(e) });
  return { push, items, errors, close: stream.close };
}

test('a fork never replays parent approvals, replies or completion as its own work', () => {
  const child = follow(null, { kind: 'subagent', parentSessionId: 'p', childSessionId: 's', mode: 'continuable' });
  const item = snapshot(0, 4, { projections: { values: { subagent: { seq: 3 } } } });
  item.records[0].event.type = 'approval/request';
  item.records[2].event.type = 'turn/end';
  item.records[3].event.type = 'subagent/descriptor';
  child.push(item);
  child.push(rows(4, 4)[0]);
  child.push(rows(5, 5)[0]);
  assert.deepEqual(child.items[0].records, item.records.slice(3));
  assert.equal(child.items[0].cursor, 4);
  assert.deepEqual(child.items.slice(1), rows(5, 5));
  assert.deepEqual(child.errors, []);
  child.close();
});

test('reattachment restores 154 unseen messages in sequence before concurrent events', async () => {
  const calls = [];
  const f = follow(async (method, { request }) => {
    assert.equal(method, 'session/page');
    assert.equal(request.address.sessionId, 's');
    calls.push([request.throughSeq, request.beforeSeq]);
    return { records: rows(Math.max(0, request.beforeSeq - 50), request.beforeSeq - 1) };
  });
  f.push(snapshot(0, 0));
  f.push(snapshot(105, 154));
  f.push(rows(155, 155)[0]);
  f.push(rows(155, 155)[0]);
  await setImmediate();
  assert.deepEqual(f.errors, []);
  assert.deepEqual(calls, [[154,105],[154,55],[154,5]]);
  assert.deepEqual(f.items[1].records, rows(0, 154));
  assert.equal(f.items[2].event.seq, 155);
  assert.equal(f.items.length, 3);
});

test('a later snapshot supersedes work in flight, closing the subscription drops late pages', async () => {
  let release;
  const f = follow(() => new Promise(resolve => { release = resolve; }));
  f.push(snapshot(0, 0));
  f.push(snapshot(2, 5));
  f.push(chunk(0, 'old socket'));
  f.push(snapshot(0, 6));
  release({ records: rows(0, 1) });
  await setImmediate();
  f.push(snapshot(9, 10));
  f.close();
  release({ records: rows(0, 8) });
  await setImmediate();
  assert.deepEqual(f.errors, []);
  assert.deepEqual(f.items.map(i => i.cursor), [0,6]);
});

test('a missing page, a repeated page and another session never cross the cursor', async () => {
  for (const fields of [{ records: [] }, { records: rows(9, 12) }, { header: { id: 'other' } }]) {
    const f = follow(async () => fields);
    f.push(snapshot(0, 1));
    f.push(snapshot(9, 12, fields.header ? fields : {}));
    f.push(chunk(0, 'unsafe suffix'));
    await setImmediate();
    assert.equal(f.errors.length, 1);
    assert.equal(f.items.length, 1);
  }
});

test('socket reconnect fills a mid-answer gap once even after a second reconnect', () => {
  const f = follow();
  f.push(snapshot(0, 0));
  f.push(chunk(0, 'AB'));
  const activeAttempt = { attemptId: 'reply', nextIndex: 2, stream: [{ type: 'text-chunks', texts: ['AB', 'CD'] }] };
  for (let i = 0; i < 2; i++) f.push(snapshot(0, 0, { assistantStream: { activeAttempt } }));
  f.push(chunk(2, 'EF'));
  f.push(chunk(2, 'EF'));
  assert.equal(f.items.map(i => i.frame?.chunk?.text ?? '').join(''), 'ABCDEF');
});

test('a stream opened during replacement never opens twice and stale sockets cannot deliver', async t => {
  const sockets = [], seen = [];
  const original = globalThis.WebSocket;
  t.after(() => { globalThis.WebSocket = original; });
  globalThis.WebSocket = class {
    readyState = 0;
    sent = [];
    constructor() { sockets.push(this); }
    open() { this.readyState = 1; this.onopen(); }
    send(data) { this.sent.push(JSON.parse(data)); }
    close() { this.readyState = 3; this.onclose(); }
  };
  const client = new GatewayClient({ baseUrl: 'http://127.0.0.1:9', token: 'test' });
  const first = client.openStream('session/follow', {}, { onItem: value => seen.push(value) });
  sockets[0].open();
  await setImmediate();
  sockets[0].readyState = 2;
  client.openStream('session/follow', {}, {});
  sockets[1].open();
  sockets[0].close();
  await setImmediate();
  assert.equal(sockets[0].sent.length, 1);
  assert.deepEqual(sockets[1].sent.map(f => f.streamId), ['s1', 's2']);
  sockets.forEach((s, value) => s.onmessage({ data: JSON.stringify({ type: 'item', streamId: first.streamId, value }) }));
  assert.deepEqual(seen, [1]);
  client.close();
});
