import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { setImmediate } from 'node:timers/promises';
import { EventHub } from '../server/util.mjs';
import { monitorStream } from '../src/lib/monitor-stream.ts';

function subscribe(t, hub, monitorDelta = true) {
  const frames = [];
  const res = Object.assign(new EventEmitter(), {
    writeHead() {},
    write(frame) {
      if (frame.startsWith(':')) return;
      const [name, data] = frame.trim().split('\n');
      frames.push({ event: name.slice(7), body: JSON.parse(data.slice(6)), bytes: Buffer.byteLength(frame) });
    },
  });
  hub.add(res, { monitorDelta });
  t.after(() => res.emit('close'));
  return { frames, res };
}

test('rolling history and phase updates round-trip exactly alongside a legacy stream', t => {
  const hub = new EventHub();
  const modern = subscribe(t, hub), old = subscribe(t, hub, false);
  const seen = [];
  const stream = monitorStream(value => seen.push(value), () => assert.fail('unexpected recovery'));
  let history = [];
  for (let i = 0; i < 80; i++) {
    // Repeated timestamps, missing GPU readings and multiple phase updates between samples.
    if (i !== 74) history = [...history.slice(-59), { t: Math.floor(i / 2), cpuLoad: i, gpus: [{ id: 'one', powerW: null }] }];
    const state = { phase: i === 74 ? 'thinking' : 'idle', history };
    hub.send('monitor', state);
    const frame = modern.frames[i];
    assert.equal(frame.event, 'monitor-update');
    assert.equal(old.frames[i].event, 'monitor');
    assert.deepEqual(old.frames[i].body, state);
    stream.receive(frame.body);
    assert.deepEqual(seen[i], state);
    if (i > 0) assert.equal(frame.body.value.history.length, i === 74 ? 0 : 1);
    if (i >= 60) assert.ok(frame.bytes < old.frames[i].bytes / 10);
  }
  assert.equal(seen[73].history, seen[74].history);
  assert.equal(seen[0].history.length, 1, 'subsequent updates never mutate older snapshots');
  const replaced = history.map(s => ({ ...s, cpuLoad: null }));
  hub.send('monitor', { history: replaced });
  assert.deepEqual(modern.frames.at(-1).body.value.history, replaced);
  hub.send('monitor', { history: [] });
  assert.equal(modern.frames.at(-1).body.keep, undefined);
});

test('each new or previously stalled reader gets its own fresh base, other tabs keep receiving deltas', t => {
  const hub = new EventHub(), first = subscribe(t, hub);
  const history = [{ t: 1 }, { t: 2 }];
  hub.send('monitor', { history });
  const slow = subscribe(t, hub);
  hub.send('monitor', { history });
  assert.equal(first.frames.at(-1).body.keep, 2);
  assert.deepEqual(slow.frames.at(-1).body.value.history, history);
  slow.res.writableNeedDrain = true;
  hub.send('monitor', { history });
  assert.equal(slow.frames.length, 1);
  hub.send('task', { id: 'one' });
  assert.equal(slow.frames.at(-1).event, 'task');
  slow.res.writableNeedDrain = false;
  const next = [...history, { t: 3 }];
  hub.send('monitor', { history: next });
  assert.deepEqual(slow.frames.at(-1).body.value.history, next);
  assert.equal(first.frames.at(-1).body.keep, 2);
});

test('a sequence gap fetches one base, skips stale frames and resumes in order', async t => {
  const hub = new EventHub(), { frames } = subscribe(t, hub);
  const seen = [];
  let requests = 0;
  const history = [{ t: 1 }, { t: 2 }];
  const stream = monitorStream(value => seen.push(value), async () => {
    requests++;
    return hub.monitorSnapshot({ history });
  });
  for (let i = 0; i < 4; i++) hub.send('monitor', { history });
  stream.receive(frames[0].body);
  stream.receive(frames[2].body);
  stream.receive(frames[3].body);
  assert.equal(requests, 1);
  await setImmediate();
  stream.receive(frames[1].body);
  assert.equal(seen.length, 2);
  const next = [...history, { t: 3 }];
  hub.send('monitor', { history: next });
  stream.receive(frames[4].body);
  assert.deepEqual(seen.at(-1).history, next);
});

test('reconnect discards pending recovery even when the new host restarts sequence numbering', async () => {
  const seen = [];
  let signal;
  const stream = monitorStream(value => seen.push(value), async s => {
    signal = s;
    return { seq: 9, value: { history: [{ t: 9 }] } };
  });
  stream.receive({ seq: 8, keep: 3, value: { history: [] } });
  stream.reset();
  assert.ok(signal.aborted);
  stream.receive({ seq: 1, value: { history: [{ t: 10 }] } });
  await setImmediate();
  assert.deepEqual(seen, [{ history: [{ t: 10 }] }]);
});

test('the client still accepts legacy snapshots, handles unnamed heartbeats and reconnects a silent stream', async t => {
  const { build } = await import('esbuild');
  const { outputFiles } = await build({ entryPoints: ['src/lib/client.ts'], bundle: true, write: false, platform: 'node', format: 'esm' });
  const { onEvent } = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text).toString('base64')}`);
  t.mock.timers.enable({ apis: ['Date', 'setInterval'], now: 1 });
  const connections = [];
  const original = globalThis.EventSource;
  globalThis.EventSource = class extends EventTarget {
    constructor(url) {
      super();
      this.url = url;
      connections.push(this);
    }
    send(event, body) { this.dispatchEvent(new MessageEvent(event, { data: JSON.stringify(body) })); }
    close() { this.closed = true; }
  };
  t.after(() => { if (original) globalThis.EventSource = original; else delete globalThis.EventSource; });
  const events = [], statuses = [];
  const stop = onEvent(e => events.push(e), status => statuses.push(status));
  const [source] = connections;
  assert.match(source.url, /api\/events\?monitor=delta&chat=1$/);
  source.send('open');
  source.send('monitor', { history: [{ t: 1 }] });
  t.mock.timers.tick(10000);
  source.send('message', {});
  t.mock.timers.tick(5000);
  assert.equal(connections.length, 1, 'a proxy heartbeat keeps the stream alive');
  t.mock.timers.tick(10000);
  assert.ok(source.closed);
  assert.equal(connections.length, 2);
  connections[1].send('open');
  connections[1].send('monitor-update', { seq: 4, value: { history: [{ t: 4 }] } });
  connections[1].send('monitor-update', { seq: 5, keep: 1, value: { history: [{ t: 5 }] } });
  assert.deepEqual(statuses, ['live', 'offline', 'live']);
  assert.deepEqual(events.map(event => event.event), ['monitor', 'message', 'monitor', 'monitor']);
  assert.deepEqual(events.at(-1).data.history, [{ t: 4 }, { t: 5 }]);
  stop();
  t.mock.timers.tick(20000);
  assert.ok(connections[1].closed);
  assert.equal(connections.length, 2);
});
