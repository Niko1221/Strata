// All chat answers of a window on its one event stream: the page's own client.ts against the host's chat-channel.mjs and EventHub, over real HTTP.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { createServer, request } from 'node:http';
import { readFileSync } from 'node:fs';
import { CHANNEL_HEADER, STREAM_HEADER, createChatChannels } from '../server/chat-channel.mjs';
import { EVENT_BACKLOG_MAX, EventHub, readBody, writeFrame } from '../server/util.mjs';

const wait = ms => new Promise(r => setTimeout(r, ms));
async function until(fn, what, ms = 8000) { const end = Date.now() + ms; while (!fn()) { if (Date.now() > end) assert.fail(`timed out: ${what}`); await wait(10); } }
const line = o => `${JSON.stringify(o)}\n`;

/** A small EventSource over node:http: enough for the client (named events, close, error). As a browser it connects again by itself and names the last event id. */
class Source extends EventTarget {
  static pause = 30;
  constructor(url) { super(); this.go(url); }
  go(url) {
    let over = false;
    const broke = () => { if (this.closed || over) return; over = true; this.dispatchEvent(new Event('error')); setTimeout(() => { if (!this.closed) this.go(url); }, Source.pause); };
    this.req = request(url, { headers: this.last ? { 'last-event-id': this.last } : {} }, res => {
      this.dispatchEvent(new Event('open'));
      let buf = ''; res.setEncoding('utf8');
      res.on('data', d => { buf += d; let i; while (!this.closed && (i = buf.indexOf('\n\n')) >= 0) { const part = buf.slice(0, i); buf = buf.slice(i + 2); const field = name => new RegExp('(?:^|\\n)' + name + ': ([^\\n]*)').exec(part)?.[1]; this.last = field('id') ?? this.last; if (field('data')) this.dispatchEvent(new MessageEvent(field('event') ?? 'message', { data: field('data'), lastEventId: this.last ?? '' })); } });
      res.on('error', () => {}); res.on('close', broke);
    });
    this.req.on('error', broke); this.req.end();
  }
  close() { this.closed = true; this.req.destroy(); }
}

let copies = 0;
/** `chat(out, body)` is the route of the host. Every page has its own copy of client.ts, as every window has. */
async function page(t, chat, { withChannel = true } = {}) {
  const hub = new EventHub(), channels = createChatChannels(), seen = { posts: [], streams: [] };
  const server = createServer(async (req, res) => {
    const url = new URL(req.url, 'http://x'); req.on('error', () => {});
    if (url.pathname === '/api/events') { seen.sse = res; const write = res.write; res.write = function (s) { seen.channel = /chat-channel\nid: ([^:]+)/.exec(s)?.[1] ?? seen.channel; return write.apply(this, arguments); }; hub.add(res); if (withChannel && url.searchParams.get('chat') === '1') channels.join(res, req.headers['last-event-id'] ?? url.searchParams.get('resume')); return; }
    const body = await readBody(req); seen.posts.push(url.pathname);
    if (url.pathname === '/api/chat/detach') { res.writeHead(200, { 'content-type': 'application/json' }); res.end(line({ detached: channels.drop(req.headers[CHANNEL_HEADER], body.stream) })); return; }
    try {
      if (body.refuse) { res.writeHead(409, { 'content-type': 'application/json' }); res.end('{"error":"no"}'); return; }
      const out = channels.open(req, res, { 'content-type': 'application/x-ndjson; charset=utf-8' });
      const s = { out, closed: 0 }; seen.streams.push(s); out.on('close', () => { s.closed++; s.whole = out.writableEnded; });
      await chat(out, body);
    } catch { /* the route threw: serveRequest ends the answer */ } finally { res.carried?.end(); }
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const { build } = await import('esbuild');
  const { outputFiles } = await build({ entryPoints: ['src/lib/client.ts'], bundle: true, write: false, platform: 'node', format: 'esm' });
  const before = globalThis.EventSource;
  globalThis.EventSource = Source; globalThis.__STRATA_HOST__ = `http://127.0.0.1:${server.address().port}`;
  const client = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text + `\n// ${++copies}`).toString('base64')}`);
  const status = [], close = client.onEvent(() => {}, s => status.push(s));
  t.after(async () => { close(); globalThis.EventSource = before; delete globalThis.__STRATA_HOST__; server.closeAllConnections(); await new Promise(r => server.close(r)); });
  return { client, channels, seen, status };
}

test('ten answers at once use the one event stream, whole and in order', async t => {
  const p = await page(t, async (out, body) => { for (let i = 0; i < 200; i++) { out.write(line({ type: 'delta', text: `${body.id}.${i} äß\u2028\n"x"` })); if (i % 50 === 0) await wait(1); } out.end(line({ type: 'done' })); });
  const got = await Promise.all(Array.from({ length: 10 }, async (_, id) => { const f = []; await p.client.streamPost('/api/chat/stream', { id }, x => f.push(x)); return f; }));
  got.forEach((f, id) => { assert.equal(f.length, 201); f.slice(0, 200).forEach((x, i) => assert.equal(x.text, `${id}.${i} äß\u2028\n"x"`)); assert.equal(f[200].type, 'done'); });
  assert.ok(p.seen.streams.every(s => s.out.constructor.name === 'CarriedResponse' && s.closed === 1 && s.whole));
  assert.ok(!p.seen.posts.includes('/api/chat/detach'), 'a finished answer needs no detach');
});

test('the page lets go of one answer, the others go on', async t => {
  const p = await page(t, async out => { out.write(line({ type: 'start' })); await new Promise(r => out.once('close', r)); });
  const a = new AbortController(), b = new AbortController(); let starts = 0;
  const one = p.client.streamPost('/api/chat/stream', {}, () => starts++, a.signal), two = p.client.streamPost('/api/chat/stream', {}, () => starts++, b.signal);
  two.catch(() => {});
  await until(() => starts === 2, 'both run');
  a.abort(); await assert.rejects(one, { name: 'AbortError' });
  await until(() => p.seen.streams.some(s => s.closed), 'the host lets go of one');
  assert.equal(p.seen.streams.filter(s => s.closed).length, 1);
  assert.equal(p.seen.streams.find(s => s.closed).whole, false, 'as with a closed connection');
  b.abort(); await assert.rejects(two, { name: 'AbortError' });
});

test('a refusal, a throwing reader and a throwing route end as on an own connection', async t => {
  const p = await page(t, async (out, body) => { out.write(line({ type: 'start' })); if (body.boom) throw new Error('route'); await new Promise(r => out.once('close', r)); });
  await assert.rejects(p.client.streamPost('/api/chat/stream', { refuse: true }, () => {}), { name: 'ApiError', status: 409 });
  await assert.rejects(p.client.streamPost('/api/chat/stream', {}, () => { throw new Error('reader'); }), /reader/);
  await until(() => p.seen.streams[0].closed === 1, 'detached after the reader failed');
  await p.client.streamPost('/api/chat/stream', { boom: true }, () => {});   // ends without a final frame, the store says "interrupted"
});

test('the event stream breaks again and again: every answer goes on, nothing is lost and nothing comes twice', async t => {
  const p = await page(t, async (out, body) => { for (let i = 0; i < 150; i++) { out.write(line({ type: 'delta', text: `${body.id}.${i}` })); await wait(4); } out.end(line({ type: 'done' })); });
  const runs = [1, 2, 3].map(async id => { const f = []; await p.client.streamPost('/api/chat/stream', { id }, x => f.push(x.text ?? x.type)); return f; });
  await until(() => p.seen.streams.length === 3, 'three run');
  let asked; for (let i = 0; i < 4; i++) {
    const { sse } = p.seen, offline = p.status.filter(s => s === 'offline').length; await wait(40); sse.destroy();
    await until(() => p.status.filter(s => s === 'offline').length > offline, 'the page sees it'); if (i === 2) asked = p.client.streamPost('/api/chat/stream', { id: 4 }, () => {});
    await until(() => p.seen.sse !== sse, 'the page is back');
  }
  for (const [i, f] of (await Promise.all(runs)).entries()) assert.deepEqual(f, [...Array.from({ length: 150 }, (_, n) => `${i + 1}.${n}`), 'done']);
  await asked;
  assert.ok(p.seen.streams.every(s => s.out.constructor.name === 'CarriedResponse' && s.whole), 'also the answer that was asked for while the stream was away');
  assert.equal(p.channels.size, 1);
});

test('the host kept the channel no longer: every answer ends as a closed connection and the turns are detached', async t => {
  const p = await page(t, async out => { out.write(line({ type: 'start' })); await new Promise(r => out.once('close', r)); });
  let starts = 0; const runs = [1, 2, 3].map(() => p.client.streamPost('/api/chat/stream', {}, () => starts++)); runs.forEach(r => r.catch(() => {}));
  await until(() => starts === 3, 'three run');
  assert.equal(p.channels.drop(p.seen.channel, undefined), true);
  for (const r of runs) await assert.rejects(r, e => e instanceof TypeError && e.name === 'ChannelClosed');
  assert.ok(p.seen.streams.every(s => s.closed === 1 && !s.whole), 'the host detached all');
  await until(() => p.channels.size === 1, 'a new channel');
});

test('Stop while the host cannot be reached: the host learns it when the stream is back; a closed page is told at once', async t => {
  const heard = {}, before = globalThis.addEventListener; globalThis.addEventListener = (name, fn) => { heard[name] = fn; }; t.after(() => { globalThis.addEventListener = before; });
  const p = await page(t, async out => { const timer = setInterval(() => out.write(line({ type: 'delta', text: 'a' })), 10); await new Promise(r => out.once('close', r)); clearInterval(timer); });
  const stop = new AbortController(); let got = 0;
  const one = p.client.streamPost('/api/chat/stream', {}, () => got++, stop.signal), two = p.client.streamPost('/api/chat/stream', {}, () => {}); two.catch(() => {});
  await until(() => got, 'it runs');
  const real = globalThis.fetch; globalThis.fetch = async () => { throw new TypeError('fetch failed'); };
  p.seen.sse.destroy(); stop.abort(); await assert.rejects(one, { name: 'AbortError' }); await wait(5); globalThis.fetch = real;
  await until(() => p.seen.streams.filter(s => s.closed).length === 1, 'the host stops this one');
  assert.equal(p.seen.posts.filter(x => x === '/api/chat/detach').length, 1, 'told once');
  heard.pagehide();
  await until(() => p.seen.streams.every(s => s.closed === 1), 'the page closed');
});

test('a host without channels (an older one): each answer has its own connection', async t => {
  const p = await page(t, async out => { out.write(line({ type: 'delta', text: 'a' })); out.end(line({ type: 'done' })); }, { withChannel: false });
  const f = []; await p.client.streamPost('/api/chat/stream', {}, x => f.push(x.type));
  assert.deepEqual(f, ['delta', 'done']);
  assert.notEqual(p.seen.streams[0].out.constructor.name, 'CarriedResponse');
});

test('a silent stream, also after a sleep of the PC, is replaced and the answer goes on; without the host it ends after 30 seconds', async t => {
  const { build } = await import('esbuild');
  const { outputFiles } = await build({ entryPoints: ['src/lib/client.ts'], bundle: true, write: false, platform: 'node', format: 'esm' });
  const client = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text + `\n// ${++copies}`).toString('base64')}`);
  const sources = [], before = [globalThis.EventSource, globalThis.fetch];
  globalThis.EventSource = class extends EventTarget { constructor(url) { super(); this.url = url; sources.push(this); } send(event, body, lastEventId) { this.dispatchEvent(new MessageEvent(event, { data: JSON.stringify(body), lastEventId })); } close() { this.closed = true; } };
  globalThis.fetch = async () => new Response('{"stream":"s1"}', { headers: { 'content-type': 'application/json' } });
  t.after(() => { [globalThis.EventSource, globalThis.fetch] = before; });
  let now = 1; t.mock.timers.enable({ apis: ['setInterval'] }); t.mock.method(Date, 'now', () => now);
  const check = () => { now += 5000; t.mock.timers.tick(5000); };
  const close = client.onEvent(() => {}); sources[0].send('chat-channel', { id: 'c1' }, 'c1:0');
  const seen = [], answer = client.streamPost('/api/chat/stream', {}, f => seen.push(f)); answer.catch(() => {});
  await wait(20); sources[0].send('chat-frame', { s: 's1', f: { type: 'start' } }, 'c1:7');
  now += 600_000; check();   // asleep: no timer ran in between
  assert.equal(sources.length, 2); assert.ok(sources[0].closed); assert.match(sources[1].url, /&chat=1&resume=c1%3A7$/);
  sources[1].send('chat-channel', { id: 'c1' }, 'c1:7'); sources[1].send('chat-frame', { s: 's1', f: { type: 'delta' } }, 'c1:8');
  check(); check(); await wait(5);
  assert.deepEqual(seen.map(f => f.type), ['start', 'delta']);
  sources.at(-1).dispatchEvent(new Event('error'));
  let ended = false; answer.catch(() => { ended = true; });
  for (let i = 0; i < 5; i++) check();
  await wait(5); assert.equal(ended, false, 'the host keeps its frames for 30 seconds, so the page waits');
  check(); check();
  await assert.rejects(answer, { name: 'ChannelClosed' });
  assert.match(sources.at(-1).url, /&chat=1$/, 'a new channel from here on');
  close();
});

/** An event stream whose window reads nothing. */
function deaf(hub, channels, last) {
  let id;
  const res = Object.assign(new EventEmitter(), { writableLength: 0, writeHead() {}, said: '', write(s) { this.said += s; id ??= /"id":"([^"]+)"/.exec(s)?.[1]; this.writableLength += s.length; return false; }, destroy() { if (!this.destroyed) { this.destroyed = true; this.emit('close'); } } });
  hub.add(res); channels.join(res, last);
  const open = stream => channels.open({ headers: { [CHANNEL_HEADER]: id, [STREAM_HEADER]: stream } }, { writeHead() {}, end() {} }, {});
  return { res, open, get id() { return id; } };
}

test('a long catch-up may wait for a moment; a window that stopped reading is let go, and with too much missed all its answers are', t => {
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
  const hub = new EventHub(), channels = createChatChannels(), w = deaf(hub, channels), one = w.open('s1'), two = w.open('s2');
  let closed = 0; for (const s of [one, two]) s.on('close', () => closed++);
  for (let i = 0; i < 8; i++) writeFrame(one, { type: 'resync', content: 'x'.repeat(1024 * 1024) });
  hub.send('chats', {});
  assert.ok(w.res.writableLength > EVENT_BACKLOG_MAX && !w.res.destroyed, 'a large catch-up is no reason');
  t.mock.timers.tick(5001);
  writeFrame(two, { type: 'delta', text: 'x' });
  assert.ok(w.res.destroyed, 'the page must see its event stream end, or it waits for ever');
  const again = deaf(hub, channels, w.id + ':1');
  assert.notEqual(again.id, w.id, 'the frames in between are not kept: the page must learn it');
  assert.equal(closed, 2); assert.equal(one.writableEnded, false, 'detached, not ended');
});

test('an answer that the page let go of before its route opened is closed at once; unknown names never pile up', async () => {
  const channels = createChatChannels(), w = deaf(new EventHub(), channels);
  for (let i = 0; i < 200; i++) assert.equal(channels.drop(w.id, 'lost' + i), false);
  assert.equal(channels.drop(w.id, 'late'), false);
  let closed = 0; w.open('late').on('close', () => closed++);
  await wait(20); assert.equal(closed, 1);
  assert.equal(channels.drop('unknown', 's1'), false);
});

test('a page that comes back in time keeps its answers for good; one that does not is let go after 30 seconds', t => {
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'], now: 1000 });
  const hub = new EventHub(), channels = createChatChannels(), w = deaf(hub, channels), here = deaf(hub, channels), closed = [];
  const run = (page, stream) => { const out = page.open(stream); out.on('close', () => closed.push(stream)); return out; };
  const s1 = run(w, 's1'); run(here, 's2');
  here.res.destroy(); w.res.destroy(); t.mock.timers.tick(20_000);
  const back = deaf(hub, channels, w.id + ':0'); assert.equal(back.id, w.id);
  t.mock.timers.tick(9_000); assert.equal(channels.size, 2);
  t.mock.timers.tick(1000); assert.equal(channels.size, 1); assert.deepEqual(closed, ['s2']);
  t.mock.timers.tick(60_000); assert.deepEqual(closed, ['s2'], 'the short break is over'); assert.ok(!back.res.destroyed);
  s1.write(line({ type: 'delta', text: 'on' })); assert.match(back.res.said, /"text":"on"/);
});

test('a page connects again before the host saw its old connection end: the old one closes, and its end harms nothing', t => {
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'], now: 1000 });
  const hub = new EventHub(), channels = createChatChannels(), w = deaf(hub, channels), out = w.open('s1'), back = deaf(hub, channels, w.id + ':0');
  assert.ok(w.res.destroyed, 'or it would stay open and hear every event');
  t.mock.timers.tick(60_000); assert.equal(channels.size, 1); assert.equal(out.destroyed, false); assert.equal(out.away, false); assert.ok(!back.res.destroyed);
});

test('the frame that finds a window too slow comes with the next connection', t => {
  t.mock.timers.enable({ apis: ['Date', 'setTimeout'], now: 1000 });
  const hub = new EventHub(), channels = createChatChannels(), w = deaf(hub, channels), out = w.open('s1');
  writeFrame(out, { type: 'delta', text: 'w0' });
  hub.send('browser-view', { frame: 'x'.repeat(EVENT_BACKLOG_MAX) });   // the live picture of the preview browser on a slow line
  writeFrame(out, { type: 'delta', text: 'w1' }); t.mock.timers.tick(5001);
  writeFrame(out, { type: 'delta', text: 'w2' }); assert.ok(w.res.destroyed); assert.equal(out.away, true);
  writeFrame(out, { type: 'delta', text: 'w3' });
  const back = deaf(hub, channels, w.id + ':2');   // the page had w0 and w1
  assert.deepEqual([...back.res.said.matchAll(/"text":"(w\d)"/g)].map(m => m[1]), ['w2', 'w3']);
});

test('a page whose turn another page took over learns it before the frames that it missed, once', async t => {
  const hub = new EventHub(), channels = createChatChannels(), w = deaf(hub, channels), one = w.open('s1'), two = w.open('s2');
  one.taken(); assert.equal(one.away, false);   // it is there: nothing was taken from it
  w.res.destroy(); one.taken(); one.end(line({ type: 'done' })); two.write(line({ type: 'delta' }));
  const back = deaf(hub, channels, w.id + ':0'); assert.match(back.res.said, /^[^]*?"taken":\["s1"\]}\n\n[^]*"type":"done"/);
  back.res.destroy(); assert.match(deaf(hub, channels, w.id + ':0').res.said, /"taken":\[\]/);

  const p = await page(t, async out => { out.write(line({ type: 'start' })); await new Promise(r => out.once('close', r)); });
  const got = [], other = [], a = p.client.streamPost('/api/chat/stream', {}, f => got.push(f.type)), b = p.client.streamPost('/api/chat/stream', {}, f => other.push(f.type)); b.catch(() => {});
  await until(() => got.length && other.length, 'both run'); Source.pause = 100; t.after(() => { Source.pause = 30; });
  const [{ out }] = p.seen.streams; p.seen.sse.destroy(); await until(() => out.away, 'the page is away');
  out.write(line({ type: 'delta' })); out.taken(); out.end(line({ type: 'done' })); await a;
  assert.deepEqual([got, other], [['start', 'turn-taken', 'delta', 'done'], ['start']]);
});

test('while the host cannot be reached and no channel stands, an answer waits for the channel instead of taking a connection of its own', async t => {
  const { build } = await import('esbuild');
  const { outputFiles } = await build({ entryPoints: ['src/lib/client.ts'], bundle: true, write: false, platform: 'node', format: 'esm' });
  const client = await import(`data:text/javascript;base64,${Buffer.from(outputFiles[0].text + `\n// ${++copies}`).toString('base64')}`);
  const sources = [], asked = [], before = [globalThis.EventSource, globalThis.fetch], turn = async () => { for (let i = 0; i < 20; i++) await new Promise(r => setImmediate(r)); };
  globalThis.EventSource = class extends EventTarget { constructor() { super(); sources.push(this); } close() {} };
  globalThis.fetch = async (url, init) => { asked.push(init.headers['x-strata-channel']); return new Response('{"stream":"s1"}', { headers: { 'content-type': 'application/json' } }); };
  t.after(() => { [globalThis.EventSource, globalThis.fetch] = before; });
  t.mock.timers.enable({ apis: ['setInterval', 'setTimeout'] });
  const close = client.onEvent(() => {}); t.mock.timers.tick(5000); await turn();   // the first wait is over: the host does not answer
  sources[0].dispatchEvent(new Event('error'));
  const answer = client.streamPost('/api/chat/stream', {}, () => {}); answer.catch(() => {}); await turn();
  assert.deepEqual(asked, [], 'it waits');
  sources[0].dispatchEvent(new MessageEvent('chat-channel', { data: '{"id":"c1"}', lastEventId: 'c1:0' })); await turn();
  assert.deepEqual(asked, ['c1']); close();
});

test('every chat route of the host answers through the channel', () => {
  const own = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8').split('\n').map((text, i, all) => /x-ndjson/.test(text) && all.slice(Math.max(0, i - 1), i + 1).join('\n')).filter(text => text && /writeHead/.test(text));
  assert.equal(own.length, 1, 'only the revision of Time-skip, which no page reads, may write its own head: ' + own.join('\n'));
  // No request makes a route throw after its answer began, so this one is read, not run (page() above has the same line).
  assert.match(readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8'), /try \{ return await api\(req, res, path, method, url\); \}\s+finally \{[^}]*res\.carried\?\.end\(\);/, 'a route that throws ends its answer');
});
