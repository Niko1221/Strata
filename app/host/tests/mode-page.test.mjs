// The mode menu on the real page modules, the real host and the real Harness: in a Bypass chat Plan is picked in a bad moment, and the model writes a file as soon as it may.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { createServer } from 'node:http';
import { until, wait } from './helpers/goals-rig.mjs';
import { openWindow, realHost } from './helpers/goals-page.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

const opt = { skip: process.env.STRATA_HARNESS_DIR ? false : 'set STRATA_HARNESS_DIR to the staged Strata Harness', timeout: 100_000 };
/** A host and a window with a new chat in Bypass. `ends`: the last reply is over; what the page shows, whether the file was written, and what the person was told. */
async function bypassChat(t) {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model);
  const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'bypass' });
  const ends = async (w, file) => {
    await until(() => !w.S.liveChatIds().length && w.chat(id).messages.at(-1).agentTurn, 'the end of the reply', 60_000);
    return { shows: w.chat(id).preferences.mode, wrote: readdirSync(h.home, { recursive: true }).some(f => String(f).endsWith(file)), told: w.S.getState().toasts.map(x => x.title) };
  };
  return { h, a, id, ends };
}
const RIGHT = { shows: 'plan', wrote: false, told: [] };

test('the page is reloaded while the reply is still starting: the reply works in Plan', opt, async t => {
  const { h, a, id, ends } = await bypassChat(t);
  void a.S.sendMessage('SCRIPT:tool reload.txt yes', { target: id }); await wait(300); a.S.setChatPreferences(id, { mode: 'plan' });
  await a.S.flushSessions(); await wait(300); a.source.close();
  const b = await openWindow('b', h.base); await until(() => b.chat(id) && b.S.liveChatIds().length, 'the page takes the reply over', 20_000);
  assert.deepEqual(await ends(b, 'reload.txt'), RIGHT);
});

test('the event stream is lost for good while the reply is still starting: the reply works in Plan', opt, async t => {
  const { a, id, ends } = await bypassChat(t);
  const sent = a.S.sendMessage('SCRIPT:tool lost.txt yes', { target: id }); await wait(300); a.S.setChatPreferences(id, { mode: 'plan' });
  await wait(100); const stream = a.source; stream.sleep(); stream.forget(); await wait(300); stream.wake(); await sent;
  assert.deepEqual(await ends(a, 'lost.txt'), RIGHT);
});

test('a message with a picture goes to a slow model server, and the second window picks Plan before the host knows the message: the reply works in Plan, and both windows show it', opt, async t => {
  const { h, a, id, ends } = await bypassChat(t), real = globalThis.fetch, png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  let asked = 0; const slow = createServer(async (req, res) => {
    const chunks = []; for await (const c of req) chunks.push(c); if (req.method === 'GET') { asked++; await wait(1500); }
    const r = await real(new URL(h.worker.url).origin + req.url, { method: req.method, headers: { 'content-type': 'application/json' }, ...(req.method === 'GET' ? {} : { body: Buffer.concat(chunks) }) });
    res.writeHead(r.status, { 'content-type': r.headers.get('content-type') ?? 'application/json' }); res.end(Buffer.from(await r.arrayBuffer()));
  });
  await new Promise(r => slow.listen(0, '127.0.0.1', r)); t.after(() => { slow.closeAllConnections(); slow.close(); });
  const { connections } = await h.api('/api/model-providers', { kind: 'custom', name: 'Slow', baseUrl: `http://127.0.0.1:${slow.address().port}/v1`, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'scripted-model', name: 'm', contextMax: 65536, reasoning: false, vision: true }] });
  a.S.selectRemoteModel(h.model); await a.S.sendMessage('hello', { target: id }); const b = await openWindow('b', h.base); await until(() => b.chat(id), 'the chat in the other window', 10_000); b.S.selectSession(id); await until(() => !b.chat(id).summary, 'the whole chat', 10_000);
  await until(() => a.S.getState().providers.connections.some(c => c.name === 'Slow'), 'the slow server', 10_000); a.S.selectRemoteModel({ connectionId: connections.find(c => c.name === 'Slow').id, modelId: 'scripted-model' });
  // The picture store of a browser is not here: the picture is put into the request on its way.
  globalThis.fetch = (url, o) => real(url, String(url).endsWith('/api/chat/stream') ? { ...o, body: JSON.stringify({ ...JSON.parse(o.body), images: [{ url: png }] }) } : o); t.after(() => { globalThis.fetch = real; });
  asked = 0; const sent = a.S.sendMessage('SCRIPT:tool picture.txt yes', { target: id }); await until(() => asked, 'the server is asked what it can', 10_000);
  assert.deepEqual((await h.api('/api/chat/active')).turns, [], 'the host does not know the message yet'); b.S.setChatPreferences(id, { mode: 'plan' }); assert.equal(b.chat(id).preferences.mode, 'plan');
  await sent; assert.ok(asked); assert.deepEqual([await ends(a, 'picture.txt'), b.chat(id).preferences.mode, b.S.getState().toasts.length], [RIGHT, 'plan', 0]);
});

/** A chat in Bypass that both windows show whole. `sleep()`: the first window is cut off, and nothing of it gets through until `wake()`. */
async function twoWindows(t) {
  const { h, a, id, ends } = await bypassChat(t), own = a.source, proto = globalThis.EventSource.prototype, { go } = proto, held = []; await a.S.sendMessage('hello', { target: id }); await a.S.flushSessions();
  const b = await openWindow('b', h.base); await until(() => b.chat(id), 'the chat in the other window', 10_000); b.S.selectSession(id); await until(() => !b.chat(id).summary, 'the whole chat', 10_000);
  const sleep = async () => { proto.go = function () { this.abort = new AbortController(); held.push(this); }; own.sleep(); own.forget(); await wait(100); }, wake = () => { proto.go = go; for (const x of held.splice(0)) if (!x.closed) void x.go(); }; t.after(() => { proto.go = go; });
  return { h, a, b, id, ends, sleep, wake };
}

test('a message comes from a window that still shows Read only, and the chat is in Auto by a newer word: nothing is written; a goal brings its mode to the chat', opt, async t => {
  const { h, a, id, ends } = await bypassChat(t); await a.S.sendMessage('hello', { target: id }); await ends(a, 'none'); const mode = async () => (await h.api('/api/chat/active')).modes.find(m => m.chatId === id).mode;
  const post = async message => { const r = await fetch(h.base + '/api/chat/stream', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ sessionId: id, message, mode: 'plan', modeN: 1, remoteModel: h.model }) }); return (await r.text()).split('\n').filter(Boolean).map(x => JSON.parse(x)); };
  const frames = await post('SCRIPT:tool narrow.txt yes'); assert.deepEqual([frames.find(f => f.type === 'start').mode, readdirSync(h.home, { recursive: true }).some(f => String(f).endsWith('narrow.txt')), await mode()], ['plan', false, 'bypass']);
  await post('/goal write narrow.txt'); assert.equal(await mode(), 'plan'); assert.ok(!readdirSync(h.home, { recursive: true }).some(f => String(f).endsWith('narrow.txt')));
});

test('a mode is picked in one window: the other one hears it at once, and when it was away it finds it when it is back', opt, async t => {
  const { a, b, id, sleep, wake } = await twoWindows(t); assert.equal(a.chat(id).preferences.mode, 'bypass');
  b.S.setChatPreferences(id, { mode: 'plan' }); await until(() => a.chat(id).preferences.mode === 'plan', 'the event', 5000);
  await sleep(); b.S.setChatPreferences(id, { mode: 'manual' }); await wait(500); assert.equal(a.chat(id).preferences.mode, 'plan', 'it sleeps');
  wake(); await until(() => a.chat(id).preferences.mode === 'manual', 'the list', 20_000); assert.deepEqual([a.S.getState().toasts, b.S.getState().toasts].flat().filter(x => x.title.includes('mode') || x.title.includes('permission')), []);
});

test('Plan is picked in one window while the other one sleeps, and the app starts again: both windows show Plan, and the next message of the one that slept writes nothing', opt, async t => {
  const { h, a, b, id, ends, sleep, wake } = await twoWindows(t); await sleep();
  b.S.setChatPreferences(id, { mode: 'plan' }); await until(async () => (await h.api('/api/chat/active')).modes.some(m => m.chatId === id && m.mode === 'plan'), 'the pick', 10_000); await b.S.flushSessions();
  await h.stop(); await h.start(); assert.equal(a.chat(id).preferences.mode, 'bypass', 'it slept');
  // The page says its older word again before it has heard anything: the host knows the newer one.
  const sent = await h.api('/api/chat/mode', { sessionId: id, mode: 'bypass', n: Date.now() - 60_000 }); assert.equal(sent.mode, 'plan');
  wake(); await until(() => a.S.getState().connection === 'live' && a.chat(id).preferences.mode === 'plan', 'the window is back', 30_000);
  await a.S.sendMessage('SCRIPT:tool slept.txt yes', { target: id }); const { shows, wrote } = await ends(a, 'slept.txt'); assert.deepEqual([shows, wrote, b.chat(id).preferences.mode], ['plan', false, 'plan']);
});
