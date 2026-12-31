// The event stream of a window breaks, or its window is killed, while another window opens or the host starts again. Real page modules, real host, real Harness, scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { skip, until, wait } from './helpers/goals-rig.mjs';
import { openWindow, realHost } from './helpers/goals-page.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open
const LONG = 90_000, opt = { skip, timeout: 215_000 };

const reply = (w, id) => w.chat(id)?.messages.filter(m => m.role === 'assistant' && !m.local).at(-1);
const show = m => JSON.stringify({ chars: m?.content.length, streaming: m?.streaming, interrupted: m?.interrupted, stopped: m?.stopped, error: m?.error });
const whole = (m, n, what) => assert.deepEqual([...(m?.content ?? '').matchAll(/\bw(\d+)/g)].map(x => Number(x[1])), Array.from({ length: n }, (_, i) => i), `${what}: ${show(m)}`);
const start = (w, text, preferences) => { const id = w.S.newSession().id; w.S.setChatPreferences(id, preferences); void w.S.sendMessage(text, { target: id }); return id; };
const runs = (w, id) => until(() => reply(w, id)?.content.length > 20, 'the answer begins', LONG);
const over = (w, id) => until(() => { const m = reply(w, id); return m && !m.streaming && !w.S.liveChatIds().includes(id); }, 'the answer ends', LONG).catch(e => { throw Error(e.message + ' ' + show(reply(w, id))); });
/** A window with its own event stream. kill(): it is gone without a word, as after a crash. */
async function open(t, name, h) {
  const every = globalThis.setInterval, clocks = [];
  globalThis.setInterval = (...x) => { const id = every(...x); clocks.push(id); return id; };
  const w = await openWindow(name, h.base).finally(() => { globalThis.setInterval = every; }), { source } = w;
  w.S.selectRemoteModel(h.model);
  return { S: w.S, chat: w.chat, source, kill() { for (const id of clocks) clearInterval(id); source.close(); } };
}

test('a second window opens while the event stream of the first is away', opt, async t => {
  const h = await realHost(t), a = await open(t, 'a', h);
  const plain = start(a, 'SCRIPT:slow 400', { agent: false }), agent = start(a, 'SCRIPT:slow 400', { mode: 'bypass' }), short = start(a, 'SCRIPT:slow 150', { mode: 'bypass' });
  for (const id of [plain, agent, short]) await runs(a, id);
  await a.S.flushSessions(); const cut = h.worker.aborted;
  a.source.sleep(); await wait(1200);   // the last save of A is over
  const b = await open(t, 'b', h);
  await until(() => reply(b, agent)?.streaming && reply(b, short)?.streaming, 'the new window takes the turns over', 20_000);
  await over(b, short);   // it ends before the first window is back
  assert.ok(reply(a, short).streaming, 'the first window does not know it yet');
  a.source.wake();
  for (const id of [plain, agent, short]) { await over(a, id); await over(b, id); }
  await wait(2500); await a.S.flushSessions(); await b.S.flushSessions();
  assert.equal(h.worker.aborted, cut, 'no request at the model was cut');
  whole(reply(a, plain), 400, 'the plain chat in its window');
  for (const [id, n] of [[agent, 400], [short, 150]]) {
    whole(reply(a, id), n, 'the first window'); whole(reply(b, id), n, 'the second window');
    assert.equal((await h.api(`/api/chats/${id}/conflicts`)).versions?.length ?? 0, 0, 'one window saves the chat, not both');
    whole((await h.api('/api/chats/' + id)).session.messages.at(-1), n, 'on the disk');
  }
  assert.deepEqual([a, b].flatMap(w => w.S.getState().toasts.map(x => x.title)), []); assert.equal(a.S.getState().sessionSave?.reason, undefined);

  // The other window is gone: the first one owns the next turn again.
  b.kill(); const next = start(a, 'SCRIPT:slow 5', { mode: 'bypass' }); await over(a, next); whole(reply(a, next), 5, 'later'); await a.S.flushSessions();
  whole((await h.api('/api/chats/' + next)).session.messages.at(-1), 5, 'later on the disk');
});

test('a window is killed while it shows a reply that the agent began by itself; a window is away for longer than the host keeps its answers', opt, async t => {
  const h = await realHost(t), a = await open(t, 'a', h);
  const id = start(a, (process.platform === 'win32' ? 'SCRIPT:call pwsh ' : 'SCRIPT:call bash ') + JSON.stringify({ command: 'sleep 4; echo "the build is ready"', description: 'build', run_in_background: true }), { mode: 'bypass' });
  await until(() => a.S.liveChatIds().includes(id), 'the first answer'); await over(a, id); await a.S.flushSessions(); const rows = a.chat(id).messages.length;
  for (const end = Date.now() + LONG; !a.S.liveChatIds().includes(id); await wait(1)) assert.ok(Date.now() < end, 'the agent answers by itself');
  a.kill();
  await until(async () => (await h.api('/api/chat/active')).woken.some(w => w.chatId === id), 'the host knows that nobody has it', 15_000);
  const b = await open(t, 'b', h);
  await until(() => b.chat(id)?.messages.length > rows && !b.S.liveChatIds().includes(id), 'the next window shows it', 20_000);
  assert.ok(!reply(b, id).interrupted && reply(b, id).content, show(reply(b, id)));
  await until(async () => !(await h.api('/api/chat/active')).woken.length, 'it is taken once', 5000);

  const long = start(b, 'SCRIPT:slow 400', { mode: 'bypass' }); await runs(b, long); await b.S.flushSessions();
  b.source.sleep(); await wait(1200); const c = await open(t, 'c', h);
  await until(() => reply(c, long)?.streaming, 'the new window takes the turn over', 20_000); await wait(1000);   // and saves
  b.source.forget(); b.source.wake();
  await until(() => reply(b, long).streaming && b.S.liveChatIds().includes(long), 'the first window follows it again', 20_000);
  for (const w of [b, c]) { await over(w, long); whole(reply(w, long), 400, 'each window'); }
  await wait(1500); await b.S.flushSessions(); await c.S.flushSessions();
  assert.equal((await h.api(`/api/chats/${long}/conflicts`)).versions?.length ?? 0, 0, 'the window that was cut saves nothing over the other one');
  whole((await h.api('/api/chats/' + long)).session.messages.at(-1), 400, 'on the disk');
});

test('the host starts again: a hidden chat of the agent says that its answer is lost, and an answer to the person is not one of the loop', opt, async t => {
  const h = await realHost(t), a = await open(t, 'a', h), said = new Set(), look = setInterval(() => { for (const x of a.S.getState().toasts) said.add(x.title); }, 50); t.after(() => clearInterval(look));

  // The page's own way to go on after a break (a new event stream) names the last frame in the address.
  const channel = async query => { const res = await fetch(h.base + '/api/events?chat=1' + query); let text = ''; for await (const c of res.body) { text += Buffer.from(c); const at = /event: chat-channel\nid: (\S+)/.exec(text)?.[1]; if (at) return at; } };
  const at = await channel(''); assert.equal(await channel('&resume=' + encodeURIComponent(at)), at, 'the same channel'); assert.notEqual(await channel(''), at);

  const hidden = start(a, 'SCRIPT:slow 4000', { mode: 'bypass' }); await runs(a, hidden);
  const loop = start(a, '/loop 1m SCRIPT:slow 4000, stop after 2 answers', { mode: 'bypass' }); await runs(a, loop);
  said.clear(); await h.stop(); a.source.sleep(); await h.start(); a.source.wake();
  await over(a, loop); await until(() => a.S.getState().connection === 'live', 'the page is back', LONG); await wait(500);
  a.S.selectRemoteModel(h.model); await a.S.sendMessage('SCRIPT:echo my own question', { target: loop });
  assert.equal(reply(a, loop).content, 'my own question'); assert.equal(a.chat(loop).loop.state, 'running'); assert.equal(a.chat(loop).loop.lastText?.includes('my own question') ?? false, false);
  await until(() => a.chat(loop).loop.nextAt > Date.now(), 'the loop has judged its run', 45_000);
  assert.equal(a.chat(loop).loop.answers, 0, 'the lost answer does not count, and the one to the person is not the loop\'s'); assert.ok(!a.chat(loop).loop.lastText?.includes('my own question'));
  a.S.stopLoop(loop);
  assert.ok(reply(a, hidden).interrupted, show(reply(a, hidden)));
  await until(() => said.has('Generation failed'), 'a word for the person', 15_000);
});
