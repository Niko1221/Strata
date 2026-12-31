// Five running chats must leave Stop, an approval and a reload working. Real page modules, real host, real Harness, scripted model.
// A browser opens six connections to one host. The pool below does the same to fetch, and the event stream of goals-page.mjs uses fetch too.
import test from 'node:test';
import assert from 'node:assert/strict';
import { skip, until, wait } from './helpers/goals-rig.mjs';
import { openWindow, realHost } from './helpers/goals-page.mjs';
const opt = { skip, timeout: 205_000 };
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

function sixConnections(t, base) {
  const real = globalThis.fetch, waiting = [];
  let free = 6;
  const pool = { used: () => 6 - free, blocked: () => waiting.length };
  const give = () => { const next = waiting.shift(); if (next) next(); else free++; };
  const take = signal => new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    if (free) { free--; resolve(); return; }
    waiting.push(resolve);
    signal?.addEventListener('abort', () => { const i = waiting.indexOf(resolve); if (i >= 0) { waiting.splice(i, 1); reject(signal.reason); } }, { once: true });
  });
  globalThis.fetch = async (url, init = {}) => {
    if (!String(url).startsWith(base)) return real(url, init);
    await take(init.signal);
    let held = true;
    const done = () => { if (held) { held = false; give(); } };
    try {
      const res = await real(url, init);
      if (!res.body) { done(); return res; }
      init.signal?.addEventListener('abort', done, { once: true });
      const reader = res.body.getReader();   // an answer that nobody reads to its end keeps its connection, as in a browser
      return new Response(new ReadableStream({
        async pull(c) { try { const { done: end, value } = await reader.read(); if (end) { done(); c.close(); } else c.enqueue(value); } catch (e) { done(); c.error(e); } },
        cancel(why) { done(); return reader.cancel(why); },
      }), { status: res.status, headers: res.headers });
    } catch (e) { done(); throw e; }
  };
  t.after(() => { globalThis.fetch = real; });
  return pool;
}

const reply = (w, id) => w.chat(id)?.messages.at(-1);
const numbers = text => [...text.matchAll(/\bw(\d+)/g)].map(m => Number(m[1]));
async function stops(t, w, id, name) {
  const at = Date.now();
  w.S.stopSession(id);
  await until(() => !reply(w, id).streaming, name + ' is answered', 12_000);
  t.diagnostic(`${name}: ${Date.now() - at} ms`);
  assert.equal(reply(w, id).stopped, true, name);
  assert.ok(!reply(w, id).error && !reply(w, id).interrupted, name + ': ' + reply(w, id).error);
}

test('five chats run: Stop, an approval, a lost event stream and a reload work', opt, async t => {
  const h = await realHost(t), pool = sixConnections(t, h.base), pooled = globalThis.fetch, taken = [], every = globalThis.setInterval, clocks = [];
  globalThis.setInterval = (...x) => { const id = every(...x); clocks.push(id); return id; };
  const a = await openWindow('a', h.base);
  globalThis.setInterval = every;
  const begin = (w, text, mode) => { w.S.selectRemoteModel(h.model); const id = w.S.newSession().id; w.S.setChatPreferences(id, { mode }); void w.S.sendMessage(text, { target: id }); return id; };
  const ids = [];
  for (let i = 0; i < 5; i++) { const id = begin(a, 'SCRIPT:slow 4000', 'bypass'); ids.push(id); await until(() => reply(a, id)?.content.length > 20, 'chat ' + (i + 1) + ' answers', 60_000); }
  t.diagnostic(`five chats run on ${pool.used()} connection(s), ${pool.blocked()} request(s) wait`);
  await stops(t, a, ids[0], 'Stop with five running chats');

  // A sixth chat asks for permission while the others run.
  const asks = begin(a, 'SCRIPT:tool asked.txt yes', 'manual');
  const card = () => reply(a, asks)?.tools?.find(x => x.state === 'proposed');
  await until(card, 'the approval card', 60_000);
  const more = begin(a, 'SCRIPT:slow 4000', 'bypass'); await until(() => reply(a, more)?.content.length > 20, 'the fifth answer', 60_000); ids[0] = more;
  assert.equal(await a.S.answerChatTool(asks, reply(a, asks).id, card().id, true), true);
  await until(() => !reply(a, asks).streaming, 'the approved chat ends', 30_000);
  assert.ok(!reply(a, asks).error, reply(a, asks).error);

  // The event stream breaks: every answer goes on after its last word, without a warning for each hidden chat. The start data that the page reads
  // again then must not open another event stream, which would cut them.
  globalThis.fetch = (url, init) => { if (String(url).endsWith('/api/chat/attach')) taken.push(url); return pooled(url, init); };
  const toasts = a.S.getState().toasts.length, before = reply(a, ids[1]).content.length;
  a.source.sleep(); await wait(300); a.source.wake();
  await until(() => ids.every(id => reply(a, id).streaming), 'all five run in the page', 30_000);
  await until(() => reply(a, ids[1]).content.length > before + 200, 'the text goes on', 20_000);
  for (const id of ids) { const said = numbers(reply(a, id).content); said.forEach((n, i) => { if (i) assert.equal(n, said[i - 1] + 1, 'no lost and no doubled text'); }); }
  assert.deepEqual(a.S.getState().toasts.slice(toasts).map(x => x.title), []);
  await until(() => a.S.getState().connection === 'live', 'the page read its start data', 30_000); await wait(1000);
  assert.equal(taken.length, 0, 'no answer was cut');
  await stops(t, a, ids[1], 'Stop after the event stream came back');

  // A reload: the old page is gone, the new one takes the turns over on its own channel.
  await a.S.flushSessions(); for (const id of clocks) clearInterval(id); a.source.close();   // also its clock, or it would connect again
  const b = await openWindow('b', h.base);
  const rest = [ids[0], ids[2], ids[3], ids[4]];
  await until(() => rest.every(id => reply(b, id)?.streaming), 'the new page shows the running chats', 30_000);
  const size = reply(b, ids[2]).content.length; await until(() => reply(b, ids[2]).content.length > size + 50, 'the text goes on after a reload', 20_000);
  await until(() => pool.used() <= 2, `four chats taken over hold no connections of their own, ${pool.used()} are held`, 15_000);
  for (const id of rest) await stops(t, b, id, 'Stop after a reload');
  // The old page is gone without a word. Were it still the owner of the chats, the new page would only look on and save nothing.
  await until(async () => (await h.api('/api/chats/' + ids[2])).session?.messages.at(-1).stopped === true, 'the new page saves what it took over', 15_000);
  assert.ok(pool.used() <= 3, `${pool.used()} connections are held`);
});
