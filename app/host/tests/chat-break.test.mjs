// The event stream of a page breaks while its chats run; the host and the turns are fine. Real page modules, real host, real Harness, scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { askedFor, skip, until, wait } from './helpers/goals-rig.mjs';
import { openWindow, realHost } from './helpers/goals-page.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open
const timer = globalThis.setTimeout;
globalThis.setTimeout = (fn, ms, ...a) => timer(fn, ms === 60_000 ? 2000 : ms === 500 ? 40 : ms, ...a);   // the minute of a loop, and its wait for a cut answer: 60 looks, also when the answer takes longer than that
const LONG = 90_000;

const reply = (w, id) => w.chat(id)?.messages.filter(m => m.role === 'assistant' && !m.local).at(-1);
const show = m => JSON.stringify({ chars: m?.content.length, streaming: m?.streaming, interrupted: m?.interrupted, stopped: m?.stopped, error: m?.error });
const whole = (text, n) => assert.deepEqual([...text.matchAll(/\bw(\d+)/g)].map(m => Number(m[1])), Array.from({ length: n }, (_, i) => i));

test('the event stream breaks while chats run', { skip, timeout: 215_000 }, async t => {
  const h = await realHost(t), real = globalThis.fetch, ways = [];
  globalThis.fetch = async (url, init) => { const r = await real(url, init); if (/\/api\/chat\/(stream|attach)$/.test(String(url))) ways.push(String(url).split('/').at(-1) + ' ' + r.headers.get('content-type')?.split(';')[0]); return r; };
  t.after(() => { globalThis.fetch = real; });
  const a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model);
  const said = new Set(), look = setInterval(() => { for (const x of a.S.getState().toasts) said.add(x.title); }, 100);   // a toast goes away by itself
  t.after(() => clearInterval(look));
  const start = (text, preferences) => { const id = a.S.newSession().id; a.S.setChatPreferences(id, preferences); void a.S.sendMessage(text, { target: id }); return id; };
  const runs = id => until(() => reply(a, id)?.content.length > 20, 'the answer begins', LONG);
  const ends = id => until(() => { const m = reply(a, id); return m && !m.streaming && m.durationMs !== undefined; }, 'the answer ends', LONG).catch(e => { throw Error(e.message + ' ' + show(reply(a, id))); });
  /** A loop that is to run once, and a plain chat that nobody looks at. */
  const both = async words => {
    const plain = start('SCRIPT:slow ' + words, { agent: false }); await runs(plain);
    const loop = start('/loop 1m SCRIPT:slow ' + words + ', stop after 1 answers', { mode: 'bypass' }); await runs(loop);
    await wait(150); said.clear();
    return { plain, loop };
  };
  const once = async ({ loop }, words) => {
    await until(() => a.chat(loop).loop?.state === 'ended', 'the loop ends', LONG); await wait(3000);
    assert.equal(askedFor(h.worker, 'SCRIPT:slow ' + words), 1, 'the loop sends its message once');
    assert.equal(a.chat(loop).messages.filter(m => m.role === 'user').length, 1); whole(reply(a, loop).content, words);
    assert.equal(a.chat(loop).loop.answers, 1);
  };

  await t.test('a moment: every answer goes on, also one that is asked for meanwhile', async () => {
    const r = await both(150); ways.length = 0;
    a.source.sleep();
    const late = start('SCRIPT:slow 5', { mode: 'bypass' });
    await wait(300); a.source.wake();
    await ends(r.plain); whole(reply(a, r.plain).content, 150);
    await ends(late); whole(reply(a, late).content, 5);
    await once(r, 150);
    assert.deepEqual([...said], []);
    assert.deepEqual(ways, ['stream application/json'], 'on the channel, and nothing had to be taken over');
  });

  await t.test('Stop while the stream is away reaches the host and the model', async () => {
    const agent = start('SCRIPT:slow 4000', { mode: 'bypass' }); await runs(agent);
    const plain = start('SCRIPT:slow 4000', { agent: false }); await runs(plain);
    const cut = h.worker.aborted;
    a.source.sleep(); await wait(200);
    assert.ok(reply(a, agent).streaming && reply(a, plain).streaming, 'the page shows that they still work');
    a.S.stopSession(agent); a.S.stopSession(plain);
    await until(async () => !(await h.api('/api/chat/active')).turns.length && h.worker.aborted >= cut + 2, 'both stopped', 15_000);
    a.source.wake();
    for (const id of [agent, plain]) { await until(() => !reply(a, id).streaming, 'the page shows it', 15_000); assert.equal(reply(a, id).stopped, true, show(reply(a, id))); }
  });

  await t.test('too long for the host: an agent goes on in the page all the same, a plain chat says that its answer was cut', async () => {
    const r = await both(390);
    a.source.sleep(); a.source.forget(); await wait(300); a.source.wake();
    await once(r, 390);
    assert.ok(reply(a, r.plain).interrupted, show(reply(a, r.plain)));
    assert.deepEqual([...said], ['Generation failed'], 'only for the plain chat');
  });
});
