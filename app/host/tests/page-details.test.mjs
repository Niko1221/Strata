/**
 * Small things of the page that are easily lost when its code is tidied: the real page modules over one real chat library, with a scripted host.
 *  - after a crash only the side panel of the chat that was open stays closed; the next chat opens its own;
 *  - a message that waited is added once, also when the host tells it twice;
 *  - the mark of Stop is saved at once, not with the next write;
 *  - an old error goes away while a model loads;
 *  - "Your original files are back" is said after the host was asked for just that;
 *  - the example of Time-skip opens its panel;
 *  - a price per kWh of 1000 or more is none;
 *  - the blob of a preview is let go when its tab gets another file or closes, once;
 *  - ArrowUp in the command menu goes up, and round to the last one;
 *  - the line under the box names what waits while a reply runs.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mount, problems } from './helpers/small-react.mjs';
import { done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';

const BOOT = { '/api/setup': {}, '/api/models': { variants: [], loaded: 'm' }, '/api/engine': {}, '/api/workspaces': { workspaces: [] } }, at = '2026-12-26T10:00:00.000Z';
const get = path => BOOT[path] ?? null;
const chat = (id, more = {}) => ({ id, title: id, createdAt: at, updatedAt: at, workspace: 'C:/w', tokensIn: 0, tokensOut: 0,
  messages: [{ id: id + 'u', role: 'user', content: 'q', at }, { id: id + 'a', role: 'assistant', content: 'a', at, artifacts: [{ id: 'art1', kind: 'code', title: 'a.js', content: 'x', at: 1 }] }], ...more });
const troubles = () => [...new Set(problems)].join(' | ');
/** A window on these saved chats. */
async function windowOn(t, chats, host = {}) {
  const p = await profile(t, Object.assign(host, { get: host.get ?? get })); for (const c of chats) await p.store.save(c.id, JSON.stringify(c));
  const w = await p.open(); await w.bootstrap(); location.hash = ''; return { ...p, w };
}
async function draw(t, w) { const screen = mount(w.ChatScreen); t.after(() => screen.close()); await until(() => screen.find('Composer')[0], 'it is drawn: ' + troubles()); return screen; }
const show = async (w, id) => { w.selectSession(id); await until(() => w.getState().activeSession === id && !w.getState().openingChat && !w.chat(id).summary, 'the chat ' + id + ': ' + troubles()); };
const box = (screen, w) => screen.find('textarea').find(n => n.props['aria-label'] === w.tr('Message Strata'));

for (const [name, search, first, panels] of [['an ordinary start', '', 'art1', ['art1', 'art1', 'art1']], ['a crash, the chat had no panel', '?recovery=1', undefined, [null, 'art1', null]], ['a crash, the chat had a panel', '?recovery=1', 'art1', [null, 'art1', 'art1']]])
  test(`the side panels after ${name}`, async t => {
    t.after(() => { location.search = ''; });
    const { w } = await windowOn(t, [chat('A', { previewOpen: first }), chat('B', { previewOpen: 'art1' })]);
    location.search = search; w.startRecovery(); await show(w, 'A'); const screen = await draw(t, w), seen = [];
    for (const id of ['A', 'B', 'A']) { await show(w, id); await until(() => screen.find('ChatToolbar')[0]?.props.session?.id === id, 'it is drawn: ' + troubles()); await wait(20); seen.push(screen.find('ChatToolbar')[0].props.selected); }
    assert.deepEqual(seen, panels);
  });

test('a message that waited is added once, also when the host tells it twice', async t => {
  const message = { id: 'q1', text: 'and the roof' }, say = { type: 'queued-message', state: 'delivered', message, queue: [] };
  const { w } = await windowOn(t, [], { stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'one' }); frame(say); frame({ type: 'delta', text: 'two' }); frame(say); frame({ type: 'delta', text: ' three' }); frame(done); } });
  const { id } = w.newSession(); await w.sendMessage('go'); assert.deepEqual(w.rows(id), ['go', 'one', 'and the roof', 'two three']);
});

test('the mark of Stop is in the file at once: the app may be closed now', async t => {
  let end; const { w, store } = await windowOn(t, [], { post: () => new Promise(() => {}), stream: async (_, body, frame) => { frame({ ...start, requestId: body.requestId }); frame({ type: 'delta', text: 'one' }); await new Promise(r => { end = r; }); frame({ ...done, requestId: body.requestId, cancelled: true }); } });
  const { id } = w.newSession(), run = w.sendMessage('go'); await until(() => w.rows(id).at(-1) === 'one', 'it answers'); await w.flushSessions();
  w.stopSession(id); await wait(300); const saved = JSON.parse(await store.read(id)).session.messages.at(-1); end(); await run;
  assert.equal(saved.stopAsked, true);
});

test('an old error goes away while a model loads', async t => {
  let answer = Promise.reject(new Error('Out of memory')); answer.catch(() => {});
  const host = { get: path => path === '/api/serving' ? { requests: [], stats: { running: 0, waiting: 0 } } : get(path), post: () => answer }, { w } = await windowOn(t, [], host);
  host.status('live'); await w.refreshServing(); assert.equal(await w.loadVariant('m1'), false); assert.equal(w.getState().actionError.message, 'Out of memory');
  let go; answer = new Promise(r => { go = r; }); const load = w.loadVariant('m1');
  assert.deepEqual([w.getState().actionError, w.getState().busy['load:m1']], [null, true]);
  go({ mode: 'real', loaded: 'm1', variants: [{ id: 'm1', state: 'loaded' }] }); assert.equal(await load, true); assert.equal(w.getState().busy['load:m1'], false);
});

test('Keep of a Time-skip run: the host is asked for what the page then says', async t => {
  const asked = [], run = { id: 'ts1', prompt: 'p', startedAt: 1, completedAt: 2, job: { id: 'job1', phase: 'completed', applyAttempt: 3, files: [{ path: 'a.md', status: 'changed' }] } };
  const { w } = await windowOn(t, [chat('A', { timeSkips: [run] })], { post: async (path, body) => { asked.push([path, body]); return {}; } });
  await show(w, 'A'); asked.length = 0;
  await w.keepTimeSkip('A', 'ts1', 'updated'); assert.equal(w.said().at(-1), 'The update is now in your files');
  await w.keepTimeSkip('A', 'ts1', 'original'); assert.equal(w.said().at(-1), 'Your original files are back');
  assert.deepEqual(asked, [['/api/timeskip/apply', { id: 'job1', attempt: 3 }], ['/api/timeskip/apply', { id: 'job1', restore: true }]]);
});

test('the example of Time-skip opens its panel', async t => {
  const host = { get }, { open } = await profile(t, host), w = await open(); await w.bootstrap(); const { id } = w.newSession(); host.status('offline');
  await w.sendMessage('/time-skip Make a plan'); const [run] = w.chat(id).timeSkips; assert.ok(!run.job, 'the example');
  assert.equal(w.chat(id).previewOpen, 'time-skip:' + run.id); assert.equal(w.rows(id)[0], '/time-skip Make a plan');
});

test('a price per kWh is over 0 and under 1000, else there is none', async t => {
  const { w } = await windowOn(t, []);
  for (const [typed, kept] of [[0.31234, 0.3123], [999.5, 999.5], [1000, 0], [1e9, 0], [-1, 0], [NaN, 0]]) { w.setElectricity(typed, 'eur'); assert.deepEqual([w.getState().electricityPrice, w.getState().electricityCurrency], [kept, 'EUR'], String(typed)); }
});

test('the blob of a preview is let go when its tab gets another file or closes, once', async t => {
  const gone = [], { revokeObjectURL } = URL; URL.revokeObjectURL = url => { gone.push(url); }; t.after(() => { URL.revokeObjectURL = revokeObjectURL; });
  const { w } = await windowOn(t, [chat('A'), chat('B')]); await show(w, 'A'); const screen = await draw(t, w), item = url => ({ id: 'p1', kind: 'image', title: 'a.png', url });
  const open = url => { screen.find('Composer')[0].props.onPreview(item(url)); return screen.find('ChatToolbar')[0].props; };
  assert.equal(open('blob:1').selected, 'p1'); assert.deepEqual(gone, []); open('blob:1'); assert.deepEqual(gone, [], 'the same file');
  open('blob:2').onCloseTab('p1'); assert.deepEqual(gone, ['blob:1', 'blob:2']);
  open('blob:3'); await show(w, 'B'); screen.settle(); assert.deepEqual(gone, ['blob:1', 'blob:2', 'blob:3'], 'the rest goes with the chat');
});

test('the arrows in the command menu: up goes up, and round at both ends', async t => {
  const { w } = await windowOn(t, [chat('A')]); await show(w, 'A'); const screen = await draw(t, w);
  box(screen, w).props.onChange({ target: { value: '/' } });
  const press = key => { box(screen, w).props.onKeyDown({ key, timeStamp: 1e6, nativeEvent: {}, preventDefault() {}, stopPropagation() {} }); return Number(box(screen, w).props['aria-activedescendant'].replace('chat-command-', '')); };
  const last = press('ArrowUp'); assert.ok(last > 2, 'the last one: ' + last);
  assert.deepEqual(['ArrowUp', 'ArrowDown', 'ArrowDown', 'ArrowDown', 'ArrowUp'].map(press), [last - 1, last, 0, 1, 0]);
});

test('the line under the box names what waits while a reply runs', async t => {
  let end; const { w } = await windowOn(t, [], { stream: async (_, body, frame) => { frame({ ...start, requestId: body.requestId }); await new Promise(r => { end = r; }); frame({ ...done, requestId: body.requestId }); } });
  const request = result => { const r = { result }; setTimeout(() => (r.onsuccess ?? r.oncomplete)?.(), 0); return r; };   // the picture store of the browser
  globalThis.indexedDB = { open: () => request({ close() {}, transaction: () => Object.assign(request(), { objectStore: () => ({ put() {}, delete() {} }) }) }) }; t.after(() => { delete globalThis.indexedDB; });
  const { id } = w.newSession(), screen = await draw(t, w), run = w.sendMessage('go'); await until(() => end, 'it answers');
  const line = () => screen.find('p').find(n => n.props.className?.includes('composer__busy-hint'))?.props.children;
  assert.equal(line(), undefined); box(screen, w).props.onChange({ target: { value: 'next' } }); assert.equal(line(), 'Your draft stays here until you send it after this reply.');
  await w.addDraftFiles(id, [new File(['x'], 'a.txt', { type: 'text/plain' })], { ok: true }); assert.equal(line(), 'Wait for this reply before sending documents.');
  await w.attachChatPhoto(new File(['x'], 'a.png', { type: 'image/png' }), id); assert.equal(line(), 'Wait for this reply before sending pictures.');
  end(); await run; assert.equal(line(), undefined);
});
