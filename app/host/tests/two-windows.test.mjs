/**
 * Two windows on the same chats: real page modules (each window its own copy) over one real chat library, with a scripted host (helpers/two-windows-rig.mjs).
 *  - a chat that was read while its save was on the way counts as saved (N21);
 *  - a preview the page opens by itself writes nothing into the chat, a click does (N74);
 *  - /loop, /loop stop and a second loop, while the loop runs in the other window (N76); the board of that other window (N105);
 *  - the model stays when the open chat goes to Trash (N77);
 *  - one window: Stop and /loop stop while a loop answers, and "Continue in a new chat" on the board after a restart.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mount, problems } from './helpers/small-react.mjs';
import { answer, done, noop, profile, start, until, wait } from './helpers/two-windows-rig.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

for (const incremental of [true, false]) test(`a chat marked as read while its save is on the way counts as saved (${incremental ? 'chat library' : 'chat files'})`, async t => {
  const page = await (await profile(t)).open();
  const puts = []; let release;
  const writer = page.createSessionWriter({ transport: { incremental: () => incremental, async put(id, text) { puts.push(text); await new Promise(r => { release = r; }); return { rev: puts.length, conflict: false }; } } });
  const chat = { id: 's_1', title: 'Pagoda', createdAt: '2026-12-01', updatedAt: '2026-12-25T10:00:00Z', messages: [{ id: 'm1', role: 'user', content: 'hello' }], tokensIn: 0, tokensOut: 0 };
  writer.schedule([chat]);
  const saved = writer.flush(); await until(() => release, 'the save');
  const read = writer.markRead(chat, '2026-12-25T11:00:00Z');
  assert.notEqual(read, chat);
  assert.equal(writer.dirty(read), true, 'the text is not on the host yet');
  release(); await saved;
  assert.equal(writer.dirty(read), false, 'only the mark is new');
  assert.equal(writer.dirty(writer.markRead({ ...read, title: 'Other' }, '2026-12-25T11:00:00Z')), true, 'a real change is still unsaved');
  if (incremental) { writer.schedule([read]); await writer.flush(); assert.equal(puts.length, 1, 'a mark alone is not saved again'); }
  const early = writer.markRead({ ...chat, id: 's_2' }, '2026-12-25T11:00:00Z');
  release = null; writer.schedule([read, early]);
  const second = writer.flush(); await until(() => release, 'the second save'); release(); await second;
  assert.equal(writer.dirty(early), false, 'marked as read before its first save');
});

test('an answer that was read in both windows can be followed from either one, and the chat can go to Trash', async t => {
  const { open } = await profile(t, { stream: answer('fine') }), a = await open();
  const { id } = a.newSession(); await a.flushSessions();
  const b = await open(); b.selectSession(id); await until(() => b.getState().activeSession === id, 'open');
  // Every window marks the open chat as read while the save of the answer is on the way (Chat.tsx).
  const files = globalThis.fetch;
  globalThis.fetch = (url, init) => { if (init?.method === 'PUT') for (const w of [a, b]) if (w.chat(id)?.messages.at(-1)?.role === 'assistant' && !w.chat(id).messages.at(-1).streaming) w.markRead(id); return files(url, init); };
  for (const [w, other] of [[a, b], [b, a], [a, b]]) {
    const n = w.rows(id).length;
    await w.sendMessage('go on'); await w.flushSessions();
    assert.equal(w.rows(id).length, n + 2, w.said().join());
    await until(() => other.rows(id).length === n + 2, 'the other window has the answer');
  }
  globalThis.fetch = files;
  assert.equal(await a.changeTrash(id), true, JSON.stringify(a.getState().toasts));
});

test('a page the answer holds is opened by itself in every window, and only a click is written into the chat', async t => {
  const html = '```html\n<!doctype html>\n<html><head><title>Pagoda</title></head><body><h1>Pagoda</h1><p>Seven floors.</p></body></html>\n```';
  const { store } = await profile(t, { stream: async (...x) => { const [, , frame] = x; frame(start); frame({ type: 'delta', text: html }); await wait(30); frame(done); } }).then(async p => ({ store: await p.open() }));
  const { id } = store.newSession(), screen = mount(store.ChatScreen); t.after(() => screen.close());
  screen.settle();
  const turn = store.sendMessage('make a page'), timer = setInterval(screen.settle, 5); await turn; await wait(30); clearInterval(timer);
  await store.flushSessions();
  const panel = () => screen.find('Composer')[0];
  assert.ok(panel(), 'the chat screen is drawn: ' + problems.slice(0, 3).join(' | '));
  assert.equal(store.chat(id).messages.at(-1).content, html);
  assert.equal(store.chat(id).previewOpen, undefined); assert.equal(store.chat(id).closedPreviews, undefined);
  store.applyBrowserViewEvent({ sessionId: id, active: true, steps: [{ id: 'step_1', at: 1, kind: 'open', label: 'Open' }] });
  assert.equal(screen.find('LiveBrowserPanel').length, 1, 'the browser tab opens by itself');
  assert.equal(store.chat(id).previewOpen, undefined); assert.equal(store.chat(id).closedPreviews, undefined);
  const item = { id: 'file:pagoda.html', kind: 'website', title: 'pagoda.html', content: '<h1>Pagoda</h1>' };
  panel().props.onPreview(item);
  assert.equal(store.chat(id).previewOpen, item.id);
});

test('a loop of the other window: /loop and /loop stop say where it runs, a second one is refused, the board shows it running', async t => {
  let sent = 0;
  const { open } = await profile(t, { stream: async (...x) => { sent++; return answer('nothing new')(...x); }, get: path => path === '/api/tasks' ? { tasks: [] } : path === '/api/agent/pending' ? { chats: [] } : null });
  const a = await open(), { id } = a.newSession();
  await a.sendMessage('/loop 10m check the build'); await a.flushSessions();
  t.after(() => a.stopLoop(id));
  const b = await open(); b.selectSession(id); await until(() => b.getState().activeSession === id, 'open');
  const rows = b.rows(id).length, off = b.boardSource.subscribe(noop); t.after(off);
  const board = w => { const s = w.getState(); return w.boardCards({ tasks: [], sessions: s.sessions, liveChats: w.liveChatIds(), loopChats: w.loopChatIds(), pending: [], lockedLoops: b.boardSource.getSnapshot().lockedLoops, activeSession: null, now: Date.now() }).columns; };
  await until(() => b.boardSource.getSnapshot().lockedLoops.length, 'the board asked for the loops');
  assert.deepEqual([board(b).running.map(c => [c.source, c.elsewhere, c.primary]), board(b).done.length], [[['loop', true, 'open-chat']], 0]);
  assert.deepEqual(board(a).running.map(c => [c.elsewhere, c.primary]), [[undefined, 'stop-loop']], 'its own window can stop it');
  const screen = mount(b.TaskBoard, { query: '', canRun: true, pending: new Set() }); t.after(() => screen.close());
  assert.ok(screen.find('span').some(n => /^Running in another window · /.test(n.props.children)), problems.slice(-3).join(' | '));
  assert.ok(!screen.find('Btn').some(n => n.props.icon === 'stop'), 'no Stop button that does nothing');
  for (const line of ['/loop', '/loop stop', '/loop 10m something else']) {
    for (const x of b.getState().toasts) b.dismissToast(x.id);
    await b.sendMessage(line); await wait(20);
    const said = b.getState().toasts.at(-1); assert.deepEqual([said?.title, said?.body], ['The loop of this chat runs in another window', 'Open this chat in that window and type /loop stop there.'], line);
    assert.equal(b.loopIsRunning(id), false, line);
  }
  assert.deepEqual([b.rows(id).length, sent, a.loopIsRunning(id)], [rows, 1, true], 'nothing was written or sent, the loop goes on');
  a.stopLoop(id); await a.flushSessions(); await until(() => b.chat(id).loop.state === 'ended', 'B knows the end');
  await b.sendMessage('/loop stop');
  assert.match(b.rows(id).at(-1), /No loop is running in this chat/);
});

test('a loop makes its next runs although a second window was opened during its answer, and although another chat is open', async t => {
  const real = globalThis.setTimeout; let turn = null, sent = 0, id;
  globalThis.setTimeout = (fn, ms, ...x) => real(fn, ms > 500_000 && ms <= 600_000 ? 20 : ms, ...x);   // the pause between two runs
  const { open } = await profile(t, {
    get: path => path === '/api/chat/active' ? { turns: turn ? [{ chatId: id, requestId: turn.requestId, attached: true }] : [], woken: [] } : null,
    stream: async (path, { requestId }, frame) => {
      const attached = path === '/api/chat/attach';
      if (!attached) { turn = { requestId, ...Promise.withResolvers() }; if (++sent > 2) turn.resolve(); }
      frame({ ...start, requestId, ...(attached ? { resumed: true, follower: true } : {}) });
      const mine = turn; await mine.promise; if (!attached) turn = null;
      frame({ type: 'delta', text: 'nothing new' }); frame({ ...done, requestId });
    },
  });
  const a = await open(); ({ id } = a.newSession()); t.after(() => { a.stopLoop(id); turn?.resolve(); globalThis.setTimeout = real; });
  const loop = a.sendMessage('/loop 10m check the build'); await until(() => turn, 'the first run'); await a.flushSessions();
  const b = await open(); await b.flushSessions(); await wait(50);
  assert.equal(b.chat(id).loop.state, 'running', 'the new window does not end it');
  const other = a.newSession().id;
  turn.resolve(); await loop; await until(() => sent === 2, 'the next run');
  assert.equal(a.getState().activeSession, other);
  turn.resolve(); await until(() => sent >= 4, 'the runs after it');
  assert.equal(a.loopIsRunning(id), true);
});

test('Enter is pressed twice, and the host answers the second look only when the reply is over: the message goes out once', async t => {
  const looks = [], sent = []; let id;
  const { open } = await profile(t, { get: async path => { if (path !== '/api/chat/active' || !id) return null; const look = Promise.withResolvers(); looks.push(look); await look.promise; return { turns: [], woken: [] }; },
    stream: async (path, body, frame) => { sent.push(body.message); await answer('fine')(path, body, frame); } });
  const page = await open(), chat = page.newSession().id; await page.flushSessions(); id = chat; Object.assign(page.getState(), { connection: 'live', library: { mode: 'real', variants: [], loaded: 'm' } });
  const [one, two] = [page.sendMessage('hello'), page.sendMessage('hello')]; await until(() => looks.length, 'the host is asked'); looks[0].resolve(); await one; assert.equal(page.rows(chat).at(-1), 'fine');
  for (const look of looks) look.resolve(); await two; assert.deepEqual(sent, ['hello']);
});

test('the model stays when the open chat goes to Trash, here or in the other window', async t => {
  const model = { connectionId: 'c1', modelId: 'm1' };
  const { open } = await profile(t, { post: async path => path === '/api/model-providers' ? { catalog: [], connections: [{ id: 'c1', models: [{ id: 'm1' }] }] } : {} });
  const a = await open(); await a.saveModelConnection({}); a.selectRemoteModel(model);
  for (const move of [id => a.changeTrash(id), async id => { await a.applyChatChange(id, null, true); }]) {
    const { id } = a.newSession(); await a.flushSessions();
    await move(id);
    assert.equal(a.getState().activeSession, null, JSON.stringify(a.getState().toasts));
    assert.deepEqual(a.getState().remoteModel, model);
    assert.deepEqual(a.newSession().preferences.remoteModel, model);
  }
  const other = a.newSession().id, mine = a.newSession().id; a.selectRemoteModel(null);
  a.selectSession(other); assert.deepEqual(a.getState().remoteModel, model);
  a.selectSession(mine); assert.equal(a.getState().remoteModel, null, 'every chat keeps its own');
});

test('the board of the other window: a loop that starts is running at once, and an answer of it can be stopped from there', async t => {
  let finish, looked, stops = 0;   // the answer of A, and what B sees of it
  const { open } = await profile(t, {
    get: path => path === '/api/tasks' ? { tasks: [] } : path === '/api/agent/pending' ? { chats: [] } : null,
    post: async path => { if (path === '/api/chat/stop') { if (++stops === 2) finish.resolve(); looked.resolve(); return { stopped: true }; } return {}; },
    stream: async (path, body, frame) => {
      const { requestId } = body, attached = path === '/api/chat/attach';
      const end = Promise.withResolvers(); if (attached) looked = end; else finish = end;
      frame({ ...start, requestId, ...(attached ? { resumed: true, follower: true } : {}) });
      await end.promise; frame({ ...done, requestId, cancelled: true });
    },
  });
  const a = await open(), { id } = a.newSession(); await a.flushSessions(); t.after(() => a.stopLoop(id));
  const b = await open(); b.selectSession(id);
  const screen = mount(b.TaskBoard, { query: '', canRun: true, pending: new Set() }); t.after(() => { screen.close(); finish?.resolve(); looked?.resolve(); });
  const lines = () => screen.find('span').map(n => n.props.children).filter(x => typeof x === 'string');
  await wait(100); screen.settle();
  const loop = a.sendMessage('/loop 10m check the build'); await until(() => a.liveChatIds().length, 'the first round'); await a.flushSessions();
  await until(() => b.chat(id).loop?.state === 'running', 'B knows the loop'); const known = Date.now();
  await until(() => lines().some(x => /^Running in another window/.test(x)), 'the board says it runs: ' + lines().join(' | '));
  assert.ok(Date.now() - known < 2000, 'and does not wait for the next look, which comes every 4 s');
  assert.equal(screen.find('Btn').filter(n => n.props.icon === 'stop').length, 0, 'only its own window can stop the loop');
  // The first Stop comes too late for its answer: the loop goes on, and the next answer has its button again.
  for (const _ of [1, 2]) {
    const following = b.sendMessage('', { reattach: id, requestId: a.chat(id).messages.at(-1).requestId, liveRequest: true, follower: true });
    await until(() => screen.find('Btn').some(n => n.props.icon === 'stop'), 'the answer can be stopped');
    const stop = screen.find('Btn').find(n => n.props.icon === 'stop'); assert.deepEqual([stop.props.children, stop.props.disabled], ['Stop chat', false]);
    stop.props.onClick(); await following; screen.settle();
  }
  await loop;
  assert.deepEqual([stops, a.loopIsRunning(id), a.chat(id).loop.endedWhy], [2, false, 'stopped']);
});

/** A window whose loop is in the middle of its first answer; Stop of the page ends that answer as the host does. */
async function looping(t) {
  let end; const sent = []; location.hash = '';
  const { open } = await profile(t, {
    post: async path => { if (path === '/api/chat/stop') { end.resolve(true); return { stopped: true }; } return {}; },
    stream: async (_, body, frame) => { sent.push(body.message); end = Promise.withResolvers(); const { requestId } = body; frame({ ...start, requestId }); frame({ type: 'delta', text: 'Looking' }); frame({ ...done, requestId, cancelled: await end.promise }); },
  });
  const page = await open(), { id } = page.newSession(), screen = mount(page.ChatScreen); t.after(() => { page.stopLoop(id); end?.resolve(true); screen.close(); });
  const loop = page.sendMessage('/loop 10m check the build'); await until(() => /Looking/.test(page.rows(id).at(-1)), 'the first answer');
  assert.equal(page.loopIsRunning(id), true);
  return { page, id, screen, loop, sent, finish: () => end.resolve(false) };
}

test('Stop on an answer of a loop ends the loop as well, and the chat says so', async t => {
  const { page, id, loop, sent } = await looping(t);
  page.stopStreaming(); await loop;
  assert.deepEqual([page.loopIsRunning(id), page.chat(id).loop.endedWhy, sent.length], [false, 'stopped', 1]);
  assert.equal(page.rows(id).at(-1), 'The loop is stopped.');
});

test('/loop stop typed while the loop is answering stops it at once; the answer goes on and nothing waits in the queue', async t => {
  const { page, id, screen, loop, sent, finish } = await looping(t);
  const { props } = screen.find('Composer')[0]; assert.equal(props.streaming, true, problems.join(' | '));
  props.onSubmit('/loop stop', props.composerRef.current);
  await until(() => !page.loopIsRunning(id), 'the loop ends while its answer is still coming: ' + page.said().join());
  assert.equal(page.chat(id).loop.endedWhy, 'stopped'); assert.ok(page.rows(id).includes('The loop is stopped.'));
  finish(); await loop; await wait(20);
  assert.equal(sent.length, 1, 'and it is not sent to the model as a message');
});

test('after a restart "Continue in a new chat" on the board carries the question and the error', async t => {
  const { open } = await profile(t, {
    get: path => path === '/api/tasks' ? { tasks: [] } : path === '/api/agent/pending' ? { chats: [] } : null,
    stream: async (_, { requestId }, frame) => { frame({ ...start, requestId }); frame({ type: 'error', requestId, message: 'The model server is not reachable.' }); },
  });
  const before = await open(), { id } = before.newSession();
  await before.sendMessage('Fix the build'); before.newSession(); await before.flushSessions();
  location.hash = '';
  const page = await open(), screen = mount(page.TasksScreen); t.after(() => screen.close());
  assert.equal(page.rows(id).length, 0, 'the page has only the short row of the chat');
  const [board] = screen.find('TaskBoard'); assert.ok(board, problems.join(' | '));
  await board.props.onContinueChat(id);
  const text = screen.find('pre').at(-1)?.props.children ?? '';
  assert.match(text, /What I asked\*\*\s+Fix the build/); assert.match(text, /What went wrong\*\*\s+The model server is not reachable\./);
});
