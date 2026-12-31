// The goal bar with the real store, drawn without a browser: its buttons while a run goes on, and which goal an open dialog changes.
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createChatStore, drainChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

// Enough of React to call one component again and again: its state stays, effects do not run.
const REACT = `let cells = [], at = 0;
const cell = make => (cells[at] ??= make(), cells[at++]), nothing = () => {}, jsx = (type, props) => ({ type, props: props ?? {} });
module.exports = { draw: f => { at = 0; return f(); }, jsx, jsxs: jsx, jsxDEV: jsx, Fragment: 'fragment', Suspense: 'suspense', Component: class {},
  createElement: (type, props, ...children) => jsx(type, { ...props, children }), createPortal: x => x, memo: c => c, lazy: c => c, forwardRef: c => c, createContext: v => ({ v }), useContext: c => c.v,
  useState: v => { const c = cell(() => { const c = { v: typeof v === 'function' ? v() : v }; c.set = n => { c.v = typeof n === 'function' ? n(c.v) : n; }; return c; }); return [c.v, c.set]; },
  useRef: v => cell(() => ({ current: v })), useSyncExternalStore: (_, get) => get(), useMemo: f => f(), useCallback: f => f, useId: () => 'id',
  useEffect: nothing, useLayoutEffect: nothing, useImperativeHandle: nothing };`;

globalThis.window ??= globalThis;
globalThis.localStorage = globalThis.sessionStorage = { getItem: () => null, setItem() {}, removeItem() {}, key: () => null, length: 0 };
globalThis.document = { hidden: false, addEventListener() {}, removeEventListener() {}, querySelector: () => null, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, body: {} };
globalThis.location ??= { hash: '#/chat' };
const until = async (check, what) => { for (const end = Date.now() + 15_000; Date.now() < end; await new Promise(r => setTimeout(r, 5))) { const v = check(); if (v) return v; } assert.fail('timed out waiting for ' + what); };

async function page(t) {
  const dir = mkdtempSync(join(tmpdir(), 'goal-bar-')), react = join(dir, 'react.cjs'), chatStore = createChatStore({ dir: join(dir, 'chats') }), fake = installFakeHostFetch(chatStore);
  writeFileSync(react, REACT);
  const chats = globalThis.fetch, posts = [], streams = [], answers = [], enc = new TextEncoder();
  globalThis.fetch = async (url, init = {}) => {
    const path = String(url);
    if (path.startsWith('/api/chats')) return chats(url, init);
    const body = init.body ? JSON.parse(init.body) : undefined;
    if (path === '/api/chat/stream' || path === '/api/chat/attach') {
      let control; const stream = new ReadableStream({ start(c) { control = c; } });
      streams.push({ body, send: f => control.enqueue(enc.encode(JSON.stringify(f) + '\n')), end: () => control.close() });
      return new Response(stream);
    }
    if (!path.startsWith('/api/goal/') && !path.startsWith('/api/chat/queue')) throw new TypeError('fetch failed');
    posts.push({ path, body }); return answers.shift()?.() ?? Response.json(path.startsWith('/api/goal/') ? { goal: null } : { queue: [] });
  };
  const bundle = await build({ stdin: { contents: `export * from './src/lib/store'; export { applyGoalFrame } from './src/lib/goal'; export { GoalBar, goalStatusText } from './src/components/GoalBar'; export { QueuedMessages } from './src/components/PlanCard'; export { applyQueueFrame, queueOf } from './src/lib/plan'; export { draw } from 'react';`, resolveDir: resolve(import.meta.dirname, '..'), loader: 'tsx' },
    platform: 'node', format: 'esm', bundle: true, write: false, logLevel: 'silent', loader: { '.json': 'json', '.css': 'empty' }, alias: { 'react/jsx-runtime': react, 'react-dom': react, react } });
  const S = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].text + `\n// ${dir.replaceAll('\\', '/')}`).toString('base64'));
  await S.loadChatsFromHost();
  t.after(async () => { try { await S.flushSessions(); await drainChatStore(chatStore); } catch { /* best effort */ } fake.restore(); try { rmSync(dir, { recursive: true, force: true }); } catch { /* best effort */ } });
  const chatId = S.newSession().id;
  const parts = n => n == null || typeof n !== 'object' ? [] : Array.isArray(n) ? n.flatMap(parts) : [n, ...parts(n.props.actions), ...parts(n.props.children)];
  /** The button with this name as the bar draws it now. */
  const button = name => parts(S.draw(() => S.GoalBar({ chatId }))).find(n => n.props.onClick && (n.props.title === name || n.props.children === name));
  const icon = () => parts(S.draw(() => S.GoalBar({ chatId }))).find(n => ['check', 'bolt'].includes(n.props.name))?.props.name;
  return { S, chatId, posts, streams, answers, parts, button, icon };
}
const goal = { id: 'g1', objective: 'Fix every test', phase: 'paused', round: 3, maxRounds: 256 };

test('Pause, Edit and Remove stay usable while the run that Resume began goes on', async t => {
  const { S, chatId, posts, streams, button } = await page(t);
  S.applyGoalFrame(chatId, goal);
  button('Resume the goal').props.onClick();
  const run = await until(() => streams[0], 'the stream');
  assert.equal(run.body.goalAction, 'resume');
  run.send({ type: 'start', agent: true, requestId: run.body.requestId, model: 'm' }); run.send({ type: 'goal', goal: { ...goal, phase: 'active' } });
  const pause = await until(() => button('Pause the goal'), 'the running bar');
  for (const name of ['Pause the goal', 'Edit the goal', 'Remove the goal']) assert.equal(button(name).props.disabled, false, name);
  pause.props.onClick(); await until(() => posts.length, 'the pause request');
  assert.deepEqual(posts, [{ path: '/api/goal/pause', body: { chatId, goalId: 'g1' } }]);
  run.send({ type: 'done', requestId: run.body.requestId, finishReason: 'stop' }); run.end();
  await until(() => !S.getState().streaming, 'the end of the run');
});

test('the end of an old goal has a tick only when no failed check is named, and a long goal does not push the words out of sight', async t => {
  const { S, chatId, icon } = await page(t), end = (...keys) => { const [first, fact, ...more] = keys.map(key => ({ text: key.replace('{0}', 'npm test'), key, values: ['npm test'] })), said = fact ? [first, { text: 'When the goal ended: ' + fact.text, key: 'When the goal ended: {0}', values: [fact] }, ...more] : [first]; S.applyGoalFrame(chatId, { ...goal, phase: 'complete', why: said.map(l => l.text).join(' '), said }); return icon(); }, DONE = 'The assistant says the goal is done.';
  assert.equal(end(DONE, '“{0}” ended without an error.', 'The assistant changed nothing after it.'), 'check'); assert.equal(end(DONE), 'check'); for (const red of ['“{0}” failed and was not run again.', '“{0}” ended without an error, but its output speaks of a failure.']) { assert.equal(end(DONE, red), 'bolt'); assert.equal(end(DONE, 'It emptied or deleted a test file: {0}.', red), 'bolt'); }
  const css = readFileSync(new URL('../src/styles/app.css', import.meta.url), 'utf8'); for (const rest of [' { display: flex;', ' > .goalbar__state { flex: none;']) assert.ok(css.includes(".goalbar:is([data-word], [data-phase='complete']) .goalbar__text" + rest), rest);
});

test('an open dialog names the goal it was opened for, not the one that replaced it', async t => {
  const { S, chatId, posts, button } = await page(t);
  for (const [open, confirm, path] of [['Edit the goal', 'Save goal', '/api/goal/edit'], ['Remove the goal', 'Remove goal', '/api/goal/clear']]) {
    S.applyGoalFrame(chatId, goal); button(open).props.onClick();
    S.applyGoalFrame(chatId, { ...goal, id: 'g2', objective: 'Another goal' });   // another window started a new one
    posts.length = 0; button(confirm).props.onClick(); await until(() => posts.length, path);
    assert.equal(posts[0].path, path); assert.equal(posts[0].body.goalId, 'g1'); assert.equal(posts[0].body.was, path.endsWith('edit') ? goal.objective : undefined, 'the words that the dialog began with');
  }
});

test('a goal of the engine: the bar draws what the host says, a check mark only for "reached", and no button that does nothing', async t => {
  const { S, chatId, posts, button, icon } = await page(t), names = ['Pause the goal', 'Resume the goal', 'Edit the goal', 'Remove the goal'], shown = () => names.filter(button).map(n => n.split(' ')[0]);
  const draw = (word, phase, can, why) => { S.applyGoalFrame(chatId, { id: 'r1', objective: 'Fix every test', phase, word, can, ...(why && { why, said: [{ text: why, key: why }] }), round: 0, maxRounds: 40 }); return [icon(), ...shown()]; };
  assert.deepEqual(draw('works', 'active', { pause: true }), ['bolt', 'Pause', 'Remove']); assert.deepEqual(draw('waits', 'blocked', { pause: true }, 'Waiting for the model'), ['bolt', 'Pause', 'Remove'], 'a goal that waits can be paused');
  assert.deepEqual(draw('paused', 'paused', { resume: true }), ['bolt', 'Resume', 'Remove']); assert.deepEqual(draw('reached', 'complete', {}), ['check', 'Remove']);
  for (const [word, phase] of [['please look', 'complete'], ['not reached', 'blocked'], ['needs you', 'blocked']]) assert.deepEqual(draw(word, phase, {}), ['bolt', 'Remove'], word);
  assert.equal(S.goalStatusText({ word: 'not reached', why: 'All steps are used', said: [], phase: 'blocked', can: {} }, true), 'Not reached: All steps are used', 'a question of the chat is not a question of a goal that is over');
  assert.equal(S.goalStatusText({ word: 'works', phase: 'active', can: { pause: true } }, true), 'Waiting for your answer');
  draw('works', 'active', { pause: true }); button('Pause the goal').props.onClick(); await until(() => posts.length, 'the pause request'); assert.equal(posts[0].body.goalId, 'r1');
});

test('words that waited behind a goal: the page that comes back sends them when it has shown the end, one after the other and a command as a command', async t => {
  const { S, chatId, streams } = await page(t), chat = () => S.getState().sessions.find(s => s.id === chatId), words = ['What time is it?', '/plan write a file'].map((text, i) => ({ id: 'q' + i, text }));
  void S.sendMessage('', { reattach: chatId, requestId: 'goal-1', wake: true }); const back = await until(() => streams[0], 'the page follows'); back.send({ type: 'start', agent: true, requestId: 'goal-1', model: '', resumed: true }); back.send({ type: 'resync', content: 'Goal 1 not reached: x', reasoning: '' });
  back.send({ type: 'queued-release', messages: words }); back.send({ type: 'done', requestId: 'goal-1', finishReason: 'stop', goalPhase: 'missed' }); back.end();
  for (const [i, w] of words.entries()) { const s = await until(() => streams[i + 1], w.text); assert.equal(s.body.message, w.text); s.send({ type: 'start', agent: true, requestId: s.body.requestId, model: 'm' }); s.send({ type: 'delta', text: 'ok ' + i }); s.send({ type: 'done', requestId: s.body.requestId, finishReason: 'stop' }); s.end(); }
  await until(() => !S.getState().streaming && chat().messages.length === 5, 'the end'); assert.deepEqual(chat().messages.map(m => m.content), ['Goal 1 not reached: x', 'What time is it?', 'ok 0', '/plan write a file', 'ok 1']); assert.equal(chat().waitingInputs, undefined);
});

test('words that the host holds have one row, which says that they are not sent; "Take back" takes them out of the host first, and nothing comes into the box when they are gone there', async t => {
  const { S, chatId, posts, parts, answers } = await page(t), back = [], rows = () => parts(S.draw(() => S.QueuedMessages({ chatId, onTakeBack: (id, text) => back.push(text) })).props.children.map(r => r.type(r.props)));
  S.applyQueueFrame(chatId, [{ id: 'q1', text: 'the words', deliverAt: 'end', held: true }]); assert.ok(rows().some(n => n.type === 'span' && n.props.children === 'Unsent')); const press = () => rows().find(n => n.props.className === 'queued-edit').props.onClick();
  answers.push(() => Response.json({ error: 'That message was already sent or removed.' }, { status: 409 })); press(); await until(() => !S.queueOf(chatId).length, 'the host is asked again, and the row goes'); assert.deepEqual(posts.map(p => p.path), ['/api/chat/queue/cancel', '/api/chat/queue?sessionId=' + chatId]); assert.deepEqual(back, [], 'they were sent: not a second time into the box');
  const own = () => S.getState().sessions.find(s => s.id === chatId).waitingInputs; S.rememberReceipt(chatId, { id: 'q1', text: 'the words' }); assert.equal(own().length, 1);
  S.applyQueueFrame(chatId, [{ id: 'q1', text: 'the words', deliverAt: 'end', held: true }]); press(); await until(() => back.length, 'taken back'); assert.deepEqual([posts.at(-1), back], [{ path: '/api/chat/queue/cancel', body: { sessionId: chatId, id: 'q1' } }, ['the words']]); assert.equal(own(), undefined, 'the copy of the page goes too');
  S.applyQueueFrame(chatId, [{ id: 'q2', text: 'x', deliverAt: 'end' }]); assert.ok(rows().some(n => n.type === 'span' && n.props.children === 'Queued — sends when the goal finishes'));
});

test('the x says what goes: one goal, or all goals of the list that are not over', async t => {
  const { S, chatId, parts, button } = await page(t), draw = open => { S.applyGoalFrame(chatId, { id: 'r.1.1', objective: 'One', phase: 'active', word: 'works', can: { pause: true }, open, round: 0, maxRounds: 40 }); button('Remove the goal').props.onClick(); return parts(S.draw(() => S.GoalBar({ chatId }))).find(n => /^Remove (?:this|all)/.test(n.props.title ?? '')).props.title; };
  assert.equal(draw(1), 'Remove this goal?'); assert.equal(draw(5), 'Remove all 5 goals of this list?'); assert.ok(button('Remove')); assert.equal(button('Remove goal'), undefined);
});
