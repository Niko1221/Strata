/**
 * What a person sees when several parts work together: the real page modules over one real chat library, with a scripted host (helpers/two-windows-rig.mjs).
 *  - a plan of a Read only chat starts at the first press: nothing but its message goes to the host;
 *  - a chat whose background command still runs goes to Trash, although the end of the command comes in that moment;
 *  - the board, its count and the sound tell a paused goal and a stopped answer from finished work;
 *  - a message into a running answer copies no card;
 *  - an answer that another window asked for is followed by a window that shows the chat, and that window changes nothing in it meanwhile;
 *  - a message for a chat that another window works in is not sent: it stays in the box and the chat stays as it is;
 *  - messages that wait go out one after the other; a window that only looks on keeps the words in the box;
 *  - a page of the assistant's browser that was closed while the event stream was away is not shown any longer;
 *  - "/goal pause" and the like reach the goal that runs, also when messages wait for the end of the reply;
 *  - the steps of the browser, the button of the helpers and the name of a branch are in the language of the page;
 *  - every text names a mode as the menu does;
 *  - a choice in the settings outlives the choices of another open window;
 *  - words that wait and words that do not are told apart, also after a look into another chat or a reload;
 *  - a message that the host still keeps behind a goal stands there once, and goes away once;
 *  - a chat is named after the words of the person, its export keeps the letters of the name, and one in Trash says so.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { done, profile, start, until, wait } from './helpers/two-windows-rig.mjs';
import { mount, problems } from './helpers/small-react.mjs';
import { MODE_PRESETS } from '../server/agent/profile.mjs';
import { PLAN_ONLY, planDecision } from '../server/agent/plugins/strata-gate.mjs';

const BOOT = { '/api/setup': {}, '/api/models': { variants: [], loaded: 'm' }, '/api/engine': {}, '/api/workspaces': { workspaces: [] } };
const plan = (state, updatedAt) => ({ id: 'plan_1', title: 'Pagoda', state, updatedAt, steps: [{ id: 's1', text: 'Build it' }] });

for (const [name, press] of [['Approve & run', (w, id) => w.approvePlan(id, 'plan_1')], ['Start as goal', (w, id) => w.startPlanGoal('plan_1', id)]])
  test(`a plan of a Read only chat starts at the first press of "${name}"`, async t => {
    const sent = [], { open } = await profile(t, {
      get: path => BOOT[path] ?? null,
      post: async path => { if (/chat|plan/.test(path)) sent.push(path); return /plan/.test(path) ? { plan: plan('approved', '2026-12-25T10:01:00Z'), prompt: 'Carry out the plan.' } : {}; },
      stream: async (path, body, frame) => { sent.push(`${path} ${body.mode}`); frame(start); if (sent.length === 1) frame({ type: 'plan', plan: plan('proposed', '2026-12-25T10:00:00Z') }); frame({ type: 'delta', text: 'ready' }); frame(done); },
    });
    const w = await open(); await w.bootstrap(); const { id } = w.newSession(); w.setChatPreferences(id, { mode: 'plan' });
    await w.sendMessage('/plan build a pagoda'); assert.deepEqual(sent, ['/api/chat/stream plan']);
    await press(w, id);
    assert.match(sent.at(-1), /^\/api\/(chat\/stream|plan\/start-goal) manual$/);
    assert.ok(!sent.includes('/api/chat/mode'), 'no change of the mode beside the message, the host would refuse the message: ' + sent.join());
    assert.equal(w.chat(id).preferences.mode, 'manual');
  });

test('a chat goes to Trash while its background command ends, and its card is right after Undo', async t => {
  const END = { state: 'done', verb: 'Ran a command', exit: 0, note: 'It was stopped.' }, host = { jobs: { job_1: null },
    get: path => BOOT[path] ?? (path.startsWith('/api/agent/pending') ? { jobs: host.jobs, pending: [] } : null),
    stream: async (path, body, frame) => { frame(start); frame({ type: 'agent-tool', tool: { id: 'c1', name: 'pwsh', args: {}, state: 'done', background: 'job_1', result: 'It runs in the background.' } }); frame({ type: 'delta', text: 'started' }); frame(done); } };
  const { open, store } = await profile(t, host), w = await open(); await w.bootstrap();
  const { id } = w.newSession(); await w.sendMessage('serve'); await w.flushSessions();
  // The host ends the commands of the chat first, and tells every window.
  const files = globalThis.fetch; let ends = true;
  globalThis.fetch = async (url, init) => { if (url === '/api/chats/trash' && ends) { ends = false; host.jobs = { job_1: END }; host.event({ event: 'agent-card', data: { chatId: id, job: 'job_1', ...END } }); await wait(20); } return files(url, init); };
  assert.equal(await w.changeTrash(id), true, JSON.stringify(w.getState().toasts));
  await w.flushSessions();
  assert.ok(w.chat(id).trashedAt); assert.equal(w.getState().activeSession, null);
  assert.deepEqual([w.said().at(-1), w.getState().sessionSave, (await store.listVersions(id)).length], ['Moved to Trash', null, 0]);
  w.getState().toasts.at(-1).action.run(); await until(() => !w.chat(id).trashedAt, 'Undo');
  await until(() => w.chat(id).messages.at(-1).tools[0].exit === 0, 'the end of the command');
  await w.flushSessions(); assert.equal((await store.listVersions(id)).length, 0);
});

test('the board: a paused goal waits for the person and a stopped answer is no finished one, also after a restart', async t => {
  const ends = { Pause: { goalPhase: 'paused' }, Stop: { finishReason: 'aborted', cancelled: true }, Good: { goalPhase: 'complete' } }, sounds = [];
  t.after(() => { delete globalThis.Audio; }); globalThis.Audio = class { play() { sounds.push(1); } };
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'The work.' }); await wait(20); frame({ ...done, durationMs: 60_000, ...ends[body.message] }); } });
  const w = await open(); await w.bootstrap(); w.setDoneSound(true);
  const chats = {}, heard = [];
  for (const name of Object.keys(ends)) { chats[w.newSession().id] = name; const run = w.sendMessage(name); w.newSession(); await run; heard.push(sounds.length); }
  await w.flushSessions(); assert.deepEqual(heard, [0, 0, 1], 'only the finished work is told by the sound');
  const board = page => { const b = page.boardCards({ tasks: [], sessions: page.getState().sessions, liveChats: [], loopChats: [], pending: [], activeSession: null, now: Date.now() }); return [b.need, b.columns.attention.map(c => [chats[c.id], c.reason.kind]), b.columns.done.map(c => `${chats[c.id]}: ${c.chip.text}`).sort()]; };
  for (const page of [w, await open()]) assert.deepEqual(board(page), [1, [['Pause', 'goal-paused']], ['Good: Finished', 'Stop: Stopped by you']]);
});

test('a message into a running answer leaves the card of the running command where it is: one card', async t => {
  const card = state => ({ type: 'agent-tool', tool: { id: 'c1', name: 'pwsh', args: {}, state } });
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'one' }); frame(card('running')); frame({ type: 'agent-follow-up', message: { id: 'f1', text: 'hurry', at: new Date().toISOString() } }); frame(card('done')); frame({ type: 'delta', text: 'two' }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('build'); await w.flushSessions();
  const b = await open(); await b.bootstrap(); b.selectSession(id); await until(() => b.chat(id).messages.length === 4, 'the next start reads the chat');
  for (const page of [w, b]) assert.deepEqual(page.chat(id).messages.map(m => [m.content, (m.tools ?? []).map(x => x.state).join()]), [['build', ''], ['one', 'done'], ['hurry', ''], ['two', '']]);
});

/** A host that runs one answer; every window that attaches hears it. `finish()` ends it. */
async function answering(t) {
  const host = { posts: [], turn: null,
    get: path => path === '/api/chat/active' ? { turns: host.turn ? [{ chatId: host.turn.id, requestId: host.turn.requestId, attached: true }] : [], woken: [] } : BOOT[path] ?? null,
    post: async (path, body) => { host.posts.push([path, body]); if (path === '/api/chat/stop') finish(true); return path === '/api/chat/mode' ? { applied: true } : {}; },
    stream: async (path, body, frame, ApiError) => {
      const { requestId, sessionId } = body, attached = path === '/api/chat/attach', turn = host.turn;
      if (attached && turn?.requestId !== requestId) throw new ApiError('There is no turn to take over.', 404);
      if (!attached) host.turn = { id: sessionId, requestId, over: Promise.withResolvers() };
      const { over } = host.turn;
      frame({ ...start, requestId, ...(attached ? { resumed: true, follower: true } : {}) });
      frame(attached ? { type: 'resync', requestId, content: 'one', reasoning: '' } : { type: 'delta', text: 'one' });
      const cancelled = await over.promise;
      if (!cancelled) frame({ type: 'delta', text: ' two' });
      frame({ ...done, requestId, ...(cancelled ? { cancelled: true } : {}) });
    } };
  const finish = stopped => { host.turn?.over.resolve(stopped); host.turn = null; };
  t.after(() => finish());
  const p = await profile(t, host), a = await p.open(); await a.bootstrap(); const { id } = a.newSession(); await a.flushSessions();
  const b = await p.open(); await b.bootstrap();
  return { ...p, host, finish, a, b, id };
}
const both = x => [x.a, x.b].map(w => [w.rows(x.id).at(-1), !!w.chat(x.id).messages.at(-1).streaming, w.getState().sessionSave]);

test('what another window answers is changed by nobody else: rename, pin, archive, Trash and the model wait', async t => {
  const x = await answering(t), { a, b, id, store } = x;
  b.selectSession(id); await until(() => b.getState().activeSession === id, 'B has read the chat'); b.newSession(); await b.flushSessions();   // B knows it and looks at another one
  const answer = a.sendMessage('count'); await until(() => a.rows(id).at(-1) === 'one', 'A answers'); await until(() => b.chat(id).messages.length === 2, 'B knows');
  const rev = store.rev(id);
  b.setChatPreferences(id, { mode: 'plan' }); assert.deepEqual([b.chat(id).preferences.mode, x.host.posts.filter(p => p[0] === '/api/chat/mode').map(p => p[1].mode), b.getState().toasts.length], ['plan', ['plan'], 0], 'a mode may be picked in every window: the host has it');
  for (const change of [() => b.renameSession(id, 'Other'), () => b.togglePin(id), () => b.toggleArchive(id), () => b.changeTrash(id), () => b.setChatPreferences(id, { thinking: 'High' })]) {
    for (const s of b.getState().toasts) b.dismissToast(s.id);
    await change(); assert.deepEqual(b.getState().toasts.filter(s => !s.leaving).map(s => s.title), ['Wait for this chat to finish.'], String(change));
  }
  await b.flushSessions(); assert.equal(store.rev(id), rev, 'B saved nothing');
  a.renameSession(id, 'Mine'); assert.equal(a.chat(id).title, 'Mine', 'the window of the answer may');
  x.finish(); await answer; await a.flushSessions(); await until(() => b.rows(id).at(-1) === 'one two' && !b.liveChatIds().length, 'B has the answer');
  assert.deepEqual(both(x), [['one two', false, null], ['one two', false, null]]);
  b.renameSession(id, 'Other'); await b.flushSessions(); await until(() => a.chat(id).title === 'Other', 'now B may');
  assert.equal((await store.listVersions(id)).length, 0);
});

for (const early of [true, false]) test(`a window that shows the chat ${early ? 'when another one asks' : 'later'} follows the answer, and its Stop works`, async t => {
  const x = await answering(t), { a, b, id, host, store } = x;
  if (early) { b.selectSession(id); await until(() => b.getState().activeSession === id, 'B shows the chat'); }
  const answer = a.sendMessage('count'); await until(() => a.rows(id).at(-1) === 'one', 'A answers');
  if (!early) { assert.deepEqual(b.liveChatIds(), []); b.selectSession(id); }
  await until(() => b.liveChatIds().includes(id) && b.getState().streaming && b.rows(id).at(-1) === 'one', 'B follows');
  b.setChatPreferences(id, { mode: 'plan' }); await until(() => b.chat(id).preferences.mode === 'plan', 'the mode');
  assert.deepEqual(host.posts.filter(p => p[0] === '/api/chat/mode').map(([, p]) => [p.sessionId, p.mode]), [[id, 'plan']], 'the host is told');
  b.stopSession(id); await answer; await a.flushSessions(); await until(() => !b.liveChatIds().length, 'B is over');
  assert.deepEqual(both(x), [['one', false, null], ['one', false, null]]);
  assert.equal((await store.listVersions(id)).length, 0);
});

test('a message for a chat that another window works in: nothing is sent or saved, and it stays in the box', async t => {
  const x = await answering(t), { a, b, id, host, store } = x, sent = []; let taken = false;
  b.selectSession(id); await until(() => b.getState().activeSession === id, 'B has read the chat'); b.newSession(); await b.flushSessions();
  const { stream } = host; host.stream = (path, body, frame, ...more) => { sent.push(body.message); if (body.message !== 'and mine') return stream(path, body, frame, ...more); frame(start); frame(done); };
  const answer = a.sendMessage('count'); await until(() => a.rows(id).at(-1) === 'one', 'A answers'); await until(() => b.chat(id).messages.length === 2, 'B knows');
  await b.sendMessage('and mine', { target: id, onAccepted: () => { taken = true; } });
  assert.ok(b.said().includes('The assistant is still answering'), b.said().join()); assert.equal(taken, false, 'the box keeps the text');
  x.finish(); await answer; await a.flushSessions(); await until(() => b.rows(id).at(-1) === 'one two', 'B has the answer'); await b.flushSessions();
  assert.deepEqual([a.rows(id), b.rows(id), (await store.listVersions(id)).length], [['count', 'one two'], ['count', 'one two'], 0]);
  assert.ok(!sent.includes('and mine'));
});

for (const other of [false, true]) test(`three messages wait for the end of an answer: ${other ? 'another window answers by then, all three are offered back' : 'all go out, in order'}`, async t => {
  const sent = [], host = { get: async path => { if (path !== '/api/chat/active') return BOOT[path] ?? null; await wait(20); return { turns: other && sent.length ? [{ chatId: 'x' + id, requestId: 'r', attached: true }, { chatId: id, requestId: 'r', attached: true }] : [], woken: [] }; },
    stream: async (path, body, frame, ApiError) => { if (path === '/api/chat/attach') throw new ApiError('There is no turn to take over.', 404); sent.push(body.message); frame({ ...start, requestId: body.requestId });
      if (sent.length === 1) for (const text of ['one', 'two', 'three']) w.parkMessage(id, text, body.requestId);
      frame({ type: 'delta', text: 'ready' }); frame({ ...done, requestId: body.requestId }); } };
  const { open } = await profile(t, host), w = await open(); await w.bootstrap(); const { id } = w.newSession();
  await w.sendMessage('go');
  if (other) { await until(() => w.said().includes('The assistant is still answering'), 'the refusal'); await wait(50); } else await until(() => sent.length === 4 && !w.liveChatIds().length, 'all four, not only ' + sent);
  assert.deepEqual(sent, other ? ['go'] : ['go', 'one', 'two', 'three']);
  assert.deepEqual([w.getState().parked[id], (w.chat(id).waitingInputs ?? []).map(m => m.text)], [undefined, other ? ['one', 'two', 'three'] : []]);
});

for (const whileBusy of ['queue', 'interject']) test(`a message written in the window that looks on (${whileBusy}) stays in its box`, async t => {
  const x = await answering(t), { a, b, id, host } = x, post = host.post;
  host.post = async (path, body) => { if (/steer|queue/.test(path)) throw new host.ApiError('Nothing to join.', 409); return post(path, body); };
  const stream = host.stream; host.stream = (path, body, frame, ApiError) => { host.ApiError = ApiError; return stream(path, body, frame, ApiError); };
  b.selectSession(id); await until(() => b.getState().activeSession === id, 'B shows the chat'); b.setWhileBusy(whileBusy);
  const answer = a.sendMessage('count'); await until(() => b.liveChatIds().includes(id) && b.rows(id).at(-1) === 'one', 'B follows');
  const screen = mount(b.ChatScreen); t.after(() => screen.close());
  const { composerRef, onSubmit } = screen.find('Composer')[0].props, box = composerRef.current;
  box.setDraft('and the tests too'); onSubmit('and the tests too', box);
  await until(() => b.said().length, 'a word about it'); await wait(50); screen.settle();
  assert.equal(box.getDraft(), 'and the tests too'); assert.deepEqual(b.said(), ['Wait for this chat to finish.']);
  x.finish(); await answer; await until(() => !b.liveChatIds().length, 'the end'); assert.equal(box.getDraft(), 'and the tests too');
});

test('a page of the browser that was closed while the event stream was away goes away; one that is still open stays', async t => {
  const page = sessionId => ({ sessionId, active: true, title: 'Shop', steps: [] }), host = { get: path => path.startsWith('/api/visual-browser/state') ? { state: path.endsWith('=open') ? page('open') : null } : BOOT[path] ?? null };
  const { open } = await profile(t, host), w = await open(); await w.bootstrap();
  for (const id of ['open', 'closed']) w.applyBrowserViewEvent(page(id));
  host.status('offline'); assert.ok(w.getBrowserViewState('closed'), 'nobody knows yet'); host.status('live');
  await until(() => !w.getBrowserViewState('closed'), 'the closed page'); assert.equal(w.getBrowserViewState('open').active, true);
});

test('in German: the steps of the browser panel, the button of the helpers and the name of a branch', async t => {
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'ready' }); frame({ type: 'agent', agent: { id: 'h1', name: 'Scanner', status: 'completed', description: 'Look' } }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('go'); w.setLanguage('de'); await until(() => w.tr('branch') === 'Zweig', 'the German words');
  const screen = mount(w.ChatScreen); t.after(() => screen.close());
  const words = n => [n.props.children].flat(9).filter(x => typeof x === 'string').join('');
  w.applyBrowserViewEvent({ sessionId: id, active: true, title: 'Shop', displayUrl: 'shop.html', steps: [{ id: 's1', at: 1, label: 'Opening a page in the browser', detail: 'shop.html' }] });
  await until(() => screen.find('span').some(n => n.props.className === 'vb-footer__latest'), 'the panel');
  assert.equal(words(screen.find('span').find(n => n.props.className === 'vb-footer__latest')), 'Eine Seite im Browser wird geöffnet · shop.html');
  const helpers = screen.find('button').find(n => n.props.className === 'chat-agents').props;
  assert.deepEqual([helpers.title, helpers['aria-label']], Array(2).fill(`${w.tr('{0} working / {1} not working', [0, 1])} · ${w.tr('View subagent overview')}`)); assert.doesNotMatch(helpers.title, /working|overview/);
  const branch = w.branchFrom(w.chat(id).messages.at(-1).id); assert.match(w.chat(branch).title, / \(2\)$/, 'a number, the same in every language');
});

test('a skill is saved with the words that its form was opened with: the host sees a change of another window', async t => {
  const skill = { id: 'my-notes', name: 'Notes', description: '', body: 'Old words.', triggers: ['note'], enabled: true, source: 'created' }, sent = [];
  const { open } = await profile(t, { patch: async (path, body) => { sent.push([path, body]); return [{ ...skill, body: body.body }]; } }), w = await open();
  await w.editSkill(skill, { body: 'New words.' });
  assert.deepEqual(sent, [['/api/skills/my-notes', { body: 'New words.', was: { body: 'Old words.' } }]]); assert.equal(w.getState().skills[0].body, 'New words.');
});

test('texts for the person and the model name a mode as the menu does', () => {
  const dir = new URL('../src/locales/', import.meta.url), menu = readFileSync(new URL('../src/components/ComposerControls.tsx', import.meta.url), 'utf8');
  for (const mode of ['manual', 'plan', 'bypass']) assert.ok(menu.includes(`value: '${mode}'`) && menu.includes(`label: '${MODE_PRESETS[mode].name}'`), mode);
  const texts = readdirSync(dir).filter(f => /(^|-)en\.json$/.test(f)).flatMap(f => Object.values(JSON.parse(readFileSync(new URL(f, dir), 'utf8'))));
  assert.deepEqual([...texts, PLAN_ONLY, planDecision({ name: 'mcp__x__y' }).reason].filter(x => /\b(?:Manual|Bypass|Plan) mode\b|\b(?:in|to|or|and) (?:Manual|Bypass|Plan)\b|\bBypass permissions\b/.test(x)), []);
});

/** The words that a drawn element holds. */
const say = e => Array.isArray(e) ? e.map(say).join('') : typeof e === 'string' ? e : e?.$ ? say(e.props.children) : '';

test('a choice in the settings stays when another open window saves one of its own; how new chats start counts in every window', async t => {
  const tell = [], before = globalThis.addEventListener; t.after(() => { globalThis.addEventListener = before; }); globalThis.addEventListener = (name, f) => { if (name === 'storage') tell.push(f); };
  const { open } = await profile(t); (await open()).setChatDefaults({ mode: 'bypass' });
  const a = await open(), b = await open();
  a.setChatDefaults({ mode: 'manual' }); a.setWhileBusy('queue'); a.setTheme('dark'); a.setNumberQuotes(true); a.setHideFailedTools(true);
  b.toggleRail();
  const { chatDefaults, whileBusy, theme, numberQuotes, hideFailedTools, rail } = (await open()).getState();
  assert.deepEqual([chatDefaults.mode, whileBusy, theme, numberQuotes, hideFailedTools, rail], ['manual', 'queue', 'dark', true, true, true]);
  for (const f of tell) f({ key: 'strata.prefs.v2' });   // the browser tells the other windows
  assert.equal(b.newSession().preferences.mode, 'manual');
  b.setChatDefaults({ thinking: 'High' }); assert.deepEqual((await open()).getState().chatDefaults, { ...chatDefaults, thinking: 'High' });
});

for (const back of ['a look into another chat', 'a reload']) test(`after ${back} waiting words say "Unsent" at once, and what is queued then waits and goes out`, async t => {
  location.hash = ''; const reload = back === 'a reload', sent = [], ends = []; let turn, ApiError;
  const host = { get: path => path === '/api/chat/active' ? { turns: turn ? [{ ...turn, attached: !reload }] : [], woken: [] } : BOOT[path] ?? null,
    post: async path => { if (/queue|steer/.test(path)) throw new ApiError('Nothing to join.', 409); return {}; },
    stream: async (path, { message, requestId, sessionId: chatId }, frame, E) => {
      ApiError = E; const again = path === '/api/chat/attach'; if (!again) sent.push(message);
      frame({ ...start, requestId, ...(again ? { resumed: true, follower: !reload } : {}) });
      if (sent.length === 1) { frame(again ? { type: 'resync', requestId, content: 'one', reasoning: '' } : { type: 'delta', text: 'one' }); turn = { chatId, requestId }; await new Promise(r => { if (again || !reload) ends.push(r); }); turn = null; }
      frame({ type: 'delta', text: ' two' }); frame({ ...done, requestId });
    } };
  const { open, down } = await profile(t, host); let w = await open(); await w.bootstrap(); w.setWhileBusy('queue'); const { id } = w.newSession();
  const show = page => { const s = mount(page.ChatScreen); t.after(() => s.close()); return { waiting: () => s.find('div').filter(n => n.props.className === 'parked__item').map(n => say(n.props.children)),
    async type(text) { const { composerRef, onSubmit } = s.find('Composer')[0].props, box = composerRef.current; box.setDraft(text); onSubmit(text, box); await until(() => !box.getDraft(), 'the box is empty'); } }; };
  void w.sendMessage('go'); await until(() => w.rows(id).at(-1) === 'one', 'it answers');
  let screen = show(w); await screen.type('first'); assert.deepEqual(screen.waiting(), ['Waiting to sendfirst']);
  if (reload) { down.add(w.WINDOW_ID); w = await open(); await w.bootstrap(); } else w.newSession();
  w.selectSession(id); await until(() => w.getState().activeSession === id && w.liveChatIds().includes(id), 'the chat is shown and answers');
  screen = show(w); assert.deepEqual(screen.waiting(), ['UnsentfirstRestore draft']);
  await screen.type('second'); assert.deepEqual(screen.waiting(), ['UnsentfirstRestore draft', 'Waiting to sendsecond']);
  if (!reload) {   // what another window does with its words is not known here
    const b = await open(); await b.bootstrap(); b.selectSession(id); await until(() => b.liveChatIds().includes(id) && b.rows(id).at(-1) === 'one', 'B follows');
    assert.equal(b.chat(id).waitingInputs.length, 2); assert.deepEqual(show(b).waiting(), []);
  }
  for (const end of ends) end(); await until(() => sent.length === 2 && !w.liveChatIds().length, 'the second message, not only ' + sent);
  assert.deepEqual([sent, screen.waiting()], [['go', 'second'], ['UnsentfirstRestore draft']]);
});

test('a message that waits in the host behind a paused goal has one row, not a second one with "Restore draft"; taken back, it is gone', async t => {
  location.hash = ''; const q = { id: 'q1', text: 'the moon page', deliverAt: 'end' }; let queue = [];
  const { open } = await profile(t, { get: path => path.startsWith('/api/chat/queue') ? { queue } : BOOT[path] ?? null, post: async path => path === '/api/chat/queue/cancel' ? { queue: queue = [] } : {},
    stream: async (_, body, frame) => { frame(start); queue = [q]; frame({ type: 'queued-message', state: 'queued', message: q, queue }); frame({ type: 'delta', text: 'one' }); frame({ ...done, goalPhase: 'paused' }); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('/goal x'); assert.equal(w.chat(id).waitingInputs.length, 1, 'the page keeps its own copy');
  const screen = mount(w.ChatScreen); t.after(() => screen.close()); const rows = () => ['queued__bubble', 'parked__item'].map(c => screen.find('div').filter(n => n.props.className === c).map(n => say(n.props.children)));
  await until(() => rows()[0].length, 'the row'); assert.deepEqual(rows(), [['the moon page'], []]);
  screen.find('IconBtn').find(n => n.props.title === 'Cancel this message').props.onClick(); await until(() => !rows()[0].length, 'taken back'); await wait(20); screen.settle(); assert.deepEqual(rows(), [[], []]);
});

/** A host with one goal behind which words wait. `end(frames)` ends it with these frames; every further message is answered, with `hold` when its `frees` is called. `first(profile)` runs before the window opens; `turns`: what the host says that runs. Another window only looks on until the goal ends. */
async function goalEnds(t, first) {
  location.hash = ''; const sent = [], x = { sent, queue: [], goals: [], end: null, last: {}, hold: false, frees: [], turns: [], asked: 0 }, host = { get: path => path === '/api/chat/active' ? (x.asked++, { turns: x.turns, woken: [] }) : path.startsWith('/api/chat/queue') ? { queue: x.queue } : path === '/api/agent/pending' ? { chats: [], goals: x.goals } : path === '/api/tasks' ? { tasks: [] } : BOOT[path] ?? null,
    stream: async (path, { message, requestId }, frame) => { if (!message && (!x.hold || x.turns[0]?.attached)) { frame({ ...start, requestId, resumed: true, follower: true }); await (x.next ?? x.run); return frame({ ...done, requestId }); } if (message) sent.push(message); frame({ ...start, requestId, ...(message ? {} : { resumed: true, follower: false }) }); if (message === 'go') for (const f of await new Promise(r => { x.requestId = requestId; x.say = frame; x.end = r; })) frame(f); else if (x.hold) await new Promise(r => x.frees.push(r)); frame({ type: 'delta', text: 'ready' }); frame({ ...done, requestId, ...x.last }); } };
  const p = await profile(t, host); await first?.(p); sent.length = 0; const w = await p.open(); await w.bootstrap(); const { id } = w.newSession(), run = w.sendMessage('go'); await until(() => x.end, 'the goal runs'); return Object.assign(x, { ...p, w, id, run, host });
}
const WORDS = [{ id: 'q1', text: 'first' }, { id: 'q2', text: '/plan write a file' }], RELEASE = { type: 'queued-release', messages: WORDS, queue: [] };

for (const how of ['opened again', 'open when the app starts again', 'stopped before']) test(`a goal ends while another chat is open: the words behind it go out when its chat is ${how === 'stopped before' ? 'opened, but not when the person had stopped it' : how}`, async t => {
  const x = await goalEnds(t), { id, sent } = x; let { w } = x; if (how === 'opened again') w.parkMessage(id, 'mine', x.requestId); const own = how === 'opened again' ? ['mine'] : []; w.newSession(); if (how === 'stopped before') x.last = { cancelled: true, finishReason: 'aborted' }; x.end([RELEASE]); await x.run; await w.flushSessions(); await wait(50); const left = () => (w.chat(id).waitingInputs ?? []).map(m => m.text);
  assert.deepEqual([sent, left()], [['go'], [...own, ...WORDS.map(m => m.text)]], 'nothing is sent into a chat that nobody sees'); if (how.includes('start')) { w = await x.open(); w.selectSession(id); await wait(50); assert.equal(sent.length, 1, 'the app does not know its models yet'); await w.bootstrap(); x.host.status('offline'); x.host.status('live'); } else w.selectSession(id);
  if (how === 'stopped before') { await wait(100); assert.deepEqual([sent.length, left().length], [1, 2]); return; }
  await until(() => sent.length === 3 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, left(), w.getState().parked[id]], [['go', 'first', '/plan write a file'], own, undefined], 'what this page had parked itself is offered back, as always');
  w.newSession(); w.selectSession(id); await wait(50); assert.equal(sent.length, 3, 'once');
});

const texts = (w, id) => (w.chat(id).waitingInputs ?? []).map(m => m.text), BOTH = WORDS.map(m => m.text);
for (const how of ['ends', 'is stopped', 'is stopped while he is elsewhere']) test(`the next goal of the list works when the person comes back, and it ${how}: the words behind the first one ${how === 'ends' ? 'go out at its end' : 'stay unsent'}`, async t => {
  const x = await goalEnds(t), { w, id, sent } = x; w.newSession(); x.end([RELEASE]); await x.run; await w.flushSessions(); x.hold = true; const next = w.sendMessage('goal 2', { target: id }); await until(() => x.frees.length, 'goal 2 works');
  if (!how.includes('elsewhere')) { w.setChatPreferences(id, { mode: 'bypass' }); w.selectSession(id); assert.deepEqual(w.getState().parked[id]?.map(m => m.text), BOTH, 'they say "Waiting to send"'); } x.hold = false; if (how !== 'ends') w.stopSession(id); x.frees[0](); await next;
  if (how === 'ends') { await until(() => sent.length === 4 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, texts(w, id)], [['go', 'goal 2', ...BOTH], []]); return; }
  await wait(50); w.newSession(); w.selectSession(id); await wait(100); assert.deepEqual([sent, texts(w, id)], [['go', 'goal 2'], BOTH]);
});

for (const how of ['the chat was opened again', 'the chat stood open at the end of the goal', 'the first answer fails']) test(`the person leaves while the first of the words behind a goal is being answered (${how}): the others ${how.includes('fails') ? 'stay unsent' : 'go out when he is back'}`, async t => {
  const x = await goalEnds(t), { w, id, sent } = x, fails = how.includes('fails'), open = how.includes('stood'); if (!open) w.newSession(); x.hold = true; x.end([RELEASE]); await x.run; if (!open) { await w.flushSessions(); await wait(20); w.selectSession(id); }
  await until(() => x.frees.length, 'the first is being answered'); w.newSession(); x.hold = false; if (fails) x.last = { type: 'error', message: 'no' }; x.frees[0](); await until(() => !w.liveChatIds().length, 'answered'); x.last = {}; await wait(50);
  assert.deepEqual([sent, texts(w, id)], [['go', 'first'], [BOTH[1]]], 'nothing is sent into a chat that nobody sees'); w.selectSession(id); if (fails) await wait(100); else await until(() => sent.length === 3 && !w.liveChatIds().length, 'the second');
  assert.deepEqual([sent, texts(w, id)], fails ? [['go', 'first'], [BOTH[1]]] : [['go', ...BOTH], []]);
});

test('a goal ends while another chat is open and the host cannot say whether its last words arrived: nothing goes out by itself', async t => {
  const x = await goalEnds(t), { w, id, sent } = x; w.newSession(); x.end([{ ...RELEASE, messages: [WORDS[0]] }, { type: 'queued-release', uncertain: true, messages: [WORDS[1]], queue: [] }]); await x.run; await w.flushSessions(); await wait(20); w.selectSession(id); await wait(100);
  assert.deepEqual([sent, texts(w, id)], [['go'], BOTH]);
});

for (const how of ['is there a moment later', 'cannot be read']) test(`a goal ends while the person opens another chat, which ${how}: the words behind the goal are sent when its own chat is shown, what this page had parked itself is not`, async t => {
  const on = [], before = globalThis.addEventListener; t.after(() => { globalThis.addEventListener = before; }); globalThis.addEventListener = (n, f) => { if (n === 'focus') on.push(f); }; let other, free; const x = await goalEnds(t, async p => { const a = await p.open(); await a.bootstrap(); other = a.newSession().id; await a.sendMessage('older'); a.newSession(); await a.sendMessage('newer'); await a.flushSessions(); const files = globalThis.fetch;
    globalThis.fetch = async (url, init = {}) => { if (url.endsWith('/' + other) && (init.method ?? 'GET') === 'GET') { await new Promise(r => { free = r; }); if (how.startsWith('cannot')) throw new TypeError('fetch failed'); } return files(url, init); }; });
  const { w, id, sent } = x; assert.ok(w.chat(other).summary); w.parkMessage(id, 'mine', x.requestId); w.selectSession(other); assert.equal(w.getState().openingChat, other); x.end([RELEASE]); await x.run; await w.flushSessions(); on.at(-1)(); await wait(50); assert.deepEqual([sent, texts(w, id)], [['go'], ['mine', ...BOTH]]);
  await until(() => { free?.(); return !w.getState().openingChat; }, 'opened, or not'); if (how.startsWith('is')) { await wait(50); assert.deepEqual([w.getState().activeSession, sent], [other, ['go']]); w.selectSession(id); }
  await until(() => sent.length === 3 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, texts(w, id)], [['go', ...BOTH], ['mine']]);
});

for (const front of [true, false]) test(`the window that asked shows another chat at the end of the goal, a second window shows this one: it sends the words, once, ${front ? 'at once' : 'when the person comes to it'}`, async t => {
  const on = [], { hasFocus } = document, before = globalThis.addEventListener; t.after(() => { document.hasFocus = hasFocus; globalThis.addEventListener = before; }); globalThis.addEventListener = (n, f) => { if (n === 'focus') on.push(f); };
  const x = await goalEnds(t), { w, id, sent } = x, v = await x.open(); await w.flushSessions(); await v.bootstrap(); v.selectSession(id); await until(() => v.getState().activeSession === id, 'shown'); w.newSession(); document.hasFocus = () => front; x.end([RELEASE]); await x.run; await w.flushSessions();
  if (!front) { await until(() => texts(v, id).length === 2, 'the second window has them'); await wait(50); assert.deepEqual(sent, ['go'], 'two windows may show it, and the person is in none'); document.hasFocus = () => true; on.at(-1)(); }
  await until(() => sent.length === 3 && !v.liveChatIds().length, 'both, not only ' + sent); await v.flushSessions(); await wait(50); assert.deepEqual([sent, texts(v, id), texts(w, id), v.getState().sessionSave, w.getState().sessionSave], [['go', ...BOTH], [], [], null, null]);
});

test('a second window looks on while the next goal works: when the person comes to it the words behind the first one wait, and it sends them at the end', async t => {
  const on = [], { hasFocus } = document, before = globalThis.addEventListener; t.after(() => { document.hasFocus = hasFocus; globalThis.addEventListener = before; }); globalThis.addEventListener = (n, f) => { if (n === 'focus') on.push(f); };
  const x = await goalEnds(t), { w, id, sent } = x, v = await x.open(); await w.flushSessions(); await v.bootstrap(); v.selectSession(id); await until(() => v.getState().activeSession === id, 'shown'); w.newSession(); document.hasFocus = () => false; x.end([RELEASE]); await x.run; await w.flushSessions(); await until(() => texts(v, id).length === 2, 'the second window has them');
  x.hold = true; x.next = w.sendMessage('goal 2', { target: id }); await until(() => x.frees.length, 'goal 2 works'); x.turns = [{ chatId: id, requestId: w.chat(id).messages.at(-1).requestId, attached: true }]; await w.flushSessions(); await until(() => v.liveChatIds().includes(id), 'it looks on'); document.hasFocus = () => true; on.at(-1)(); await wait(50); assert.deepEqual([sent, texts(v, id)], [['go', 'goal 2'], BOTH]);
  x.hold = false; x.turns = []; x.frees[0](); await x.next; await until(() => sent.length === 4 && !v.liveChatIds().length, 'both, not only ' + sent); await v.flushSessions(); await wait(50); assert.deepEqual([sent, texts(v, id), texts(w, id), v.getState().sessionSave, w.getState().sessionSave], [['go', 'goal 2', ...BOTH], [], [], null, null]);
});

for (const how of ['takes over', 'cannot take over']) test(`the chat is opened in the moment in which the next goal begins in the host, and the page ${how} its reply: the words go out behind it`, async t => {
  const x = await goalEnds(t), { w, id, sent } = x, takes = how === 'takes over'; w.newSession(); x.end([RELEASE]); await x.run; await w.flushSessions(); await wait(20); x.hold = true; x.turns = [{ chatId: id, ...(takes && { requestId: 'r2', wake: true }) }]; x.asked = 0; w.selectSession(id);
  if (takes) await until(() => x.frees.length, 'the page follows goal 2'); await wait(100); assert.deepEqual([sent, texts(w, id), w.said()], [['go'], BOTH, []]); assert.ok(x.asked < 5, 'it does not ask again and again: ' + x.asked);
  x.hold = false; x.turns = []; if (takes) x.frees[0](); else { w.newSession(); w.selectSession(id); } await until(() => sent.length === 3 && !w.liveChatIds().length, 'both, not only ' + sent); assert.deepEqual([sent, texts(w, id)], [['go', ...BOTH], []]);
});

test('held words and new ones behind the same goal: when it ends the new ones are sent, the held ones keep their one row', async t => {
  const x = await goalEnds(t), { w, id, sent } = x, old = { id: 'q0', text: 'old', deliverAt: 'end', held: true }, neu = { id: 'q1', text: 'new', deliverAt: 'end' }, screen = mount(w.ChatScreen); t.after(() => screen.close());
  const rows = () => ['queued', 'parked__item'].map(name => screen.find('div').filter(n => n.props.className === name).length); x.queue = [old, neu]; for (const [m, queue] of [[old, [old]], [neu, x.queue]]) x.say({ type: 'queued-message', state: 'queued', message: m, queue });
  await until(() => rows()[0] === 2, 'two rows of the host'); assert.deepEqual(rows(), [2, 0]); x.queue = [old]; x.end([{ type: 'queued-release', messages: [neu], queue: [old] }]); await x.run; await until(() => sent.length === 2 && !w.liveChatIds().length, 'the new words');
  assert.deepEqual([sent, w.queueOf(id).map(m => [m.text, m.held]), rows()], [['go', 'new'], [['old', true]], [1, 0]], 'no "Restore draft" for words that the host still has');
});

test('a goal that is not reached stands on the board and in the number of the sidebar at once, and is gone at once when it is removed', async t => {
  const on = {}, before = [globalThis.addEventListener, globalThis.dispatchEvent]; t.after(() => { [globalThis.addEventListener, globalThis.dispatchEvent] = before; }); globalThis.addEventListener = (n, f) => { on[n] = f; }; let words = 0; globalThis.dispatchEvent = e => { if (e.type === 'strata:goals') words++; void on[e.type]?.(e); return true; };
  const x = await goalEnds(t), { w, id } = x; let seen; const probe = mount(() => { const { board } = w.useBoard(); seen = [w.useBoardNeed(), board.columns.attention.map(c => c.reason.kind), board.columns.done.map(c => c.chip.text)]; return null; }), look = () => { probe.settle(); return seen; }; t.after(() => probe.close());
  const tell = async (goal, goals) => { x.goals = goals; x.host.event({ event: 'goal', data: { chatId: id, goal } }); await wait(100); }, goal = (word, phase) => ({ id: 'r.1.1', objective: 'x', phase, word, can: {}, round: 0, maxRounds: 40 }); await tell(goal('works', 'active'), []); assert.equal(words, 1); await tell({ ...goal('works', 'active'), round: 1 }, []); assert.equal(words, 1, 'a further step is no new word: the board is not asked'); w.newSession(); x.end([]); await x.run; await w.flushSessions();
  assert.deepEqual(look(), [0, [], ['Finished']]); await tell(goal('not reached', 'blocked'), [{ chatId: id, at: Date.now(), said: [] }]); assert.deepEqual(look(), [1, ['goal-missed'], []]); await tell(null, []); assert.deepEqual(look()[1], []); assert.equal(look()[0], 0);
});

test('a chat is named after the words of the person, not after the text of a file; its export keeps the letters of the name', async t => {
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'ready' }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(), file = 'File: Zahlen März.csv\nAlpha,Beta\n1,2\n\n';
  await w.sendMessage(file + 'Zähle die Zeilen', { attachments: [{ id: 'f1', name: 'Zahlen März.csv', size: 1, kind: 'text' }], promptOffset: file.length });
  assert.equal(w.chat(id).title, 'Zähle die Zeilen');
  const { createElement } = document, names = []; t.after(() => { document.createElement = createElement; });
  document.createElement = tag => Object.assign(createElement(tag), { click() { names.push(this.download); } });
  for (const title of ['家計簿を作る', 'Übersicht für Bücher', 'a/b: "c"?', '???']) { w.renameSession(id, title); w.exportConversation(); }
  assert.deepEqual(names, ['家計簿を作る.md', 'Übersicht-für-Bücher.md', 'a-b-c.md', 'chat.md']);
});

test('in German: the age of a chat in the list and in the search, and the steps of an answer right after a change of the language', async t => {
  location.hash = ''; const on = {}, before = globalThis.addEventListener; t.after(() => { globalThis.addEventListener = before; }); globalThis.addEventListener = (name, f) => { on[name] = f; };
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); for (const n of [1, 2, 3]) frame({ type: 'agent-tool', tool: { id: 'c' + n, name: 'write', args: {}, state: 'done', verb: 'Wrote a file', target: n + '.txt' } }); frame({ type: 'delta', text: 'ready' }); frame(done); } });
  const w = await open(); await w.bootstrap(); const { id } = w.newSession(); await w.sendMessage('go');
  const screen = mount(w.ChatScreen), nav = mount(w.Sidebar, { containerRef: {} }); t.after(() => { screen.close(); nav.close(); });
  const step = () => screen.find('StageChecklist')[0].props.summary.items[0].title; assert.equal(step(), 'Wrote a file · 1.txt');
  w.setLanguage('de'); await until(() => w.tr('branch') === 'Zweig', 'the German words'); assert.notEqual(w.tr('Wrote a file'), 'Wrote a file');
  assert.equal(step(), w.tr('Wrote a file') + ' · 1.txt');
  on['strata:chat-history']({ detail: { query: '', filter: 'All', workspace: '' } }); w.renameSession(id, 'Plan');
  assert.deepEqual(nav.find('span').filter(n => n.props.className === 'navsession__time').map(n => say(n.props.children)), ['jetzt']);
  assert.match(nav.find('span').filter(n => n.props.className === 'history-location').map(n => say(n.props.children)).join(), /gerade eben$/);
});

test('a chat that another window moved to Trash says so and offers to restore it', async t => {
  const { open } = await profile(t, { get: path => BOOT[path] ?? null, stream: async (_, body, frame) => { frame(start); frame({ type: 'delta', text: 'ready' }); frame(done); } });
  const a = await open(); await a.bootstrap(); const { id } = a.newSession(); await a.sendMessage('go'); await a.flushSessions();
  const b = await open(); await b.bootstrap(); assert.equal(await b.changeTrash(id), true); await a.applyChatChange(id, null, false); assert.ok(a.chat(id).trashedAt);
  location.hash = '#/chat/' + id; const screen = mount(a.ChatScreen); t.after(() => { screen.close(); location.hash = ''; });
  const page = screen.find('section').find(n => n.props.className === 'chat-unavailable'); assert.match(say(page.props.children), /Trash/); assert.doesNotMatch(say(page.props.children), /out of date|Retry/);
  screen.find('Btn').find(n => n.props.children === 'Restore').props.onClick(); await until(() => !a.chat(id).trashedAt, 'the chat is back');
  assert.equal(screen.find('Composer').length, 1);
});

for (const whileBusy of ['wait', 'interject']) test(`"/goal pause" and the like go to the running goal at once (${whileBusy}); without a goal the choice counts`, async t => {
  location.hash = ''; let goal = true, finish, ApiError; const sent = [], host = { get: path => path === '/api/model-providers' ? { catalog: [], connections: [{ id: 'c1', name: 'S', baseUrl: 'http://127.0.0.1:9', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }] } : null,
    post: async (path, body) => { if (!/chat\/(queue|steer)/.test(path)) return {}; sent.push(`${path.split('/').at(-1)} ${body.message}`); if (!goal) throw new ApiError('Nothing runs.', 409);
      return body.message === '/goal' ? { queue: [], command: 'status', text: 'Working on the goal "x".', said: [{ text: 'Working on the goal "x".', key: 'Working on the goal "{0}".', values: ['x'] }] } : { command: 'pause' }; },
    stream: async (_, body, frame, E) => { ApiError = E; frame(start); frame({ type: 'delta', text: 'one' }); await new Promise(r => { finish = r; }); frame(done); } };
  const w = await (await profile(t, host)).open(); await w.refreshModelProviders(); const { id } = w.newSession(); w.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' }); w.setWhileBusy(whileBusy); w.setLanguage('de'); await until(() => w.tr('branch') === 'Zweig', 'the German words');
  const run = w.sendMessage('/goal x'); await until(() => w.rows(id).at(-1) === 'one', 'it runs'); w.addQuote(id, 'one', w.chat(id).messages.at(-1).id, 'assistant'); assert.equal(w.getState().quotes[id].length, 1, 'words are chosen, they do not go in front of a command');
  const screen = mount(w.ChatScreen); t.after(() => screen.close()); await until(() => screen.find('Composer')[0], 'the box: ' + problems.join(' | '));
  const { composerRef, onSubmit } = screen.find('Composer')[0].props, box = composerRef.current;
  const type = async text => { box.setDraft(text); onSubmit(text, box); for (let i = 0; i < 40 && box.getDraft(); i++) await wait(10); return box.getDraft(); };
  for (const text of ['/goal pause', '/goal stop', '/goal clear', '/goal complete', '/goal']) assert.equal(await type(text), '', text);
  assert.deepEqual(sent, ['/goal pause', '/goal stop', '/goal clear', '/goal complete', '/goal'].map(x => 'queue ' + x));
  const said = w.tr('Working on the goal "{0}".', ['x']); assert.notEqual(said, 'Working on the goal "x".'); assert.ok(w.chat(id).messages.some(m => m.content.includes(said)), 'the state is said in the chat, in the language of the page');
  assert.equal(w.chat(id).waitingInputs?.length ?? 0, 0, 'a command that was carried out does not wait');
  await w.addDraftFiles(id, [new File(['1. Adam'], 'names.txt', { type: 'text/plain' }), new File(['%PDF'], 'plan.pdf', { type: 'application/pdf' })], { ok: false }); assert.equal(w.draftFiles(id).files.length, 2);
  sent.length = 0; box.setDraft('/goal pause'); screen.find('textarea').find(n => n.props['aria-label'] === w.tr('Message Strata')).props.onKeyDown({ key: 'Enter', metaKey: false, ctrlKey: false, shiftKey: false, altKey: false, timeStamp: 1e6, nativeEvent: {}, preventDefault() {}, stopPropagation() {} });
  for (let i = 0; i < 40 && box.getDraft(); i++) await wait(10);
  assert.deepEqual([sent, box.getDraft(), w.draftFiles(id).files.map(f => f.name)], [['queue /goal pause'], '', ['names.txt', 'plan.pdf']], 'files in the box and the answer to "/goal" do not hold the command; the files stay there for the next message');
  goal = false; assert.equal(await type('/goal pause'), whileBusy === 'wait' ? '/goal pause' : ''); assert.equal(w.getState().parked[id]?.length ?? 0, whileBusy === 'wait' ? 0 : 1);
  sent.length = 0; await type('/goal pause the old server first'); assert.deepEqual(sent, whileBusy === 'wait' ? [] : ['steer /goal pause the old server first'], 'other words are a message');
  w.getState().parked[id]?.splice(0); finish(); await run;
});
