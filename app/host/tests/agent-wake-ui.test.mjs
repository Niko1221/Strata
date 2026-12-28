/**
 * The page's side of a reply the agent writes by itself after its turn ended (a background command finished): the host's `chat-wake` event, the
 * same reply asked for again after the event stream came back, and a page that loads while such a turn runs. Each arrives as a new reply under
 * the one before, never appended to it. A mode is picked at any moment: it is shown and told at once, and told again until the host has answered
 * (all of it in random orders: mode-random.test.mjs; with the real Harness: mode-page.test.mjs).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openChatStore } from '../server/chat-library.mjs';
import { createChatStore, drainChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
async function bundle(entry, plugins = []) {
  const result = await build({
    entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins,
  });
  return import(`data:text/javascript;base64,${Buffer.from(`${result.outputFiles[0].text}
// ${Math.random()}`).toString('base64')}`);
}

const ANSWERS = {
  '/api/setup': { complete: true, dismissed: true },
  '/api/models': { mode: 'real', variants: [] },
  '/api/engine': { beginner: { contextLength: 8192 }, expert: [] },
  '/api/serving': { state: 'idle' },
  '/api/workspaces': { workspaces: [] },
  '/api/hardware': { gpus: [] },
  '/api/monitor': { cpu: 1 },
  '/api/skills': [],
  '/api/model-providers': { providers: [] },
  '/api/image-models': { models: [] },
  '/api/runtime': { models: [] },
};

const answeredChat = (id, extra = {}) => ({
  id, title: `Chat ${id}`, createdAt: '2026-11-11T10:00:00.000Z', updatedAt: '2026-11-11T10:01:00.000Z', workspace: 'C:/w', tokensIn: 0, tokensOut: 0,
  messages: [
    { id: `${id}-u`, role: 'user', content: 'run the tests in the background', at: '2026-11-11T10:00:00.000Z' },
    { id: `${id}-a`, role: 'assistant', content: 'Started the job in the background.', at: '2026-11-11T10:00:05.000Z', requestId: 'req-1', streaming: false, usageSource: 'reported', ...extra },
  ],
});

/** A reply the agent wrote by itself, as /api/chat/attach sends it. */
function wakeReply(requestId, text) {
  return (onFrame) => {
    onFrame({ type: 'start', model: 'm', contextMax: 8192, agent: true, resumed: true, requestId, sessionId: 'sess-1', mode: 'manual', skills: [] });
    onFrame({ type: 'resync', content: text, reasoning: '' });
    onFrame({ type: 'done', tokensIn: 1, tokensOut: 2, durationMs: 900, usageSource: 'reported' });
  };
}

async function pageOn(chatStore, { active = { turns: [] }, replies = {}, stream = () => {}, post = async () => ({}), answers = {} }) {
  const fake = installFakeHostFetch(chatStore);
  globalThis.window ??= globalThis;
  globalThis.document ??= { addEventListener() {}, querySelector: () => null, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
  const memory = new Map();
  globalThis.localStorage = { get length() { return memory.size; }, key: (i) => [...memory.keys()][i] ?? null, getItem: (k) => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: (k) => memory.delete(k) };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  globalThis.location ??= { hash: '' };
  const page = { active, replies, stream, post, attachCalls: [], events: null };
  globalThis.__page = page;
  globalThis.__answers = { ...ANSWERS, ...answers };
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: `
        export class ApiError extends Error { constructor(m, status, body) { super(m); this.status = status; this.body = body; } }
        globalThis.__page.refuse = (status, body) => Promise.reject(new ApiError(body.error, status, body));
        const none = async () => ({});
        export const api = {
          get: async (path) => {
            if (path === '/api/chat/active') return structuredClone(globalThis.__page.active);
            if (path.startsWith('/api/agent/pending')) return { pending: [] };
            if (path in globalThis.__answers) return structuredClone(globalThis.__answers[path]);
            throw new Error('offline');
          },
          post: (path, body) => globalThis.__page.post(path, body), put: none, patch: none, del: none, delete: none,
        };
        export function onEvent(handler, onStatus) { globalThis.__page.events = { handler, onStatus }; return () => {}; }
        export async function streamPost(path, body, onFrame) {
          globalThis.__page.attachCalls.push({ path, body });
          if (path !== '/api/chat/attach') return globalThis.__page.stream(body, onFrame);
          const reply = globalThis.__page.replies[body.requestId];
          if (!reply) throw new ApiError('{"error":"There is no turn to take over.","code":"no-turn"}', 404);
          await reply(onFrame);
        }` }));
    },
  };
  const store = await bundle('../src/lib/store.ts', [mockClient]);
  Object.assign(store.bootstrapTiming, { timeoutMs: 2000, tries: 1, backoffMs: 10 });
  return { store, fake, page };
}

const until = async (check, what, page) => { for (let i = 0; i < 300; i++) { if (check()) return; await new Promise((r) => setTimeout(r, 10)); } assert.fail(`timed out waiting for ${what} (attach calls: ${JSON.stringify(page?.attachCalls)})`); };

test('a chat-wake event from the host adds the reply the agent wrote by itself as a new message', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wake-ui-'));
  const chatStore = createChatStore({ dir });
  let rig;
  try {
    await chatStore.save('s_bg', JSON.stringify(answeredChat('s_bg')));
    rig = await pageOn(chatStore, { replies: { 'wake-1': wakeReply('wake-1', 'The job finished: 12 tests pass.') } });
    const { store, page } = rig;
    await store.bootstrap();
    assert.equal(store.getState().connection, 'live');
    const messages = () => store.getState().sessions.find((s) => s.id === 's_bg').messages;
    assert.equal(messages().length, 2);

    page.events.handler({ event: 'chat-wake', data: { chatId: 's_bg', requestId: 'wake-1' } });
    await until(() => messages().length === 3 && messages().at(-1).streaming === false, 'the new reply', page);
    assert.deepEqual(page.attachCalls.map((c) => c.body), [{ sessionId: 's_bg', requestId: 'wake-1' }]);
    assert.equal(messages()[1].content, 'Started the job in the background.', 'the reply before is untouched');
    assert.equal(messages().at(-1).role, 'assistant');
    assert.equal(messages().at(-1).content, 'The job finished: 12 tests pass.');
    assert.equal(messages().at(-1).requestId, 'wake-1');
    // the other small event of the host: a damaged file. What was rescued from it (runs) is never called missing
    const said = [{ runs: 2 }, { rest: 'part' }, { rest: 'again' }, { rest: 'copy' }, {}].map((more) => { page.events.handler({ event: 'file-notice', data: { kind: 'damaged', file: 'runs.sqlite', kept: 'runs.sqlite.damaged-1', ...more } }); return store.useStore((x) => x.toasts).findLast((x) => x.title === 'A damaged file was set aside'); });
    assert.deepEqual(said.map((x) => /goes on with everything that could still be read\..*: 2\.$/.test(x.body) ? 'rescued' : /with what could still be read; the rest is missing now/.test(x.body) ? 'part' : /built it again/.test(x.body) ? 'again' : /goes on with another copy of it\.$/.test(x.body) ? 'copy' : /goes on without it\./.test(x.body) ? 'without' : x.body), ['rescued', 'part', 'again', 'copy', 'without']);
  } finally {
    try {
      await rig?.store.flushSessions();
      await drainChatStore(chatStore);
    } finally {
      rig?.fake.restore();
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

test('a reply for a chat that is not open, told by an event or found when the page loads, stands in that chat when it is opened', async () => {
  for (const how of ['event', 'load']) {
    const dir = mkdtempSync(join(tmpdir(), 'strata-wake-ui-')), chatStore = await openChatStore({ dir, privateDir: () => {} });   // the library of the app: it lists a chat as a row
    let rig;
    try {
      await chatStore.save('s_bg', JSON.stringify(answeredChat('s_bg')));
      await chatStore.save('s_open', JSON.stringify(answeredChat('s_open', { at: '2026-11-12T10:00:05.000Z' })).replace('2026-11-11T10:01:00.000Z', '2026-11-12T10:01:00.000Z'));
      rig = await pageOn(chatStore, { active: { turns: [], woken: how === 'load' ? [{ chatId: 's_bg', requestId: 'wake-1' }] : [] }, replies: { 'wake-1': wakeReply('wake-1', 'The job finished: 12 tests pass.') } });
      const { store, page } = rig, row = () => store.getState().sessions.find((s) => s.id === 's_bg'), all = () => row().messages.map((m) => m.content);
      await store.bootstrap();
      if (how === 'event') { assert.ok(row().summary, 'the page holds only the row of this chat'); page.events.handler({ event: 'chat-wake', data: { chatId: 's_bg', requestId: 'wake-1' } }); }
      await until(() => page.attachCalls.length === 1, 'the page asks for the reply', page);
      store.selectSession('s_bg'); await until(() => !row().summary && all().includes('The job finished: 12 tests pass.'), 'the reply in the opened chat', page);
      assert.deepEqual(all(), ['run the tests in the background', 'Started the job in the background.', 'The job finished: 12 tests pass.']);
    } finally {
      try { await rig?.store.flushSessions(); await chatStore.close(); } finally { rig?.fake.restore(); rmSync(dir, { recursive: true, force: true }); }
    }
  }
});

test('a reply the agent began while the event stream was down is asked for when the stream comes back', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wake-ui-'));
  const chatStore = createChatStore({ dir });
  let rig;
  try {
    await chatStore.save('s_bg', JSON.stringify(answeredChat('s_bg')));
    rig = await pageOn(chatStore, { replies: { 'wake-2': wakeReply('wake-2', 'The build finished without errors.') } });
    const { store, page } = rig;
    await store.bootstrap();
    const messages = () => store.getState().sessions.find((s) => s.id === 's_bg').messages;
    assert.equal(page.attachCalls.length, 0, 'nothing to take over at first');

    // The stream drops; the host announces the wake to no one, and holds the finished reply.
    page.events.onStatus('offline');
    page.active = { turns: [], woken: [{ chatId: 's_bg', requestId: 'wake-2' }] };
    page.events.onStatus('live');

    await until(() => messages().length === 3 && messages().at(-1).streaming === false, 'the reply after the reconnect', page);
    assert.deepEqual(page.attachCalls.map((c) => c.body), [{ sessionId: 's_bg', requestId: 'wake-2' }]);
    assert.equal(messages().at(-1).content, 'The build finished without errors.');
    assert.equal(messages()[1].content, 'Started the job in the background.');
  } finally {
    try {
      await rig?.store.flushSessions();
      await drainChatStore(chatStore);
    } finally {
      rig?.fake.restore();
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

test('a page that loads while such a turn runs shows it as a new reply; one it already started goes on in the same reply', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-wake-ui-'));
  const chatStore = createChatStore({ dir });
  let rig;
  try {
    await chatStore.save('s_new', JSON.stringify(answeredChat('s_new')));
    // This page had already begun the wake reply before it reloaded: the last reply carries its request id.
    const begun = answeredChat('s_old');
    begun.messages.push({ id: 's_old-w', role: 'assistant', content: 'The job fin', at: '2026-11-11T10:02:00.000Z', requestId: 'wake-old', streaming: false });
    await chatStore.save('s_old', JSON.stringify(begun));
    rig = await pageOn(chatStore, {
      active: { turns: [{ chatId: 's_new', requestId: 'wake-new', wake: true }, { chatId: 's_old', requestId: 'wake-old', wake: true }] },
      replies: { 'wake-new': wakeReply('wake-new', 'The job finished: 3 files changed.'), 'wake-old': wakeReply('wake-old', 'The job finished: 7 warnings.') },
    });
    const { store, page } = rig;
    await store.bootstrap();
    const messages = (id) => store.getState().sessions.find((s) => s.id === id).messages;

    await until(() => messages('s_new').at(-1).content === 'The job finished: 3 files changed.' && !messages('s_new').at(-1).streaming, 'the new reply', page);
    assert.equal(messages('s_new').length, 3, 'a new reply, not the end of the one before');
    assert.equal(messages('s_new')[1].content, 'Started the job in the background.');

    await until(() => messages('s_old').at(-1).content === 'The job finished: 7 warnings.' && !messages('s_old').at(-1).streaming, 'the begun reply', page);
    assert.equal(messages('s_old').length, 3, 'the reply it had begun goes on, nothing added');
    assert.equal(messages('s_old').at(-1).id, 's_old-w');

    assert.deepEqual(page.attachCalls.map((c) => c.body).sort((a, b) => a.sessionId.localeCompare(b.sessionId)),
      [{ sessionId: 's_new', requestId: 'wake-new' }, { sessionId: 's_old', requestId: 'wake-old' }]);
  } finally {
    try {
      await rig?.store.flushSessions();
      await drainChatStore(chatStore);
    } finally {
      rig?.fake.restore();
      rmSync(dir, { recursive: true, force: true });
    }
  }
});

/** A page with one chat in Bypass (without `heard`: as its file has it, and the host has said nothing of its mode). `sends(onFrame, body)` plays the reply to a message, `changes(body)` answers a change of the mode; `asked` are these changes. */
async function modePage(t, { sends = () => {}, changes = takes, replies = {}, heard = true } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-mode-ui-')), chatStore = createChatStore({ dir }), asked = []; let ready = false;
  await chatStore.save('s_mode', JSON.stringify(answeredChat('s_mode')));
  const { store, fake, page } = await pageOn(chatStore, { replies,
    stream: (body, onFrame) => { const sent = JSON.parse(JSON.stringify(body)); page.sent.push(sent); return sends(f => onFrame({ requestId: body.requestId, ...f }), sent); },
    post: async (path, body) => { if (path !== '/api/chat/mode') return path === '/api/chat/stop' ? { stopped: true } : {}; asked.push(body); return ready ? changes(body, asked.length) : takes(body); },
    answers: { '/api/model-providers': { catalog: [], connections: [{ id: 'c1', name: 'S', models: [{ id: 'm1', name: 'M', contextMax: 64000 }] }] } } });
  page.sent = []; Object.assign(store.modeWaits ?? {}, { again: 20, most: 60, warn: 150 });
  t.after(async () => { try { await store.flushSessions(); await drainChatStore(chatStore); } finally { fake.restore(); rmSync(dir, { recursive: true, force: true }); } });
  await store.bootstrap(); await until(() => store.getState().providers, 'the list of API models'); store.selectSession('s_mode'); store.selectRemoteModel({ connectionId: 'c1', modelId: 'm1' });
  assert.ok(store.getState().remoteModel, 'a model answers');
  if (heard) store.setChatPreferences('s_mode', { mode: 'bypass' }); await pause(5); if (heard) assert.deepEqual(asked.splice(0).map(b => [b.sessionId, b.mode]), [['s_mode', 'bypass']], 'an idle chat: the host is told at once'); ready = true;
  const later = () => { let go; const p = new Promise(r => { go = r; }); return Object.assign(p, { go }); };
  return { store, page, asked, later, chats: chatStore, chat: () => store.getState().sessions.find(s => s.id === 's_mode'), shows: () => store.getState().sessions.find(s => s.id === 's_mode').preferences.mode, pick: mode => store.setChatPreferences('s_mode', { mode }),
    said: () => store.getState().toasts.filter(x => !x.leaving).map(x => [x.title, x.body].filter(Boolean).join(': ')), hears: (mode, n, why) => page.events.handler({ event: 'chat-mode', data: { chatId: 's_mode', mode, n, why } }), saved: async () => JSON.parse(await chatStore.read('s_mode')).session,
    wake: requestId => page.events.handler({ event: 'chat-wake', data: { chatId: 's_mode', requestId } }), idle: () => until(() => !store.liveChatIds().length, 'the end of the reply', page) };
}
const takes = b => ({ applied: true, mode: b.mode, n: b.n });
const pause = ms => new Promise(r => setTimeout(r, ms)), lost = () => { throw new TypeError('Failed to fetch'); };
const BEGINS = { type: 'start', model: 'm', contextMax: 8192, agent: true, sessionId: 'sess-1', mode: 'bypass', pick: { mode: 'bypass', n: 1 }, skills: [] }, ENDS = { type: 'done', tokensIn: 1, tokensOut: 1, durationMs: 5, usageSource: 'reported' };
const UNSURE = 'Could not confirm the permission change';

for (const [moment, during] of [['while the chat is idle', null], ['while the event stream is away', p => p.page.events.onStatus('offline')], ['while a reply is starting', 'starts'], ['while a reply runs', 'runs']])
  test(`a mode is picked ${moment}, and the call is lost three times: the page shows it at once, sends it again until the host answers, and says so only when that takes long`, async t => {
    let go, end; const p = await modePage(t, { changes: (b, n) => { p.hears(b.mode, b.n); return n < 4 ? lost() : takes(b); }, sends: async on => { await go; on(BEGINS); await end; on(ENDS); } }); go = p.later(); end = p.later();
    let sent; if (typeof during === 'string') { sent = p.store.sendMessage('write it', { target: 's_mode' }); await until(() => p.page.sent.length, 'the message', p.page); if (during === 'runs') { go.go(); await pause(10); } } else during?.(p);
    p.pick('plan'); assert.equal(p.shows(), 'plan'); await until(() => p.asked.length === 3, 'it is sent again', p.page); go.go(); await pause(5);
    assert.equal(p.shows(), 'plan', 'the first frame of a reply in Bypass does not hide the pick');
    await until(() => p.asked.length === 4 && !p.said().length, 'the answer', p.page); assert.equal(new Set(p.asked.map(b => `${b.mode} ${b.n}`)).size, 1, 'always the same pick'); assert.ok(p.asked[0].n > 0);
    await pause(100); assert.deepEqual([p.asked.length, p.shows()], [4, 'plan'], 'answered: it is not sent any more'); end.go(); await sent;
  });

test('the host is away for long: the person is told, the words stay until it has answered, and a newer pick takes the place of the old one', async t => {
  let away = true; const p = await modePage(t, { changes: b => (away ? lost() : takes(b)) });
  p.pick('plan'); await until(() => p.said().includes(UNSURE), 'the words', p.page); p.pick('manual'); await pause(120); const old = p.asked.filter(b => b.mode === 'plan').length; await pause(120);
  assert.equal(p.asked.filter(b => b.mode === 'plan').length, old, 'the old pick is not sent any more'); assert.ok(p.asked.at(-1).n > p.asked[0].n);
  p.store.releaseToast(p.store.getState().toasts.at(-1).id); for (const x of ['one', 'two', 'three']) p.store.pushToast('info', x); await pause(5600);
  assert.ok(p.said().includes(UNSURE), 'longer than any other notice, also when three others came and the pointer was over it'); away = false; await until(() => !p.said().includes(UNSURE), 'the answer', p.page); assert.equal(p.shows(), 'manual');
});

test('the host says no: the page shows the mode of the host again and says why; without a word about the mode it is the one before', async t => {
  let mode; const p = await modePage(t, { changes: b => p.page.refuse(409, { error: 'The rules changed.', ...(mode ? { mode, n: b.n + 1 } : {}) }) });
  for (mode of ['manual', undefined]) { p.pick('plan'); assert.equal(p.shows(), 'plan'); await until(() => p.said().length, 'why', p.page); assert.deepEqual([p.shows(), p.said()], ['manual', ['Read only could not be set. The chat “Chat s_mode” is in Ask first again.: The rules changed.']]); for (const x of p.store.getState().toasts) p.store.dismissToast(x.id); }
  await pause(60); assert.equal(p.asked.length, 2, 'a no is an answer');
});

test('a pick waits while a reply runs, the reply ends, and a second pick waits: the words of the first one go with it, and none stay behind the answer', async t => {
  let end, away = true; const p = await modePage(t, { sends: async on => { on(BEGINS); await end; on(ENDS); }, changes: b => (away ? lost() : takes(b)) }); end = p.later(); const sent = p.store.sendMessage('write it', { target: 's_mode' }); await until(() => p.page.sent.length, 'the message', p.page);
  p.pick('plan'); await until(() => p.said().length, 'the words', p.page); assert.match(p.said()[0], /Press Stop to end it/); end.go(); await sent; await p.idle(); p.pick('manual'); await until(() => p.said().includes(UNSURE), 'the new words', p.page); assert.deepEqual(p.said(), [UNSURE]);
  away = false; await until(() => !p.said().length, 'the answer', p.page); assert.equal(p.shows(), 'manual');
});

test('picks wait in two chats: the words stay until both are answered', async t => {
  const away = new Set(['s_mode', 's_two']), p = await modePage(t, { changes: b => (away.has(b.sessionId) ? lost() : takes(b)) }), n = p.asked.length; await p.chats.save('s_two', JSON.stringify(answeredChat('s_two'))); await p.store.applyChatChange('s_two', 1, false);
  p.pick('plan'); p.store.setChatPreferences('s_two', { mode: 'plan' }); await until(() => p.said().length, 'the words', p.page); assert.deepEqual([p.said(), new Set(p.asked.slice(n).map(b => b.sessionId)).size], [[UNSURE], 2]);
  away.delete('s_mode'); await pause(200); assert.deepEqual(p.said(), [UNSURE], 'the other one still waits'); away.clear(); await until(() => !p.said().length, 'both answers', p.page);
});

test('the mode of a message cannot be set, so the host does not begin it: the person reads that, and the words are kept for the box; those of a loop or a plan are not, and files stay in the chat', async t => {
  const why = 'Read only could not be set, so your message was not sent.', p = await modePage(t, { sends: on => on({ type: 'error', code: 'mode-unavailable', message: why }) }), said = () => p.chat().messages.slice(2).map(m => m.error ?? m.content), { length } = p.chat().messages; assert.equal(length, 2);
  await p.store.sendMessage('write it', { target: 's_mode' }); const box = p.chat().waitingInputs; assert.deepEqual([said(), box.map(m => [m.text, m.back])], [[why], [['write it', true]]]);
  const files = [{ id: 'f1', name: 'a.txt', size: 1, kind: 'text' }]; for (const more of [{ fromLoop: true }, { approvedPlan: 'p1' }, { attachments: files, promptOffset: 0 }]) await p.store.sendMessage('more', { target: 's_mode', ...more });
  assert.deepEqual([said(), p.chat().waitingInputs], [[why, 'more', why, 'more', why, 'more', why], box]);
});

test('a fourth notice comes while a pick waits: a notice with a button stays, the words that wait go before it, and one that is leaving goes first', async t => {
  let away = true; const p = await modePage(t, { changes: b => (away ? lost() : takes(b)) }), undo = title => p.store.pushToast('info', title, undefined, { label: 'Undo', run() {} }), there = () => p.store.getState().toasts.map(x => x.title);
  undo('one'); p.pick('plan'); await until(() => p.said().includes(UNSURE), 'the words', p.page); undo('two'); p.store.pushToast('info', 'Copied'); assert.deepEqual(there(), ['one', 'two', 'Copied']);
  undo('three'); p.store.dismissToast(p.store.getState().toasts[1].id); p.store.pushToast('info', 'Saved'); assert.deepEqual(there(), ['one', 'three', 'Saved']); away = false; await pause(100);
});

for (const to of ['another chat', 'the settings']) test(`a pick is refused after the person has gone to ${to}: the words name the chat they are about`, async t => {
  let no; const p = await modePage(t, { changes: b => (b.sessionId === 's_mode' ? no : takes(b)) }); no = p.later(); p.pick('plan'); await pause(5); if (to === 'the settings') p.store.go('settings'); else p.store.setChatPreferences(p.store.newSession().id, { mode: 'plan' });
  no.go(p.page.refuse(409, { error: 'The rules changed.', mode: 'bypass', n: p.asked[0].n + 1 })); await until(() => p.said().length, 'why', p.page); assert.deepEqual([p.said(), p.shows()], [['Read only could not be set. The chat “Chat s_mode” is in Auto again.: The rules changed.'], 'bypass']);
});

test('the mode that the chat has already is picked again and refused: the words name no other mode', async t => {
  const p = await modePage(t, { changes: b => p.page.refuse(409, { error: 'The rules changed.', mode: 'plan', n: b.n + 1 }) }); p.hears('plan', Date.now() + 10); p.pick('plan'); await until(() => p.said().length, 'why', p.page); assert.deepEqual([p.said(), p.shows()], [[UNSURE + ': The rules changed.'], 'plan']);
});

test('a pick waits while another window has the running reply: the person hears of that reply too', async t => {
  let away = true; const p = await modePage(t, { changes: b => (away ? lost() : takes(b)) }); await p.store.flushSessions(); const file = await p.saved(); file.messages.at(-1).streaming = true; const { rev } = await p.chats.save('s_mode', JSON.stringify(file), { baseRev: JSON.parse(await p.chats.read('s_mode')).rev }); await p.store.applyChatChange('s_mode', rev, false); assert.equal(p.chat().messages.at(-1).streaming, true);
  p.pick('plan'); await until(() => p.said().length, 'the words', p.page); assert.match(p.said()[0], /a running reply goes on in the mode before/); away = false; await until(() => !p.said().length, 'the answer', p.page);
});

test('two picks, and the answers come in the wrong order: the last pick stays, and its number is the greater one', async t => {
  const told = []; const p = await modePage(t, { changes: b => new Promise(ok => told.push(() => ok({ applied: true, mode: b.mode, n: b.n }))) });
  p.pick('manual'); p.pick('plan'); await until(() => told.length === 2, 'both calls', p.page); told[1](); await pause(5); told[0](); await pause(5);
  assert.deepEqual([p.shows(), p.asked[1].n > p.asked[0].n], ['plan', true]);
});

test('another window picked: every page shows the newest word of the host, an older one that comes late changes nothing, and a pick here is newer', async t => {
  const p = await modePage(t), n = Date.now() + 5000;
  p.hears('plan', n); assert.equal(p.shows(), 'plan'); p.hears('bypass', n - 1); assert.equal(p.shows(), 'plan'); p.pick('manual'); await pause(5);
  assert.ok(p.asked.at(-1).n > n, 'also when the clock of the other one goes ahead'); assert.equal(p.shows(), 'manual');
});

test('the file of a chat is older than the word of the host: the chat is shown in the mode of the host when it is opened, when another window has saved it, and when it is new here', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-mode-file-')), chatStore = await openChatStore({ dir, privateDir: () => {} }), file = (id, day) => JSON.stringify({ ...answeredChat(id), updatedAt: `2026-11-${day}T10:01:00.000Z`, preferences: { mode: 'bypass' } });
  await chatStore.save('s_open', file('s_open', 12)); await chatStore.save('s_row', file('s_row', 11)); const { store, fake, page } = await pageOn(chatStore, {});
  t.after(async () => { try { await store.flushSessions(); await chatStore.close(); } finally { fake.restore(); rmSync(dir, { recursive: true, force: true }); } });
  await store.bootstrap(); const chat = id => store.getState().sessions.find(s => s.id === id); assert.ok(chat('s_row').summary, 'the page holds only the row');
  for (const chatId of ['s_row', 's_new']) page.events.handler({ event: 'chat-mode', data: { chatId, mode: 'plan', n: 5 } }); assert.equal(chat('s_row').preferences.mode, 'plan');
  store.selectSession('s_row'); await until(() => !chat('s_row').summary, 'the whole chat', page); assert.equal(chat('s_row').preferences.mode, 'plan');
  const { rev } = await chatStore.save('s_row', file('s_row', 13), { baseRev: JSON.parse(await chatStore.read('s_row')).rev }); await store.applyChatChange('s_row', rev, false); assert.deepEqual([chat('s_row').updatedAt.slice(8, 10), chat('s_row').preferences.mode], ['13', 'plan']);
  await chatStore.save('s_new', file('s_new', 14)); await store.applyChatChange('s_new', 1, false); assert.equal(chat('s_new').preferences.mode, 'plan');
});

test('a window that was away hears the modes with the list of running answers', async t => {
  const p = await modePage(t); p.page.events.onStatus('offline'); p.page.active = { turns: [], woken: [], modes: [{ chatId: 's_mode', mode: 'plan', n: Date.now() + 1000 }] };
  p.page.events.onStatus('live'); await until(() => p.shows() === 'plan', 'the mode', p.page); assert.equal(p.asked.length, 0, 'it says nothing itself');
});

test('a message takes the mode that the page shows when it really leaves, with the number of the pick', async t => {
  const p = await modePage(t, { sends: on => { on({ ...BEGINS, mode: 'plan' }); on(ENDS); } }), stream = p.page.stream;
  p.page.stream = async (body, on) => { p.pick('plan'); await pause(5); return stream(body, on); };   // the page waits here for its event stream
  await p.store.sendMessage('write it', { target: 's_mode' }); assert.deepEqual([p.page.sent[0].mode, p.page.sent[0].modeN], ['plan', p.asked[0].n]);
});

test('an approved plan of a Read only chat begins with Ask first: this is newer than the pick, although the host has not answered that one', async t => {
  const p = await modePage(t, { changes: () => lost(), sends: (on, body) => { on({ ...BEGINS, mode: body.mode }); on(ENDS); } });
  p.pick('plan'); await until(() => p.said().length, 'the words', p.page); await p.store.sendMessage('do the plan', { target: 's_mode', approvedPlan: 'p1' }); const { length } = p.asked; await pause(80); assert.deepEqual(p.said(), [], 'the words go with the pick');
  assert.deepEqual([p.page.sent[0].mode, p.shows(), p.asked.length], ['manual', 'manual', length]); assert.ok(p.page.sent[0].modeN > p.asked[0].n);
});

test('the first frame of a reply brings the word of the host with its number: a page that did not hear of it shows it; the mode that the reply still works in, and an older word, change nothing', async t => {
  let end; const n = Date.now() + 5000, live = (requestId, more) => async on => { on({ ...BEGINS, requestId, resumed: true, follower: false, ...more }); await end; on(ENDS); };
  const p = await modePage(t, { sends: on => { on(BEGINS); on(ENDS); }, replies: { a: live('a', { pick: { mode: 'plan', n } }), b: live('b', { pick: { mode: 'manual', n: n - 1 } }), c: live('c', { pick: undefined }) } });
  for (const id of ['a', 'b', 'c']) { end = p.later(); p.wake(id); await until(() => p.store.liveChatIds().length && p.chat().messages.at(-1).requestId === id, 'the reply', p.page); await pause(10); assert.equal(p.shows(), 'plan', id); end.go(); await p.idle(); }
  await p.store.sendMessage('go on', { target: 's_mode' }); assert.deepEqual([p.page.sent[0].mode, p.page.sent[0].modeN], ['plan', n], 'its next message does not bring Auto back');
});

test('the host has the pick and tells it, but the Harness does not take it: the pick stays open, the person hears of it, with Stop, and then why it could not be, once, whichever word comes first', async t => {
  for (const first of ['event', 'answer', 'list']) {
    let end, no; const p = await modePage(t, { sends: async on => { on(BEGINS); await end; on(ENDS); }, changes: b => { p.hears(b.mode, b.n); return no; } }); end = p.later(); no = p.later(); const why = 'The rules changed.';
    const sent = p.store.sendMessage('write it', { target: 's_mode' }); await until(() => p.page.sent.length, 'the message', p.page); p.pick('plan'); await pause(60); assert.deepEqual([p.shows(), p.said()], ['plan', []]);
    await until(() => p.said().length, 'the words', p.page); assert.deepEqual(p.said(), [UNSURE + ': Until then a running reply goes on in the mode before. Press Stop to end it.']);
    const back = { mode: 'bypass', n: p.asked[0].n + 1, why }, told = [`Read only could not be set. The chat “Chat s_mode” is in Auto again.: ${why}`];
    if (first === 'event') { p.hears(back.mode, back.n, why); assert.deepEqual([p.shows(), p.said()], ['bypass', told], 'at once'); }
    if (first === 'list') { p.page.active = { turns: [], woken: [], modes: [{ chatId: 's_mode', ...back }] }; p.page.events.onStatus('offline'); p.page.events.onStatus('live'); await until(() => p.shows() === 'bypass', 'the list', p.page); assert.deepEqual(p.said(), told); }
    no.go(p.page.refuse(409, { error: why, ...back })); await pause(60); p.hears(back.mode, back.n, why); assert.deepEqual([p.shows(), p.said(), p.asked.length], ['bypass', told, 1], first);
    end.go(); await sent; await p.store.flushSessions(); assert.equal((await p.saved()).preferences.mode, 'bypass', 'the window that picked saves it');
  }
});

test('the call was lost, and when it is sent again the pick is given back already: the answer says why', async t => {
  let go; const p = await modePage(t, { changes: async (b, n) => { if (n < 2) lost(); await go; return { applied: true, mode: 'bypass', n: b.n + 1, why: 'The rules changed.' }; } }); go = p.later();
  p.pick('plan'); await p.store.flushSessions(); assert.equal((await p.saved()).preferences.mode, 'plan'); go.go();
  await until(() => p.shows() === 'bypass', 'the answer', p.page); assert.deepEqual([p.asked.length, p.said()], [2, ['Read only could not be set. The chat “Chat s_mode” is in Auto again.: The rules changed.']]);
  await p.store.flushSessions(); assert.equal((await p.saved()).preferences.mode, 'bypass', 'the window that picked saves it');
});

test('the call of a pick is lost, and the next pick is refused without a word about the mode: the page shows what the host has, not the pick that it never got', async t => {
  let heard = false; const p = await modePage(t, { changes: (b, n) => { if (n > 1) return p.page.refuse(403, { error: 'Reload the Strata page and try again.' }); if (heard) p.hears(b.mode, b.n); lost(); } });
  p.pick('plan'); await pause(3); p.pick('manual'); await until(() => p.said().length, 'why', p.page); assert.equal(p.shows(), 'bypass'); assert.match(p.said()[0], /^Ask first could not be set\. The chat “Chat s_mode” is in Auto again\./);
  heard = true; p.asked.length = 0; await pause(5); p.pick('plan'); await pause(3); p.pick('manual'); await pause(20); assert.equal(p.shows(), 'plan', 'here it got the first one: only the answer was lost');
});

test('the first pick of a chat of which the host has said nothing yet is refused without a word about the mode: the page goes back to the mode it showed', async t => {
  const p = await modePage(t, { heard: false, changes: () => p.page.refuse(403, { error: 'Reload the Strata page and try again.' }) });
  p.pick('plan'); assert.equal(p.shows(), 'plan'); await until(() => p.said().length, 'why', p.page); assert.deepEqual([p.shows(), p.said()], ['manual', ['Read only could not be set. The chat “Chat s_mode” is in Ask first again.: Reload the Strata page and try again.']]);
});

test('a chat is deleted in another window while a pick waits for its answer: the words go, and nothing is sent any more', async t => {
  const p = await modePage(t, { changes: () => lost() }); p.pick('plan'); await p.store.flushSessions(); await until(() => p.said().length, 'the words', p.page);
  await p.store.applyChatChange('s_mode', null, true); assert.equal(p.chat(), undefined); await until(() => !p.said().length, 'the words are gone', p.page); const { length } = p.asked; await pause(100); assert.equal(p.asked.length, length);
});

test('a pick is refused after a newer one was made: it says nothing', async t => {
  let no; const p = await modePage(t, { changes: (b, n) => (n < 2 ? no : takes(b)) }); no = p.later();
  p.pick('plan'); p.pick('manual'); await pause(10); no.go(p.page.refuse(409, { error: 'The rules changed.', mode: 'manual', n: p.asked[1].n })); await pause(30); assert.deepEqual([p.shows(), p.said()], ['manual', []]);
});

test('the word of the host comes while this window has something unsaved of the chat: both are saved', async t => {
  const p = await modePage(t); await p.store.flushSessions(); p.store.renameSession('s_mode', 'My name for it'); p.hears('plan', Date.now() + 5000); await p.store.flushSessions();
  const { title, preferences } = await p.saved(); assert.deepEqual([title, preferences.mode], ['My name for it', 'plan']);
});

test('Chat only: the host hears it by its name; an agent that works keeps its tools, so there it is refused in every window', async t => {
  let end; const p = await modePage(t, { sends: async on => { on(BEGINS); await end; on(ENDS); }, replies: { own: on => { on({ ...BEGINS, mode: 'plan', requestId: 'own', resumed: true, follower: false }); on(ENDS); } } }); end = p.later();
  p.pick('chat'); await pause(5); assert.deepEqual([p.asked.map(b => b.mode), p.shows()], [['chat'], 'chat']);
  p.wake('own'); await until(() => p.chat().messages.at(-1).requestId === 'own', 'a command ended', p.page); await p.idle(); assert.equal(p.shows(), 'chat', 'it is Plan for the agent'); p.pick('bypass'); await pause(5);
  const sent = p.store.sendMessage('write it', { target: 's_mode' }); await until(() => p.page.sent.length, 'the message', p.page); p.pick('chat');
  assert.deepEqual([p.shows(), p.asked.length, p.said()], ['bypass', 2, ['Stop this reply or wait for it to finish before switching to Chat only.']]); end.go(); await sent;
});
