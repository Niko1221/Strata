// The places of the page that draw a sentence of the app: the real components and the real store, in another language than English.
// (words.test.mjs has the words themselves and the host's side.)
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createChatStore, drainChatStore } from '../server/chat-store.mjs';
import { legacySummary } from '../server/chat-sql.mjs';
import { plainAgentFailure } from '../server/agent/agent-bridge.mjs';
import { line, says } from '../server/agent/say.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const root = fileURLToPath(new URL('..', import.meta.url)), LANGS = ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const CLIENT = `
export class ApiError extends Error { constructor(m, status) { super(m); this.status = status; } }
const none = async () => { throw new Error('offline'); };
export const api = { get: async path => { if (path === '/api/chat/active') return { turns: [], woken: [] }; throw new Error('offline'); }, post: none, put: none, patch: none, del: none, delete: none };
export function onEvent() { return () => {}; }
export async function streamPost(path, body, onFrame) { return globalThis.__stream(body, onFrame); }`;
// These draw the sentences, and their files do not give them out.
const INNER = { 'Chat.tsx': 'MessageView', 'ChatVersions.tsx': 'Preview', 'TaskBoard.tsx': 'reasonText' };
const plugins = [{ name: 'page', setup(b) {
  b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client', namespace: 'mock' }));
  b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: CLIENT }));
  b.onLoad({ filter: /[\\/](Chat|ChatVersions|TaskBoard)\.tsx$/ }, ({ path }) => ({ loader: 'tsx', contents: `${readFileSync(path, 'utf8')}\nexport { ${INNER[path.split(/[\\/]/).at(-1)]} };` }));
} }];
const { outputFiles } = await build({ stdin: { resolveDir: root, contents: `
import React from 'react'; import { renderToStaticMarkup } from 'react-dom/server';
import { MessageView } from './src/screens/Chat'; import { Preview } from './src/components/ChatVersions';
const html = node => renderToStaticMarkup(node).replace(/&#x27;/g, "'").replace(/&quot;/g, '"');
export const drawMessage = message => html(React.createElement(MessageView, { message, isLast: true }));
export const drawVersion = chat => html(React.createElement(Preview, { label: 'x', chat }));
export { reasonText } from './src/components/TaskBoard'; export { goalStatusText } from './src/components/GoalBar';
export { boardCards } from './src/lib/board'; export { chatHandoverMessage, taskHandoverMessage } from './src/lib/task-handover';
export { tr, setTranslationLanguage } from './src/lib/i18n'; export * from './src/lib/store';` },
  bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', logLevel: 'silent', plugins, external: ['react', 'react-dom', 'pdfjs-dist'], loader: { '.json': 'json', '.css': 'empty' } });

const classes = { toggle() {}, add() {}, remove() {}, contains: () => false }, element = () => ({ dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: classes, setAttribute() {}, removeAttribute() {}, append() {}, addEventListener() {} });
globalThis.window ??= globalThis; globalThis.addEventListener ??= () => {}; globalThis.removeEventListener ??= () => {}; globalThis.dispatchEvent ??= () => true;
globalThis.document ??= { addEventListener() {}, removeEventListener() {}, createElement: element, querySelector: () => null, querySelectorAll: () => [], hasFocus: () => true, visibilityState: 'visible', body: element(), documentElement: element() };
globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
globalThis.location ??= { hash: '' }; globalThis.history ??= { replaceState() {}, pushState() {} };
const kept = new Map();
globalThis.localStorage = { get length() { return kept.size; }, key: i => [...kept.keys()][i] ?? null, getItem: k => kept.get(k) ?? null, setItem: (k, v) => { kept.set(k, v); }, removeItem: k => { kept.delete(k); } };
const mod = { exports: {} };
new Function('require', 'module', 'exports', outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
const P = mod.exports, { tr } = P;
const inEvery = async run => { try { for (const l of LANGS) { await P.setTranslationLanguage(l); await run(l); } } finally { await P.setTranslationLanguage('en'); } };

const PAUSED = 'The goal is paused. Type /goal resume to go on.', end = says([line(PAUSED)], { mark: '*' }), at = '2026-12-01T10:00:00.000Z';
const answer = more => ({ id: 'a', role: 'assistant', at, content: 'Two of three are done.' + end.text, appLines: end.said, goalEnd: 'paused', ...more });
const chat = (id, more) => ({ id, title: 'T ' + id, createdAt: at, updatedAt: at, tokensIn: 0, tokensOut: 0, messages: [{ id: 'u', role: 'user', content: 'go on', at }, answer(more)] });

test('a reply in the chat: its sentences and its work log', async () => {
  const words = ['Working on the goal…', 'Paint the gate — started', 'Writing the answer…'];
  const activity = words.map((text, i) => ({ text, at: i * 1000 }));
  await inEvery(l => {
    const html = P.drawMessage(answer({ activity }));
    assert.match(html, /Two of three are done\./); assert.doesNotMatch(html, /goal is paused/, l); assert.match(html, /\/goal resume/, l);
    assert.doesNotMatch(html, /Working on|— started|Writing the/, l); assert.match(html, /Paint the gate — /, l);
    const pieces = P.drawMessage(answer({ blocks: [{ kind: 'text', text: 'Two of three are done.' }, { kind: 'group', id: 'g', closed: true, line: 'Looked at 2 files', files: [] }, { kind: 'text', text: end.text }] }));
    assert.doesNotMatch(pieces, /goal is paused/, l);
  });
});

test('an older version of a chat, and the bar of a goal that is stuck', async () => {
  const key = 'The model gave an error.';
  await inEvery(l => {
    const html = P.drawVersion(chat('v')); assert.match(html, /Two of three/); assert.doesNotMatch(html, /goal is paused/, l);
    assert.equal(P.goalStatusText({ phase: 'blocked', blocked: key, blockedKey: key }), tr(key)); assert.notEqual(tr(key), key, l);
  });
});

test('the task board says why a chat failed, also with a sentence that no rule of plainFailure knows', async () => {
  const why = plainAgentFailure('did not accept the message');
  const [card] = P.boardCards({ tasks: [], sessions: [chat('b', { goalEnd: undefined, error: why })], liveChats: [], loopChats: [], pending: null, activeSession: null, now: Date.parse(at) + 60_000 }).columns.attention;
  assert.equal(P.reasonText(card), why);
  await inEvery(l => { assert.notEqual(P.reasonText(card), why, l); assert.equal(P.reasonText(card), tr(why), l); });
});

test('the line of a chat on the board, from the row of the host and of a page that put the chat out of its memory', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'words-drawn-')), chats = createChatStore({ dir }), fake = installFakeHostFetch(chats), now = Date.parse(at) + 60_000;
  t.after(async () => { await P.flushSessions(); await drainChatStore(chats); fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  const list = chats.list.bind(chats); chats.list = () => ({ ...list(), incremental: true });   // as the host's own route says it
  const many = [...Array(9).keys()].map(i => 'c' + i);
  for (const id of many) await chats.save(id, JSON.stringify(chat(id)));
  await P.loadChatsFromHost();
  for (const id of many) { P.selectSession(id); for (let i = 0; i < 200 && P.getState().activeSession !== id; i++) await new Promise(r => setTimeout(r, 10)); }
  await P.flushSessions(); P.selectSession('c7'); P.selectSession('c8');
  const row = P.getState().sessions.find(s => s.id === 'c0'), { messages, ...meta } = chat('host');
  assert.ok(row.summary, 'the first chat is out of memory');
  const { messageCount, boardMessages } = legacySummary(chat('host'));
  for (const s of [row, { ...meta, messages: [], summary: { messageCount, boardMessages, photoIds: [], preview: '', needsRecovery: false } }]) {
    const card = () => P.boardCards({ tasks: [], sessions: [s], liveChats: [], loopChats: [], pending: null, activeSession: null, now: Math.max(now, Date.parse(s.updatedAt)) }).columns.attention[0];
    assert.match(card().line, /goal is paused/);
    await inEvery(l => assert.doesNotMatch(card().line, /goal is paused/, `${s.id} ${l}`));
  }
});

test('"Continue in a new chat" and the last text of a loop take the words the person has read', async t => {
  const why = plainAgentFailure('did not accept the message');
  await inEvery(l => {
    const text = P.chatHandoverMessage(chat('h', { error: why }));
    assert.match(text, /Two of three/); assert.doesNotMatch(text, /goal is paused/, l); assert.ok(!text.includes(why), l); assert.ok(text.includes(tr(why)), l);
    const task = P.taskHandoverMessage({ id: 't', title: 'x', prompt: 'x', frequency: 'daily', at: '08:00', weekday: 1, timeZone: 'UTC', enabled: true, status: 'error', lastRunAt: at, error: why });
    assert.ok(!task.includes(why) && task.includes(tr(why)), l);
  });
  const dir = mkdtempSync(join(tmpdir(), 'words-loop-')), chats = createChatStore({ dir }), fake = installFakeHostFetch(chats);
  t.after(async () => { await P.sendMessage('/loop stop'); await P.flushSessions(); await drainChatStore(chats); fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  globalThis.__stream = async (_, frame) => { frame({ type: 'start', model: 'm', contextMax: 8192, agent: true }); frame({ type: 'delta', text: 'Checked.' }); frame({ type: 'delta', ...end }); frame({ type: 'done', tokensIn: 1, tokensOut: 1 }); };
  await P.loadChatsFromHost();   // this host takes whole chats only: the page asks it anew
  P.newSession(); await P.setTranslationLanguage('de'); t.after(() => P.setTranslationLanguage('en'));
  await P.sendMessage('/loop 1h look at the build');
  const loop = () => P.getState().sessions.find(s => s.id === P.getState().activeSession)?.loop;
  for (let i = 0; i < 200 && !loop()?.lastText; i++) await new Promise(r => setTimeout(r, 20));
  assert.match(loop().lastText, /^Checked\. /); assert.doesNotMatch(loop().lastText, /goal is paused/);
});

test('a page that connects again takes the keys of the sentences from the host', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'words-again-')), chats = createChatStore({ dir }), fake = installFakeHostFetch(chats);
  t.after(async () => { await P.flushSessions(); await drainChatStore(chats); fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  globalThis.__stream = async (_, frame) => { frame({ type: 'start', model: 'm', contextMax: 8192, agent: true }); frame({ type: 'resync', content: 'Checked.' + end.text, said: end.said, reasoning: '' }); frame({ type: 'done', tokensIn: 1, tokensOut: 1 }); };
  await P.loadChatsFromHost(); P.newSession(); await P.sendMessage('go on');
  const reply = P.getState().sessions.find(s => s.id === P.getState().activeSession).messages.at(-1);
  assert.equal(reply.content, 'Checked.' + end.text); assert.deepEqual(reply.appLines, end.said);
});
