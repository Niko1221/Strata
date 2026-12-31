/**
 * The page's side of command-cards.test.mjs: a card of an older reply learns how its background command ended, from the event of the host or by asking,
 * and an open question is not drawn twice.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { EventEmitter } from 'node:events';
import { EventHub } from '../server/util.mjs';
import { createChatStore, drainChatStore } from '../server/chat-store.mjs';
import { createTaskService } from '../server/tasks.mjs';
import { JOB_LOST, jobEnd, presentTool, toolVerb } from '../server/agent/events.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const CLIENT = `
export class ApiError extends Error { constructor(m, status) { super(m); this.status = status; } }
const page = () => globalThis.__page, none = async () => ({});
export const api = { get: async path => { if (path === '/api/chat/active') return { turns: [], woken: [] }; if (path.startsWith('/api/agent/pending')) return page().pending(path); if (path in page().answers) return structuredClone(page().answers[path]); throw new Error('offline'); }, post: none, put: none, patch: none, del: none, delete: none };
export function onEvent(handler, onStatus) { page().events = { handler, onStatus }; return () => {}; }
export async function streamPost() {}`;
const plugins = [{ name: 'mock-client', setup(b) {
  b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
  b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: CLIENT }));
} }];
const load = async entry => {
  const code = (await build({ entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins })).outputFiles[0].text;
  return import('data:text/javascript;base64,' + Buffer.from(`${code}\n// ${Math.random()}`).toString('base64'));
};
const answers = { '/api/setup': { complete: true, dismissed: true }, '/api/models': { mode: 'real', variants: [] }, '/api/engine': { beginner: { contextLength: 8192 }, expert: [] }, '/api/serving': { state: 'idle' }, '/api/workspaces': { workspaces: [] }, '/api/hardware': { gpus: [] }, '/api/monitor': { cpu: 1 }, '/api/skills': [], '/api/model-providers': { providers: [] }, '/api/image-models': { models: [] }, '/api/runtime': { models: [] } };
const until = async (fn, what) => { for (let i = 0; i < 200; i++, await new Promise(r => setTimeout(r, 25))) if (fn()) return; assert.fail('waited too long: ' + what); };
const card = (id, background) => ({ id, name: 'pwsh', args: { command: id }, preview: id, effect: id, scope: 'shell', state: 'done', verb: 'Running in the background', result: 'started background job ' + background, background });
const chat = tools => ({ id: 's1', title: 'Chat', createdAt: '2026-11-11T10:00:00.000Z', updatedAt: '2026-11-11T10:01:00.000Z', workspace: 'C:/w', tokensIn: 0, tokensOut: 0, messages: [
  { id: 'u', role: 'user', content: 'build it', at: '2026-11-11T10:00:00.000Z' },
  { id: 'a', role: 'assistant', content: 'Started.', at: '2026-11-11T10:00:05.000Z', requestId: 'r1', streaming: false, usageSource: 'reported', tools }] });

async function open(t, tools, { focus, pending }) {
  const dir = mkdtempSync(join(tmpdir(), 'page-cards-')), chats = createChatStore({ dir });
  await chats.save('s1', JSON.stringify(chat(tools)));
  const fake = installFakeHostFetch(chats);
  globalThis.window ??= globalThis; globalThis.navigator ??= { language: 'en' };
  globalThis.document = { addEventListener() {}, removeEventListener() {}, querySelector: () => null, hasFocus: () => focus, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
  const memory = new Map();
  globalThis.localStorage = { get length() { return memory.size; }, key: i => [...memory.keys()][i] ?? null, getItem: k => memory.get(k) ?? null, setItem: (k, v) => { memory.set(k, v); }, removeItem: k => memory.delete(k) };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  globalThis.location ??= { hash: '' }; globalThis.history ??= { replaceState() {}, pushState() {} }; globalThis.addEventListener ??= () => {}; globalThis.dispatchEvent ??= () => true;
  const page = globalThis.__page = { answers, pending, events: null };
  const store = await load('../src/lib/store.ts');
  t.after(async () => { await store.flushSessions(); await drainChatStore(chats); fake.restore(); rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); });
  Object.assign(store.bootstrapTiming, { timeoutMs: 2000, tries: 1, backoffMs: 10 });
  await store.bootstrap();
  const tool = id => store.getState().sessions.find(s => s.id === 's1').messages.at(-1).tools?.find(x => x.id === id);
  return { store, page, chats, tool };
}
const RED = jobEnd({ status: 'failed', detail: 'exit code: 7' });

for (const focus of [true, false]) test(`the event of the host settles the card of an older reply; ${focus ? 'the window the person is in saves it' : 'without focus it is saved a little later, when no other window did'}`, async t => {
  const { store, page, chats, tool } = await open(t, [card('one', 'pwsh-1'), card('two', 'pwsh-2')], { focus, pending: () => ({ pending: [], jobs: { 'pwsh-1': null, 'pwsh-2': null }, lost: JOB_LOST }) });
  await until(() => tool('one'), 'the chat');
  assert.equal(tool('one').background, 'pwsh-1', 'it runs'); store.cutAnswer.waitMs = 2000;
  page.events.handler({ event: 'agent-card', data: { chatId: 's1', job: 'pwsh-1', ...RED } });
  assert.deepEqual([tool('one').state, tool('one').verb, tool('one').exit, tool('one').background], ['error', 'The command failed', 7, undefined]);
  assert.match(tool('one').result, /^started background job pwsh-1\n\n\[failed, exit code: 7\]$/);
  assert.equal(tool('two').background, 'pwsh-2', 'the other one still runs');
  await store.flushSessions();
  const saved = async () => JSON.parse(await chats.read('s1')).session.messages[1].tools[0].state;
  assert.equal(await saved(), focus ? 'error' : 'done');
  for (let i = 0; i < 300 && await saved() !== 'error'; i++) await new Promise(r => setTimeout(r, 25));
  assert.equal(await saved(), 'error', 'after a restart it would be "not known"');
});

test('an end is not saved twice: when another window has saved the chat meanwhile, its copy is taken', async t => {
  const { store, page, chats, tool } = await open(t, [card('one', 'pwsh-1')], { focus: false, pending: () => ({ pending: [], jobs: { 'pwsh-1': null }, lost: JOB_LOST }) });
  await until(() => tool('one'), 'the chat'); store.cutAnswer.waitMs = 200;
  await chats.save('s1', JSON.stringify(chat([{ ...card('one'), background: undefined, state: 'error', exit: 7, result: 'saved by the other window' }])));
  page.events.handler({ event: 'agent-card', data: { chatId: 's1', job: 'pwsh-1', ...RED } });
  await until(() => tool('one').result === 'saved by the other window', 'the copy of the other window');
  await new Promise(r => setTimeout(r, 300)); await store.flushSessions();
  assert.equal(JSON.parse(await chats.read('s1')).session.messages[1].tools[0].result, 'saved by the other window');
});

test('the event stream of the page carries the ends of commands, and after a break the page asks', async t => {
  // The wire: EventHub of the host -> client.ts, which hears only the events it has named.
  const code = (await build({ entryPoints: [here('../src/lib/client.ts')], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent' })).outputFiles[0].text, before = globalThis.EventSource, sources = [];
  globalThis.EventSource = class extends EventTarget { constructor() { super(); sources.push(this); } close() {} }; t.after(() => { globalThis.EventSource = before; });
  const client = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64')), got = [], close = client.onEvent(e => got.push(e));
  const res = Object.assign(new EventEmitter(), { writableLength: 0, writeHead() {}, destroy() {}, write(s) { const [, event, data] = /event: (.*)\ndata: (.*)/.exec(s) ?? []; if (event) sources[0].dispatchEvent(new MessageEvent(event, { data })); return true; } }), hub = new EventHub();
  hub.add(res); hub.send('agent-card', { chatId: 's1', job: 'pwsh-1', ...RED }); close(); res.emit('close');
  assert.deepEqual(got.filter(e => e.event === 'agent-card').map(e => [e.data.job, e.data.exit]), [['pwsh-1', 7]]);
  // The page was away when the command ended.
  let jobs = { 'pwsh-1': null };
  const { page, tool } = await open(t, [card('one', 'pwsh-1')], { focus: true, pending: () => ({ pending: [], jobs, lost: JOB_LOST }) });
  await until(() => tool('one'), 'the chat'); await new Promise(r => setTimeout(r, 200)); assert.equal(tool('one').background, 'pwsh-1');
  jobs = { 'pwsh-1': RED }; page.events.onStatus('offline'); page.events.onStatus('live');
  await until(() => tool('one').exit === 7, 'the answer after the break');
});

test('a page that was away asks: an end the host knows is shown, a command the host does not know any more is not known', async t => {
  const { tool } = await open(t, [card('one', 'pwsh-1'), card('two', 'pwsh-2')], { focus: true, pending: () => ({ pending: [], jobs: { 'pwsh-1': RED }, lost: JOB_LOST }) });
  await until(() => tool('two')?.unsure, 'the answer of the host');
  assert.deepEqual([tool('one').state, tool('one').exit], ['error', 7]);
  assert.deepEqual([tool('two').state, tool('two').verb, tool('two').background], ['error', 'Ran a command', undefined]);
  assert.ok(tool('two').result.endsWith(JOB_LOST.note));
});

test('an open question is not drawn as a tool line, an answered one is; a command nobody knows about is not counted as failed', async () => {
  const { shownToolCard } = await load('../src/lib/tool-cards.ts'), { deriveStages } = await load('../src/lib/stage-checklist.ts');
  assert.equal(shownToolCard({ name: 'ask_user_question', state: 'running' }, false, false), false);
  assert.equal(shownToolCard({ name: 'ask_user_question', state: 'done' }, false, false), true);
  assert.equal(shownToolCard({ name: 'pwsh', state: 'running' }, false, false), true);
  assert.deepEqual([shownToolCard(card('one', 'pwsh-1'), true, true), shownToolCard({ ...card('one'), background: undefined }, true, true)], [true, false], 'under an activity line only a command that still runs');
  const { background, ...lost } = { ...card('one', 'pwsh-1'), state: 'error', unsure: true }, list = deriveStages([lost, card('two', 'pwsh-2'), { ...lost, id: 'red', unsure: undefined }], false);
  assert.deepEqual([list.items.map(i => i.state), list.failed, list.doneCount], [['unknown', 'active', 'failed'], 1, 0]);
  assert.match(deriveStages([card('server', 'pwsh-1'), { ...lost, state: 'done', unsure: undefined }, { ...lost, id: 'now', target: 'npm test', state: 'running', unsure: undefined }], true).activeTitle, /npm test/, 'the line names what is done now, not the server that runs beside it');
});

test('every sentence of these cards is in all ten catalogs', () => {
  const dir = here('../src/locales/'), files = readdirSync(dir).filter(f => /^[a-z]{2}\.json$/.test(f)), words = [JOB_LOST.note, 'Running in the background', 'Uses a connected tool.', presentTool({ callId: 'q', name: 'ask_user_question', args: {} }).effect, ...['running', 'done', 'error'].map(s => toolVerb('ask_user_question', s))];
  const en = JSON.parse(readFileSync(join(dir, 'en.json'), 'utf8')), keyOf = Object.fromEntries(Object.entries(en).map(([k, v]) => [v, k]));
  assert.equal(files.length, 10);
  for (const f of files) for (const w of words) { const x = JSON.parse(readFileSync(join(dir, f), 'utf8'))[keyOf[w]]; assert.ok(x && (f === 'en.json' || x !== w), `${f}: ${w}`); }
});

test('the notice at the end of a task names the commands that were stopped with it', async t => {
  const { store, page } = await open(t, [], { focus: true, pending: () => ({ pending: [] }) });
  // What the service tells goes to the page as it is (chat-store-api.test.mjs has the way through the host).
  const last = async stoppedCommands => {
    const service = createTaskService({ read: () => [], write: () => {}, run: async () => ({ text: 'Done.', stoppedCommands }), notify: data => page.events.handler({ event: 'task', data: JSON.parse(JSON.stringify(data)) }) });
    await service.execute(service.put({ title: 'Nightly build', prompt: 'x', frequency: 'daily', at: '09:00' }).id);
    const { id, tone, title, body } = store.getState().toasts.at(-1); store.dismissToast(id); return [tone, title, body];
  };
  assert.deepEqual(await last(['npm run build']), ['warn', 'Task finished', 'Nightly build · Still running at the end of the task, so it was stopped: npm run build']);
  assert.deepEqual(await last([]), ['success', 'Task finished', 'Nightly build']);
});
