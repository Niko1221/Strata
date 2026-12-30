/** The page's side of damaged-files.test.mjs: what the host says about its small files is heard and shown, and a list of workspaces that was read late takes its place. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { readFileSync } from 'node:fs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const CLIENT = `
export class ApiError extends Error {}
const page = () => globalThis.__page, none = async () => ({});
export const api = { get: async path => { if (path in page().answers) return structuredClone(page().answers[path]); throw new Error('offline'); }, post: async path => path === '/api/file-notices' ? { notices: page().notices.splice(0) } : page().post?.(path) ?? {}, put: none, patch: none, del: none, delete: none };
export function onEvent(handler) { page().handler = handler; return () => {}; }
export async function streamPost() {}`;
const mock = { name: 'mock-client', setup(b) {
  b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
  b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: CLIENT }));
} };
const load = async (entry, plugins = []) => import('data:text/javascript;base64,' + Buffer.from((await build({ entryPoints: [here(entry)], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins })).outputFiles[0].text).toString('base64'));

globalThis.window ??= globalThis; globalThis.location ??= { hash: '' }; globalThis.history ??= { replaceState() {}, pushState() {} }; globalThis.addEventListener ??= () => {}; globalThis.dispatchEvent ??= () => true;
globalThis.document = { addEventListener() {}, removeEventListener() {}, querySelector: () => null, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
globalThis.localStorage = { length: 0, key: () => null, getItem: () => null, setItem() {}, removeItem() {} };
globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

test('a page shows what was found at the start and what happens later, and takes the workspaces that were read late', async () => {
  const first = { id: 'root', name: 'Strata', path: 'C:/w' }, mine = { id: 'ws_1', name: 'mine', path: 'C:/mine' };
  const page = globalThis.__page = { notices: [{ kind: 'damaged', file: 'chat-folders.json', kept: 'chat-folders.json.damaged-1' }], handler: null,
    answers: { '/api/setup': { complete: true, dismissed: true }, '/api/models': { mode: 'real', variants: [] }, '/api/engine': { beginner: { contextLength: 8192 }, expert: [] }, '/api/workspaces': { workspaces: [first] } } };
  const store = await load('../src/lib/store.ts', [mock]);
  Object.assign(store.bootstrapTiming, { timeoutMs: 2000, tries: 1, backoffMs: 10 });
  await store.bootstrap();
  const shown = title => store.getState().toasts.find(x => x.title === title)?.body ?? '';
  for (let i = 0; i < 200 && !shown('A damaged file was set aside'); i++) await new Promise(r => setTimeout(r, 25));
  assert.match(shown('A damaged file was set aside'), /^chat-folders\.json could not be read\. Strata kept it as chat-folders\.json\.damaged-1 and goes on without it\./, 'nothing of a damaged settings file goes on, so the page may not say so');
  const tell = data => page.handler({ event: 'file-notice', data });
  tell({ kind: 'held', file: 'goals.json' }); assert.match(shown('A file is in use by another program'), /cannot read goals\.json yet/);
  tell({ kind: 'unsaved', file: 'state.json' }); assert.match(shown('Not saved yet'), /could not write state\.json/);
  tell({ kind: 'rules', file: 'person-rules.md', kept: 'C:/data/person-rules.md.before' }); assert.match(shown('Your rules were changed in another version'), /The others were kept as C:\/data\/person-rules\.md\.before\.$/);
  assert.deepEqual(store.getState().workspaces, [first]);
  page.handler({ event: 'workspaces', data: { workspaces: [first, mine] } });
  assert.deepEqual(store.getState().workspaces, [first, mine]); assert.equal(store.getState().activeWorkspace, 'root');
  // Every window hears of a change. The one that adds a folder may hear of it before its own answer comes; one that works in a folder that is removed goes on in the first.
  const heard = workspaces => page.handler({ event: 'workspaces', data: { workspaces } }), next = { id: 'ws_2', name: 'next', path: 'C:/next' };
  page.post = path => { if (path !== '/api/workspaces') return; heard([first, mine, next]); return next; };
  await store.addWorkspace('C:/next'); assert.deepEqual(store.getState().workspaces, [first, mine, next]);
  store.setActiveWorkspace('ws_1'); heard([first, next]); assert.equal(store.getState().activeWorkspace, 'root');
});

test('the event stream of the page listens for both', async () => {
  const heard = [], on = {};
  globalThis.EventSource = class { addEventListener(name, fn) { on[name] = fn; } close() {} };
  const off = (await load('../src/lib/client.ts')).onEvent(e => heard.push(e.event));
  try { for (const name of ['file-notice', 'workspaces']) on[name]?.({ data: '{}' }); } finally { off(); }
  assert.deepEqual(heard, ['file-notice', 'workspaces']);
});

test('every sentence about these files is in all ten languages', () => {
  const words = lang => JSON.parse(readFileSync(here(`../src/locales/dmg-${lang}.json`), 'utf8')), en = words('en');
  const said = ['server/user-rules.mjs', 'server/chat-files.mjs', 'server/model-providers.mjs', 'server/atomic-file.mjs', 'server/agent/request-receipts.mjs', 'server/agent/session-ownership.mjs', 'server/agent/agent-bridge.mjs', 'server/agent/plugins/strata-rules.mjs']
    .flatMap(f => readFileSync(here('../' + f), 'utf8').match(/(?<=')(?:Another program is using the (?:file|list) |Another program is using a file |Strata could not write the file |Nothing was saved: Windows )[^']+/g) ?? []);
  assert.ok(said.length >= 6);
  for (const s of said) assert.ok(Object.values(en).includes(s) || s.includes('your plans'), s);
  for (const lang of ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he']) {
    const own = words(lang); assert.deepEqual(Object.keys(own), Object.keys(en), lang);
    for (const [k, v] of Object.entries(en)) { assert.notEqual(own[k], v, lang + ' ' + k); assert.deepEqual(own[k].match(/\{\d\}/g)?.sort(), v.match(/\{\d\}/g)?.sort(), lang + ' ' + k); }
  }
});
