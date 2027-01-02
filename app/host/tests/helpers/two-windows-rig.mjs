/** Two windows on the same chats: real page modules (each window its own copy) over one real chat library, with a scripted host. */
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openChatStore } from '../../server/chat-library.mjs';
import { installFakeHostFetch } from './fake-host-chats.mjs';

const here = p => fileURLToPath(new URL(p, import.meta.url));
export const wait = ms => new Promise(r => setTimeout(r, ms));
export async function until(check, what) { for (let i = 0; i < 400; i++) { if (await check()) return; await wait(10); } assert.fail('waited too long: ' + what); }

export const noop = () => {};
const storage = () => { const m = new Map(); return { get length() { return m.size; }, key: i => [...m.keys()][i] ?? null, getItem: k => m.get(k) ?? null, setItem: (k, v) => { m.set(k, String(v)); }, removeItem: k => { m.delete(k); } }; };
const node = () => ({ style: { setProperty: noop, removeProperty: noop }, classList: { toggle: noop, add: noop, remove: noop, contains: () => false }, dataset: {}, append: noop, appendChild: noop, remove: noop, setAttribute: noop, addEventListener: noop, removeEventListener: noop, focus: noop, querySelector: () => null, querySelectorAll: () => [] });
Object.assign(globalThis, { window: globalThis, document: { ...node(), createElement: node, hasFocus: () => true, visibilityState: 'visible', hidden: false, body: node(), documentElement: node(), head: node() },
  location: { hash: '', href: 'http://127.0.0.1/', origin: 'http://127.0.0.1', pathname: '/', search: '' }, history: { replaceState: noop, pushState: noop }, addEventListener: noop, removeEventListener: noop, dispatchEvent: () => true,
  matchMedia: () => ({ matches: false, addEventListener: noop, removeEventListener: noop }), getSelection: () => null, requestAnimationFrame: f => setTimeout(f, 5), cancelAnimationFrame: clearTimeout, innerWidth: 1200, innerHeight: 800, BroadcastChannel: undefined });
for (const n of ['ResizeObserver', 'IntersectionObserver', 'MutationObserver']) globalThis[n] = class { observe() {} unobserve() {} disconnect() {} };
for (const n of ['HTMLElement', 'Element', 'Node']) globalThis[n] ??= class {};

const CLIENT = `
export class ApiError extends Error { constructor(m, status, body) { super(m); this.status = status; this.body = body; } }
const host = globalThis.__host;   // each window keeps the host it was opened with
export const BASE = '';
const reject = async () => { throw new Error('offline'); };
export const api = { get: async path => { const got = await host.get?.(path); if (got) return got; if (path === '/api/chat/active') return { turns: [], woken: [] }; throw new Error('offline'); }, post: async (path, body) => host.post?.(path, body, ApiError) ?? {}, put: reject, patch: (path, body) => (host.patch ?? reject)(path, body), del: reject, delete: reject };
export function onEvent(apply, status) { host.event = apply; host.status = status; return () => {}; }
export async function streamPost(path, body, onFrame) { return host.stream(path, body, onFrame, ApiError); }`;
const bundle = (await build({
  stdin: { contents: "export * from './src/lib/store'; export * from './src/lib/session-persist'; export { ChatScreen } from './src/screens/Chat'; export { TasksScreen } from './src/screens/Tasks'; export { TaskBoard } from './src/components/TaskBoard'; export { boardCards } from './src/lib/board'; export { boardSource } from './src/lib/board-source'; export { useBoard, useBoardNeed } from './src/lib/use-board'; export { queueOf } from './src/lib/plan'; export { addDraftFiles, draftFiles } from './src/lib/draft-files'; export { applyBrowserViewEvent, getBrowserViewState } from './src/lib/browser-view'; export { WINDOW_ID } from './src/lib/chat-sync'; export { tr } from './src/lib/i18n'; export * from './src/lib/goal'; export { GoalPage } from './src/components/GoalPage'; export { SettingsScreen } from './src/screens/Settings'; export { GoalBar, goalStatusText } from './src/components/GoalBar'; export { Sidebar } from './src/app/Sidebar'; export { startRecovery } from './src/lib/recovery'; export { attachChatPhoto } from './src/lib/chat-photos';", resolveDir: here('../..'), loader: 'ts' },
  bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', jsx: 'automatic',
  loader: { '.json': 'json', '.css': 'empty', '.svg': 'dataurl', '.png': 'dataurl' },
  plugins: [{ name: 'page', setup(b) {
    b.onResolve({ filter: /\/client$/ }, () => ({ path: 'client', namespace: 'page' }));
    b.onResolve({ filter: /^(html-to-image|katex|pdfjs-dist|prismjs)/ }, () => ({ path: 'none', namespace: 'page' }));   // not drawn here
    b.onLoad({ filter: /.*/, namespace: 'page' }, ({ path }) => ({ loader: 'js', contents: path === 'client' ? CLIENT : 'module.exports = {};' }));
    b.onResolve({ filter: /^react(-dom)?(\/.*)?$/ }, () => ({ path: new URL('./small-react.mjs', import.meta.url).href, external: true }));
  } }],
})).outputFiles[0].text;

/** One profile: a chat library and the windows on it. A saved chat is told to the other windows, as the host's event does. */
export async function profile(t, host = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'two-windows-')), store = await openChatStore({ dir }), windows = [], down = new Set(), before = globalThis.fetch;
  globalThis.localStorage = storage(); globalThis.sessionStorage = storage(); globalThis.__host = host;
  const fake = installFakeHostFetch(store), files = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const from = init.headers?.['x-strata-window'], id = /^\/api\/chats\/([^/?]+)$/.exec(url)?.[1];
    if (down.has(from) && init.method && init.method !== 'GET') throw new TypeError('fetch failed');
    if (url === '/api/chats/trash') { const { sessionId, restore } = JSON.parse(init.body); return Response.json(await store.trash(sessionId, { baseRev: Number(init.headers['x-strata-base-rev']), restore })); }
    const r = await files(url, init);
    if (init.method === 'PUT' && r.ok) { const { rev } = await r.json(); for (const w of windows) if (w.WINDOW_ID !== from) setTimeout(() => void w.applyChatChange(id, rev, false), 0); }
    return r;
  };
  t.after(async () => { for (const w of windows) await w.flushSessions(); globalThis.fetch = before; fake.restore(); await store.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); });
  return { store, down, windows, calls: fake.calls,
    async open() {
      const w = await import('data:text/javascript;base64,' + Buffer.from(`${bundle}\n// ${Math.random()}`).toString('base64'));
      const page = { ...w, chat: id => w.getState().sessions.find(s => s.id === id), rows: id => page.chat(id).messages.map(m => m.content), said: () => w.getState().toasts.map(x => x.title) };
      windows.push(page); await w.loadChatsFromHost(); return page;
    } };
}
export const start = { type: 'start', model: 'm', contextMax: 8192, agent: true }, done = { type: 'done', tokensIn: 1, tokensOut: 1, durationMs: 10, usageSource: 'reported' };
export const answer = text => async (_, body, frame) => { frame(start); frame({ type: 'delta', text }); frame(done); };
