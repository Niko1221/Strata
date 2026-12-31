// Real page modules (store.ts, goal.ts, plan.ts, GoalBar.tsx, PlanCard.tsx) in Node against a real host process.
// Node strips the types; the JSX is compiled by the babel inside the pinned playwright package. React is a stub that renders once.
import { createRequire, registerHooks, stripTypeScriptTypes } from 'node:module';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join, resolve } from 'node:path';
import { startScriptedWorker, wait } from './goals-rig.mjs';
import { endTree, ownGroup } from '../../server/process-tree.mjs';

const host = resolve(import.meta.dirname, '../..');
const react = 'data:text/javascript,' + encodeURIComponent(`
export const Fragment = 'fragment'; export const jsx = (type, props) => ({ type, props }); export const jsxs = jsx, jsxDEV = jsx;
export const createElement = (type, props, ...c) => ({ type, props: { ...props, children: c } });
export const useSyncExternalStore = (s, get) => get(), useState = v => [typeof v === 'function' ? v() : v, () => {}], useRef = v => ({ current: v }), useId = () => 'id', useMemo = f => f(), useCallback = f => f;
export const useEffect = () => {}, useLayoutEffect = () => {}, useImperativeHandle = () => {}, startTransition = f => f(), useDeferredValue = v => v, useTransition = () => [false, f => f()], useReducer = (r, v) => [v, () => {}];
export const memo = c => c, lazy = c => c, forwardRef = c => c, Suspense = 'suspense', createContext = v => ({ Provider: 'p', v }), useContext = c => c.v, createPortal = x => x, flushSync = f => f(), isValidElement = () => false, cloneElement = e => e, Children = { toArray: x => [x].flat() };
export class Component {}
export default { createElement, Fragment, memo, lazy, Component };`);
let babel;
registerHooks({
  resolve(spec, ctx, next) {
    if (['react', 'react-dom'].includes(spec) || /jsx-runtime$/.test(spec)) return { url: react, shortCircuit: true };
    const parent = ctx.parentURL ?? '';
    if (spec.startsWith('.') && parent.includes('/src/')) {
      const base = resolve(dirname(fileURLToPath(parent.replace(/\?.*$/, ''))), spec), q = /\?w=\w+/.exec(parent)?.[0] ?? '';
      for (const p of [base, base + '.ts', base + '.tsx', base + '.json', join(base, 'index.ts')]) if (existsSync(p) && statSync(p).isFile()) return { url: pathToFileURL(p).href + q, shortCircuit: true };
    }
    return next(spec, ctx);
  },
  load(url, ctx, next) {
    if (!url.startsWith('file:') || !url.includes('/src/')) return next(url, ctx);
    const file = fileURLToPath(url.replace(/\?.*$/, ''));
    if (/\.css$/.test(file)) return { format: 'module', source: '', shortCircuit: true };
    const w = /\?w=(\w+)$/.exec(url)?.[1], text = readFileSync(file, 'utf8').replaceAll(/\(globalThis as \{ ?__STRATA_HOST__\?: ?string ?\}\)\.__STRATA_HOST__/g, all => w ? `(globalThis as any).__hosts.${w}` : all).replaceAll('document.hasFocus?.()', all => w ? `((globalThis as any).__front ?? '${w}') === '${w}'` : all);   // each window keeps its own way to the host; the person can be in one of them (__front)
    if (/\.json$/.test(file)) return { format: 'module', source: 'export default ' + text, shortCircuit: true };
    if (/\.ts$/.test(file)) return { format: 'module', source: stripTypeScriptTypes(text, { mode: 'transform' }), shortCircuit: true };
    if (/\.tsx$/.test(file)) {
      babel ??= createRequire(import.meta.url)(process.env.STRATA_BABEL ?? resolve(process.env.STRATA_HARNESS_DIR, 'node_modules/playwright/lib/transform/babelBundle.js'));
      return { format: 'module', source: babel.babelTransform(text, file, true, []).code, shortCircuit: true };
    }
    return next(url, ctx);
  },
});

const classList = { toggle() {}, add() {}, remove() {}, contains: () => false }, style = { setProperty() {}, removeProperty() {} };
const node = () => ({ style, classList, dataset: {}, append() {}, appendChild() {}, remove() {}, setAttribute() {}, addEventListener() {} });
globalThis.window ??= globalThis;
globalThis.document ??= { addEventListener() {}, removeEventListener() {}, createElement: node, querySelector: () => null, querySelectorAll: () => [], hasFocus: () => true, visibilityState: 'visible', hidden: false, body: node(), documentElement: node() };
const storage = () => { const m = new Map(); return { get length() { return m.size; }, key: i => [...m.keys()][i] ?? null, getItem: k => m.get(k) ?? null, setItem: (k, v) => { m.set(k, String(v)); }, removeItem: k => { m.delete(k); } }; };
globalThis.localStorage = storage(); globalThis.sessionStorage = storage();
globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
globalThis.location ??= { hash: '' }; globalThis.addEventListener ??= () => {}; globalThis.removeEventListener ??= () => {}; globalThis.dispatchEvent ??= () => true;
globalThis.history ??= { replaceState() {}, pushState() {} };

/** A browser event stream over fetch. sleep() drops it the way a sleeping PC does; wake() connects again and fires 'open'. Like a browser it names the last event id it saw. */
export const sources = [];
globalThis.EventSource = class {
  constructor(url) { this.url = url; this.on = {}; sources.push(this); this.go(); }
  addEventListener(n, f) { (this.on[n] ??= []).push(f); }
  fire(n, ev = {}) { for (const f of this.on[n] ?? []) f(ev); }
  async go() {
    const abort = this.abort = new AbortController();
    try {
      const res = await fetch(this.url, { signal: abort.signal, headers: this.last ? { 'last-event-id': this.last } : {} }); this.fire('open');
      let text = ''; const dec = new TextDecoder();
      for await (const c of res.body) { text += dec.decode(c, { stream: true }); let i; while ((i = text.indexOf('\n\n')) >= 0) { const b = text.slice(0, i); text = text.slice(i + 2); this.last = /^id: ?(.*)$/m.exec(b)?.[1] ?? this.last; const n = /^event: ?(.*)$/m.exec(b)?.[1] ?? 'message', d = [...b.matchAll(/^data: ?(.*)$/gm)].map(m => m[1]).join('\n'); if (d) this.fire(n, { data: d, lastEventId: this.last ?? '' }); } }
    } catch { /* closed */ }
    if (!abort.signal.aborted) this.fire('error');   // the host ended it
  }
  close() { this.closed = true; this.abort.abort(); }
  sleep() { this.abort.abort(); this.fire('error'); }
  wake() { void this.go(); }
  /** The host has given up what it kept for this page: the same as a break that lasts too long. */
  forget() { this.last = undefined; this.url = this.url.replace(/&resume=.*/, ''); }
};

/** One window: its own copy of every page module (client.ts keeps the host's address as long as it lives). */
let windows = 0;
export async function openWindow(name, base) {
  const w = name + ++windows; (globalThis.__hosts ??= {})[w] = base; globalThis.__STRATA_HOST__ = base;
  const load = p => import(pathToFileURL(join(host, 'src', p)).href + '?w=' + w);
  const S = await load('lib/store.ts'), G = await load('lib/goal.ts'), P = await load('lib/plan.ts');
  const { GoalBar } = await load('components/GoalBar.tsx'), { PlanDock } = await load('components/PlanCard.tsx'), { ApprovalDock } = await load('components/ApprovalCard.tsx');
  const n0 = sources.length;
  await S.bootstrap();
  const texts = n => {
    if (n == null || typeof n === 'boolean') return [];
    if (Array.isArray(n)) return n.flatMap(texts);
    if (typeof n !== 'object') return [String(n)];
    const fn = typeof n.type === 'function' ? n.type.name : '';
    if (fn === 'Dialog' || fn === 'Icon') return [];
    if (fn === 'IconBtn' || fn === 'Btn') return [`[${n.props.title ?? texts(n.props.children).join(' ')}${n.props.disabled ? ', off' : ''}]`];
    return typeof n.type === 'function' ? texts(n.type(n.props)) : texts(n.props?.children);
  };
  return { S, G, P, get source() { return sources.slice(n0).filter(s => !s.closed && s.url.startsWith(base)).at(-1) ?? sources.at(-1); },   // windows of earlier tests go on asking for their own host
    chat: id => S.getState().sessions.find(s => s.id === id),
    /** The cards that wait above the message box. */
    asks: id => texts(ApprovalDock({ sessionId: id })).join(' ').replace(/\s+/g, ' ').trim(),
    /** What the person sees of the goal bar and the plan dock. */
    sees: id => texts([GoalBar({ chatId: id }), PlanDock({ chatId: id })]).join(' ').replace(/\s+/g, ' ').trim() || '(no goal bar, no plan dock)' };
}

const freePort = async () => { const s = createServer(); await new Promise(r => s.listen(0, '127.0.0.1', r)); const p = s.address().port; await new Promise(r => s.close(r)); return p; };
/** The real host process with the real Harness; the scripted model is an API connection. */
export async function realHost(t) {
  globalThis.localStorage = storage(); globalThis.sessionStorage = storage();
  const home = mkdtempSync(join(tmpdir(), 'page-')), ws = join(home, 'workspace'), dist = join(home, 'dist');
  mkdirSync(dist, { recursive: true }); mkdirSync(ws, { recursive: true }); writeFileSync(join(dist, 'index.html'), '<!doctype html>');
  const worker = await startScriptedWorker({}), port = await freePort(), base = `http://127.0.0.1:${port}`;
  const env = { ...process.env, STRATA_HOME: home, STRATA_WORKSPACE: ws, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_DIST: dist, STRATA_SHARE_PORT: String(await freePort()), STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_REAL_ENGINE: '1', STRATA_BIND: '127.0.0.1', STRATA_SETTINGS_FILE: join(home, 'app-settings.json'), STRATA_COMPONENTS_DIR: join(home, 'components'), HOME: home, USERPROFILE: home };
  let proc, out = '';
  const start = async () => {
    proc = spawn(process.execPath, ['server/index.mjs'], { cwd: host, windowsHide: true, detached: ownGroup(), stdio: ['ignore', 'pipe', 'pipe'], env });
    proc.stdout.on('data', d => { out += d; }); proc.stderr.on('data', d => { out += d; });
    for (let i = 0; i < 300; i++) { try { if ((await fetch(base + '/api/health')).ok) return; } catch { /* not yet */ } await wait(100); }
    throw Error('host did not start: ' + out.slice(-800));
  };
  const stop = async () => { if (proc.exitCode === null && proc.signalCode === null) { const gone = new Promise(r => proc.once('exit', r)); endTree(proc, 'SIGKILL'); await gone; } };
  t.after(async () => { for (const s of sources) s.close(); await stop(); await worker.close(); try { rmSync(home, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  await start();
  const api = async (path, body) => (await fetch(base + path, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : { headers: { 'x-strata-client': 'ui' } })).json();
  const saved = await api('/api/model-providers', { kind: 'custom', name: 'Scripted', baseUrl: worker.url, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'scripted-model', name: 'scripted-model', contextMax: 65536, reasoning: false, vision: false }] });
  const connectionId = (saved.connections ?? [saved.connection]).at(-1)?.id;
  return { base, api, worker, start, stop, home, model: { connectionId, modelId: 'scripted-model' }, log: () => out };
}
