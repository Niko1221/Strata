/** A small working React for Node: components keep their state and effects run, so a whole screen can be mounted and its props looked at. No DOM. */
let cur = null;   // the instance that is being drawn
export const problems = [];
const same = (a, b) => a && b && a.length === b.length && a.every((x, i) => Object.is(x, b[i]));
const slot = make => cur.hooks[cur.i++] ??= make();
const dirty = inst => { inst.root.dirty = true; };

export const Fragment = 'fragment', Suspense = 'fragment', StrictMode = 'fragment';
export const jsx = (type, props, key) => ({ $: 1, type, props: props ?? {}, key: key ?? null }), jsxs = jsx, jsxDEV = jsx;
export const createElement = (type, props, ...c) => ({ $: 1, type, key: props?.key ?? null, props: { ...props, ...(c.length ? { children: c.length === 1 ? c[0] : c } : {}) } });
export const isValidElement = e => !!e?.$, cloneElement = (e, p) => ({ ...e, props: { ...e.props, ...p } });
export const Children = { toArray: x => [x].flat(9).filter(v => v != null && typeof v !== 'boolean'), map: (x, f) => [x].flat(9).map(f), forEach: (x, f) => [x].flat(9).forEach(f), count: x => [x].flat(9).length, only: x => x };
export const useReducer = (r, init, start) => { const inst = cur, s = slot(() => ({ v: start ? start(init) : init })); s.r = r; s.set ??= a => { const n = s.r(s.v, a); if (!Object.is(n, s.v)) { s.v = n; dirty(inst); } }; return [s.v, s.set]; };
export const useState = init => useReducer((v, a) => typeof a === 'function' ? a(v) : a, init, v => typeof v === 'function' ? v() : v);
export const useRef = v => slot(() => ({ current: v }));
export const useMemo = (f, deps) => { const s = slot(() => ({})); if (!same(s.deps, deps)) { s.v = f(); s.deps = deps; } return s.v; };
export const useCallback = (f, deps) => useMemo(() => f, deps);
let ids = 0; export const useId = () => useMemo(() => ':r' + ++ids, []);
export const useEffect = (f, deps) => { const s = slot(() => ({ effect: true })); if (!deps || !same(s.deps, deps)) { s.run = f; s.deps = deps; } };
export const useLayoutEffect = useEffect, useInsertionEffect = useEffect;
export const useImperativeHandle = (ref, make, deps) => useEffect(() => { if (ref && typeof ref === 'object') ref.current = make(); }, deps);
export const useSyncExternalStore = (sub, get) => { const inst = cur, s = slot(() => ({})); s.get = get; s.v = get(); useEffect(() => sub(() => { if (!Object.is(s.get(), s.v)) dirty(inst); }), [sub]); return s.v; };
export const createContext = v => { const c = { v }; c.Provider = Object.assign(p => p.children, { ctx: c }); return c; };
export const useContext = c => c.v, startTransition = f => f(), useTransition = () => [false, startTransition], useDeferredValue = v => v, useDebugValue = () => {};
export const memo = c => c, forwardRef = c => Object.assign(p => c(p, p.ref), { displayName: c.displayName ?? c.name });
export const lazy = () => () => null, createPortal = x => x, flushSync = f => f?.(), createRoot = () => ({ render() {}, unmount() {} }), preload = () => {};
export class Component { constructor(p) { this.props = p; this.state = {}; } setState() {} }
export class PureComponent extends Component {}
export default { createElement, Fragment, memo, lazy, Component, PureComponent, useState, useEffect, useLayoutEffect, useRef, useMemo, useCallback, useContext, createContext, forwardRef, Children, cloneElement, isValidElement, Suspense };

const nameOf = type => type.displayName ?? type.name;
const stop = inst => { for (const h of inst.hooks) h?.stop?.(); };
function draw(root, e, path, live) {
  if (e == null || typeof e !== 'object') return [];
  if (Array.isArray(e)) return e.flatMap((c, i) => draw(root, c, path + '/' + (c?.key != null ? 'k' + c.key : i), live));
  if (!e.$) return [];
  const { type, props } = e;
  if (typeof type === 'string') return [{ tag: type, props, kids: draw(root, props.children, path + '/' + type, live) }];
  if (type.ctx) { const old = type.ctx.v; type.ctx.v = props.value; try { return draw(root, props.children, path + '/ctx', live); } finally { type.ctx.v = old; } }
  const id = path + '/' + nameOf(type);
  let inst = root.insts.get(id);
  if (inst?.type !== type) { if (inst) stop(inst); root.insts.set(id, inst = { root, type, hooks: [] }); }
  live.add(id); const before = cur; cur = inst; inst.i = 0; let out = null;
  try { out = type.prototype instanceof Component ? Object.assign(inst.obj ??= new type(props), { props }).render() : type(props); }
  catch (err) { problems.push(`${nameOf(type)}: ${err.message}`); }
  finally { cur = before; }
  return [{ tag: nameOf(type), props, kids: draw(root, out, id, live) }];
}
function paint(root) {
  const live = new Set(); root.tree = draw(root, root.el, '', live);
  for (const [id, inst] of root.insts) if (!live.has(id)) { stop(inst); root.insts.delete(id); }
  for (const inst of [...root.insts.values()]) for (const h of inst.hooks) if (h?.run) {
    const f = h.run; h.run = null; h.stop?.(); h.stop = undefined;
    try { const r = f(); if (typeof r === 'function') h.stop = r; } catch (err) { problems.push(`effect of ${nameOf(inst.type)}: ${err.message}`); }
  }
}
/** Mount a component. find(name) gives the drawn nodes ({ tag, props, kids }) of that component or tag, after every waiting update. */
export function mount(type, props = {}) {
  const root = { el: jsx(type, props), insts: new Map(), dirty: true, tree: [] };
  const settle = () => { for (let i = 0; root.dirty && i < 40; i++) { root.dirty = false; paint(root); } };
  const all = (name, nodes, out) => { for (const n of nodes) { if (n.tag === name) out.push(n); all(name, n.kids, out); } return out; };
  settle();
  return { settle, find: name => { settle(); return all(name, root.tree, []); }, close() { for (const i of root.insts.values()) stop(i); } };
}
