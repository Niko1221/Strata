import { lazy, useEffect, useState, type ComponentType } from 'react';

export function lazyScreen<M, P extends object>(load: () => Promise<M>, pick: (module: M) => ComponentType<P>) {
  return lazy(() => load().then((module) => ({ default: pick(module) })));
}

// Keep fulfilled imports across visits, deduplicate strict-mode mounts and
// rapid reopenings. Rejections are local to the current visit. A late result
// may warm the cache, but must never re-open the surface or steal focus.
const loaded = new WeakMap<object, unknown>();
const pending = new WeakMap<object, Promise<unknown>>();

function request<M>(load: () => Promise<M>) {
  const request = pending.get(load);
  if (request) return request as Promise<M>;
  const promise = Promise.resolve().then(load).then(value => {
    loaded.set(load, value);
    return value;
  }).finally(() => pending.delete(load));
  pending.set(load, promise);
  return promise;
}

/** Pass a stable loader. Key the caller by route when the loader changes. */
export function useAsyncScreen<M>(load: () => Promise<M>, wanted = true) {
  const [module, setModule] = useState<M | undefined>(() => loaded.get(load) as M | undefined);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!wanted) { setFailed(false); return; }
    if (module || failed) return;
    let live = true;
    const cached = loaded.get(load) as M | undefined;
    if (cached) setModule(() => cached);
    else request(load).then(value => {
      if (live) setModule(() => value);
    }, () => { if (live) setFailed(true); });
    return () => { live = false; };
  }, [wanted, module, load, failed]);
  return { module, failed, retry: () => setFailed(false) };
}

/** Suspense-compatible preview callers use their existing error boundary. */
export function useLoadedModule<M>(load: () => Promise<M>, wanted: boolean): M | null {
  const { module, failed } = useAsyncScreen(load, wanted);
  if (wanted && failed) throw new Error('chunk failed');
  return module ?? null;
}
