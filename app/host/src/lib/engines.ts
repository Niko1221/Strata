import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './client';
import type { EngineList } from './engine-list';

export * from './engine-list';

/** The engine list from the host, read when the page opens and again after every switch or delete. */
export function useEngineList() {
  const [list, setList] = useState<EngineList | null>(null);
  const [failed, setFailed] = useState(false);
  const latest = useRef(0);
  const reload = useCallback(async () => {
    // The backend's own deadline for `components engines` is 60 s; the answer gets 5 s more to arrive.
    const read = ++latest.current;
    const signal = typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function' ? AbortSignal.timeout(65_000) : undefined;
    try {
      const value = await api.get<EngineList>('/api/engines', signal);
      if (read !== latest.current) return;
      setList(value);
      setFailed(false);
    } catch {
      if (read === latest.current) setFailed(true);
    }
  }, []);
  useEffect(() => {
    void reload();
    window.addEventListener('focus', reload);
    return () => { latest.current++; window.removeEventListener('focus', reload); };
  }, [reload]);
  useEffect(() => {
    if (!list?.queued) return;
    const timer = setTimeout(() => void reload(), 4000);
    return () => clearTimeout(timer);
  }, [list, reload]);
  return { list, failed, reload };
}
