import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError } from './client';
import type { EngineList } from './engine-list';

export * from './engine-list';

/** The engine list from the host, read when the page opens and again after every switch or delete. */
export function useEngineList() {
  const [list, setList] = useState<EngineList | null>(null);
  const [failed, setFailed] = useState(false);
  const [failDetail, setFailDetail] = useState('');
  const latest = useRef(0);
  const reload = useCallback(async (): Promise<EngineList | null> => {
    // The backend's own deadline for `components engines` is 60 s; the answer gets 5 s more to arrive.
    const read = ++latest.current;
    const signal = typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function' ? AbortSignal.timeout(65_000) : undefined;
    try {
      const value = await api.get<EngineList>('/api/engines', signal);
      if (read !== latest.current) return value;
      setList(value);
      setFailed(false);
      setFailDetail('');
      return value;
    } catch (e) {
      if (read === latest.current) {
        setFailed(true);
        const body = e instanceof ApiError ? e.body as { details?: string } | undefined : undefined;
        setFailDetail(body?.details || (e instanceof Error ? e.message : ''));
      }
      return null;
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
  return { list, failed, failDetail, reload };
}
