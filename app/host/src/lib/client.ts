import { userError } from './format';
import { monitorStream } from './monitor-stream';
/** Thin HTTP client for the Strata host. Zero deps, works in browser and Electron renderer. */

const BASE = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly body?: unknown,
  ) {
    super(userError(message));
    this.name = 'ApiError';
  }
}

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  // Bound short control requests, without timing out the system file chooser,
  // long-running storage moves or inference. Never replay a write here.
  const read = method === 'GET' || path === '/api/native/plan';
  const bounded = read || /^\/api\/(agent\/tools|tasks|skills)(?:[/?]|$)/.test(path);
  const deadline = !signal && bounded ? AbortSignal.timeout?.(30_000) : undefined;
  const controller = signal ?? deadline;
  const payload = body === undefined ? undefined : JSON.stringify(body);
  const unavailable = path === '/api/native/plan' ? 'Couldn’t check the download. Try again in a moment.'
    : read ? 'Couldn’t reach Strata. Check the connection and try again.'
    : 'Strata couldn’t confirm the change. Check whether it was saved before trying again.';
  let res: Response, text: string;
  try {
    res = await fetch(BASE + path, {
      method, signal: controller, body: payload,
      headers: body === undefined ? undefined : { 'content-type': 'application/json' },
    });
    text = await res.text();
  } catch (error) {
    // Caller cancellations are control flow. A timeout is a visible failure.
    if (signal?.aborted && signal.reason?.name !== 'TimeoutError') throw error;
    if (controller?.aborted || error instanceof TypeError) throw new ApiError(unavailable, 0);
    throw error;
  }
  let data: unknown;
  if (!text.trim() && res.ok && res.status !== 204 && res.status !== 205) throw new ApiError(unavailable, res.status);
  if (text.trim()) {
    try { data = JSON.parse(text); }
    catch {
      // Proxies can return HTML or full error pages, including with a 200.
      // Keep the status for callers and never render the response body.
      throw new ApiError(unavailable, res.status);
    }
  }
  if (!res.ok) {
    const message = (data as { error?: unknown } | undefined)?.error;
    throw new ApiError(typeof message === 'string' && message.trim() ? message : unavailable, res.status, data);
  }
  return data as T;
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => request<T>('GET', path, undefined, signal),
  post: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('POST', path, body, signal),
  patch: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('PATCH', path, body, signal),
  put: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('PUT', path, body, signal),
  del: <T>(path: string, signal?: AbortSignal) => request<T>('DELETE', path, undefined, signal),
};

export interface StreamEvent {
  event: string;
  data: Record<string, unknown>;
}

/** Subscribe to the host event stream. Returns an unsubscribe function. */
export function onEvent(handler: (e: StreamEvent) => void, onStatus?: (s: 'live' | 'offline') => void) {
  let source: EventSource;
  let seenAt = Date.now();
  const monitor = monitorStream(data => handler({ event: 'monitor', data }), signal => api.get('/api/monitor?monitor=delta', signal));
  const names = ['engine', 'monitor', 'models', 'native', 'image-models', 'runtime', 'providers', 'serving', 'download', 'log', 'setup', 'skills', 'task', 'goal', 'timeskip', 'plan', 'queue', 'chats', 'chat-wake', 'browser-view'];
  const connect = () => {
    source?.close();
    monitor.reset();
    seenAt = Date.now();
    // Older hosts ignore the option and continue to send ordinary monitor events.
    source = new EventSource(`${BASE}/api/events?monitor=delta`);
    source.addEventListener('monitor-update', ev => {
      seenAt = Date.now();
      try { monitor.receive(JSON.parse((ev as MessageEvent).data)); }
      catch { /* A missing sequence triggers recovery on the next update. */ }
    });
    for (const name of names) {
      source.addEventListener(name, ((ev: MessageEvent) => {
        seenAt = Date.now();
        try { handler({ event: name, data: JSON.parse(ev.data) as Record<string, unknown> }); }
        catch { /* Ignore malformed frames without losing valid state. */ }
      }) as EventListener);
    }
    source.addEventListener('open', () => { monitor.reset(); seenAt = Date.now(); onStatus?.('live'); });
    source.addEventListener('error', () => { monitor.reset(); onStatus?.('offline'); });
    source.addEventListener('message', ev => {
      seenAt = Date.now();
      try { handler({ event: 'message', data: JSON.parse((ev as MessageEvent).data) as Record<string, unknown> }); }
      catch { /* Ignore malformed frames. */ }
    });
  };
  connect();
  // The host sends monitor frames each second. Some proxies leave a dead SSE
  // socket open, so silence must also invalidate readings and retry the stream.
  // Pause the watchdog timer while the window is hidden (#6928) and check once when visible returns.
  let watchdog: ReturnType<typeof setInterval> | null = null;
  const isHidden = () => typeof document !== 'undefined' && (document.hidden === true || document.visibilityState === 'hidden');
  const checkStale = () => {
    if (Date.now() - seenAt <= 10000) return;
    onStatus?.('offline');
    connect();
  };
  const startWatchdog = () => {
    if (watchdog !== null || isHidden()) return;
    watchdog = setInterval(checkStale, 5000);
  };
  const stopWatchdog = () => {
    if (watchdog !== null) { clearInterval(watchdog); watchdog = null; }
  };
  const onVisibility = () => {
    if (isHidden()) stopWatchdog();
    else { checkStale(); startWatchdog(); }
  };
  startWatchdog();
  if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibility);
  return () => {
    stopWatchdog();
    monitor.reset();
    if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibility);
    source.close();
  };
}

/** POST a JSON body and consume an NDJSON/SSE-ish stream of JSON frames. */
export async function streamPost(
  path: string,
  body: unknown,
  onFrame: (frame: Record<string, unknown>) => void | 'terminal',
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => '');
    let detail: unknown;
    try { detail = JSON.parse(text); } catch { /* Non-JSON response. */ }
    throw new ApiError(text || `Stream failed (${res.status})`, res.status, detail);
  }
  const emit = (line: string) => {
    let frame: unknown;
    const invalid = 'Response interrupted. The host sent an invalid reply event.';
    try { frame = JSON.parse(line); } catch { throw new Error(invalid); }
    if (!frame || typeof frame !== 'object' || typeof (frame as { type?: unknown }).type !== 'string')
      throw new Error(invalid);
    return onFrame(frame as Record<string, unknown>);
  };
  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx: number;
      while ((idx = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, idx).trim();
        buffer = buffer.slice(idx + 1);
        // The consumer checks chat and request identity before accepting a terminal event.
        if (line && emit(line) === 'terminal') {
          void reader.cancel().catch(() => {});
          return;
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) emit(buffer);
  } catch (error) {
    // Release the host subscription if the consumer rejects a stale handshake.
    void reader.cancel().catch(() => {});
    throw error;
  } finally {
    reader.releaseLock();
  }
}
