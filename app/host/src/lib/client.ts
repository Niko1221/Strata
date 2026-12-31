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

/**
 * The host can send every chat answer over the event stream (server/chat-channel.mjs), because a browser opens only six connections to one host.
 * `null` until the stream has named its channel, and with an older host: an answer then has a connection of its own.
 */
interface Channel { id: string; at: string; readers: Map<string, { frame(frame: unknown): void; end(error?: Error): void }> }
let channel: Channel | null = null;
/** While the event stream is opening: an answer asked for now waits for the channel, or it would take a connection of its own for good. */
let opening: Promise<void> | null = null;
let streamCount = 0;
/** Tells the host that nobody reads this answer any more; without `stream` that the page closes. When it is not heard, the next frame of the answer asks again. */
const detach = (from: Channel, stream?: string) => void fetch(`${BASE}/api/chat/detach`, { method: 'POST', keepalive: true, headers: { 'content-type': 'application/json', 'x-strata-channel': from.id }, body: JSON.stringify({ stream }) }).catch(() => { if (stream) from.readers.delete(stream); });

/** Subscribe to the host event stream. Returns an unsubscribe function. */
export function onEvent(handler: (e: StreamEvent) => void, onStatus?: (s: 'live' | 'offline') => void) {
  let source: EventSource;
  let seenAt = Date.now();
  const monitor = monitorStream(data => handler({ event: 'monitor', data }), signal => api.get('/api/monitor?monitor=delta', signal));
  const names = ['engine', 'monitor', 'models', 'native', 'image-models', 'runtime', 'providers', 'serving', 'download', 'log', 'setup', 'skills', 'task', 'goal', 'timeskip', 'plan', 'queue', 'chats', 'workspaces', 'file-notice', 'chat-wake', 'chat-mode', 'agent', 'agent-card', 'browser-view'];
  let own: Channel | null = null;
  let away = 0;   // checks of the watchdog since the channel's connection broke, 0 while it stands
  // The turns go on in the host. The name tells the store that the page takes them over again (store.ts, startHost).
  const closed = () => Object.assign(new TypeError('Response interrupted. The connection closed before the reply finished.'), { name: 'ChannelClosed' });
  const lose = () => {
    const lost = own;
    own = null;
    away = 0;
    if (!lost) return;
    if (channel === lost) channel = null;
    for (const reader of [...lost.readers.values()]) reader.end(closed());
  };
  let opened = () => {};
  /** The connection is away. Answers wait for it: the host keeps their frames for a while and goes on after the last one this page has. */
  const broken = () => {
    monitor.reset();
    if (own) { away ||= 1; return; }
    if (opening) return;
    const mine = opening = new Promise<void>(resolve => { opened = resolve; });
    void mine.then(() => { if (opening === mine) opening = null; });
    setTimeout(opened, 5000);
  };
  const connect = () => {
    source?.close();
    broken();
    seenAt = Date.now();
    // Older hosts ignore the option and continue to send ordinary monitor events.
    source = new EventSource(`${BASE}/api/events?monitor=delta&chat=1${own ? `&resume=${encodeURIComponent(own.at)}` : ''}`);
    source.addEventListener('chat-channel', ev => {
      seenAt = Date.now();
      try {
        const { data, lastEventId } = ev as MessageEvent, { id, taken } = JSON.parse(data) as { id: string; taken?: string[] };
        if (own?.id !== id) { lose(); own = { id, at: '', readers: new Map() }; }
        own.at = lastEventId; channel = own; away = 0; opened();
        for (const stream of taken ?? []) own.readers.get(stream)?.frame({ type: 'turn-taken' });   // before the frames this page missed
      } catch { /* chats keep their own connections */ }
    });
    source.addEventListener('chat-frame', ev => {
      seenAt = Date.now();
      let part: { s?: string; f?: unknown; end?: boolean };
      try { part = JSON.parse((ev as MessageEvent).data); } catch { return; }
      if (!own) return;
      own.at = (ev as MessageEvent).lastEventId;
      const stream = String(part.s), reader = own.readers.get(stream);
      if (part.end) reader?.end();
      else if (reader) reader.frame(part.f);
      else { own.readers.set(stream, { frame() {}, end() {} }); detach(own, stream); }   // let go of while the host could not be told
    });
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
    source.addEventListener('open', () => {
      setTimeout(opened, 1000);   // an older host names no channel
      monitor.reset(); seenAt = Date.now(); onStatus?.('live');
    });
    source.addEventListener('error', () => { broken(); onStatus?.('offline'); });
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
  // While an answer comes over this stream, or the stream is away, it keeps watching: nothing else would notice that the host has let go of the answer.
  let watchdog: ReturnType<typeof setInterval> | null = null;
  const isHidden = () => typeof document !== 'undefined' && (document.hidden === true || document.visibilityState === 'hidden');
  const inUse = () => away > 0 || !!own?.readers.size;
  const checkStale = () => {
    if (isHidden() && !inUse()) { stopWatchdog(); return; }
    // 30 s without the host: it keeps the frames no longer. Counted in checks, because the clock goes on while the PC sleeps.
    if (away && ++away > 7) lose(); else if (Date.now() - seenAt <= 10000) return;
    onStatus?.('offline');
    connect();
  };
  const startWatchdog = () => {
    if (watchdog !== null || (isHidden() && !inUse())) return;
    watchdog = setInterval(checkStale, 5000);
  };
  const stopWatchdog = () => {
    if (watchdog !== null) { clearInterval(watchdog); watchdog = null; }
  };
  const onVisibility = () => {
    if (!isHidden()) { checkStale(); startWatchdog(); }
    else if (!inUse()) stopWatchdog();
  };
  startWatchdog();
  if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisibility);
  const leaving = () => { if (own) detach(own); };
  globalThis.addEventListener?.('pagehide', leaving);
  return () => {
    globalThis.removeEventListener?.('pagehide', leaving);
    stopWatchdog();
    monitor.reset();
    if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisibility);
    source.close();
    lose();
    opened();
  };
}

/** POST a JSON body and consume an NDJSON/SSE-ish stream of JSON frames. */
export async function streamPost(
  path: string,
  body: unknown,
  onFrame: (frame: Record<string, unknown>) => void | 'terminal',
  signal?: AbortSignal,
): Promise<void> {
  if (!channel && opening) await opening;
  if (signal?.aborted) throw (signal.reason as Error | undefined) ?? new DOMException('Stopped', 'AbortError');
  const carrier = channel, stream = carrier ? `s${++streamCount}` : '';
  let settled = false, failure: Error | undefined, wake = () => {};
  const ended = new Promise<void>(resolve => { wake = resolve; });
  // The first frames may arrive before the answer to the request itself.
  carrier?.readers.set(stream, {
    frame(frame) {
      if (settled) return;
      try { if (frame && typeof frame === 'object') onFrame(frame as Record<string, unknown>); }
      catch (error) { failure = error as Error; wake(); }
    },
    end(error) { if (!settled) { settled = true; failure ??= error; wake(); } },
  });
  const leave = () => {
    if (carrier?.readers.delete(stream) && !settled && channel === carrier) detach(carrier, stream);
  };
  let res: Response;
  try {
    res = await fetch(`${BASE}${path}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...(carrier ? { 'x-strata-channel': carrier.id, 'x-strata-stream': stream } : {}) },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) { leave(); throw error; }
  if (carrier && res.ok && res.headers.get('content-type')?.startsWith('application/json')) {
    void res.text().catch(() => {});   // an unread answer would keep its connection
    const abort = () => { failure ??= (signal!.reason as Error | undefined) ?? new DOMException('Stopped', 'AbortError'); wake(); };
    signal?.addEventListener('abort', abort, { once: true });
    if (signal?.aborted) abort();
    await ended;
    signal?.removeEventListener('abort', abort);
    leave();
    if (failure) throw failure;
    return;
  }
  carrier?.readers.delete(stream);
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
