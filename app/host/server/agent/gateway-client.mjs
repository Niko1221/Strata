/**
 * A client for the Harness Gateway (the `dsh web` HTTP + WebSocket surface).
 *
 * Two carriers, both authenticated by the cookie the launch URL's token buys:
 *   - HTTP unary RPC:   POST /api/<method>  with the gateway's envelope
 *   - WebSocket mux:    /api/remote.mux     carrying many independent logical streams
 *
 * The streams used here are `$events` (Host notifications and the approval waterfall) and
 * `session/follow` (a session's durable event log plus live assistant frames).
 *
 * Node 24's global WebSocket accepts a `headers` option, which is how the cookie reaches the upgrade.
 * No dependency is added to the host.
 */

import { request } from 'node:http';
import { json as readJson } from 'node:stream/consumers';

export class GatewayError extends Error {
  constructor(message, { code = 'gateway/error', details } = {}) {
    super(message);
    this.name = 'GatewayError';
    this.code = code;
    this.details = details;
  }
}

const COMPACT_RPC_TIMEOUT_MS = 60 * 60 * 1000;

async function gatewayBody(method, status, read) {
  try { return await read(); }
  catch { throw new GatewayError(`${method}: the agent returned a non-JSON answer (HTTP ${status})`, { code: 'gateway/bad-response' }); }
}

// The local Harness replies to /compact only when it finishes. Its cold prefill can outlast fetch's five-minute header timeout.
function postCompact(url, headers, payload, signal) {
  const deadline = AbortSignal.timeout(COMPACT_RPC_TIMEOUT_MS);
  const body = Buffer.from(payload);
  return new Promise((resolve, reject) => {
    const req = request(url, {
      method: 'POST', agent: false, signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
      headers: { ...headers, 'content-length': body.byteLength },
    }, res => {
      const status = res.statusCode;
      if (status === 401) { res.resume(); resolve({ status }); return; }
      gatewayBody('commands/execute', status, () => readJson(res)).then(body => resolve({ status, body }), reject);
    });
    req.once('error', reject);
    req.end(body);
  });
}

export class GatewayClient {
  #base; #token; #cookie = null; #rpcId = 0; #ws = null; #wsReady = null; #streams = new Map(); #nextStream = 0;
  #closed = false; #reconnectTimer = null; #onState; #log;

  /**
   * @param {{baseUrl: string, token: string, onState?: (state: 'open'|'closed') => void, log?: (text: string) => void}} options
   */
  constructor({ baseUrl, token, onState = () => {}, log = () => {} }) {
    this.#base = baseUrl.replace(/\/+$/, '');
    this.#token = token;
    this.#onState = onState;
    this.#log = log;
  }

  /** Exchange the launch token for the API cookie. */
  async connect({ signal } = {}) {
    const res = await fetch(`${this.#base}/?token=${encodeURIComponent(this.#token)}`, { redirect: 'manual', signal });
    const cookie = (res.headers.get('set-cookie') ?? '').split(';')[0];
    if (!cookie.startsWith('dsh-auth-')) throw new GatewayError(`the agent refused the launch token (HTTP ${res.status})`, { code: 'gateway/auth' });
    this.#cookie = cookie;
  }

  /** One unary call. Resolves with the value, rejects with a GatewayError carrying the gateway's code. */
  async rpc(method, args = {}, { signal } = {}, renewed = false) {
    if (!this.#cookie) throw new GatewayError('not connected', { code: 'gateway/not-connected' });
    const rpcId = `h${++this.#rpcId}`;
    const url = `${this.#base}/api/${method}`;
    const headers = { 'content-type': 'application/json', cookie: this.#cookie };
    const payload = JSON.stringify({ type: 'client-request', rpcId, method, payload: { args } });
    let body, status;
    if (method === 'commands/execute' && args?.line === '/compact') {
      ({ body, status } = await postCompact(url, headers, payload, signal));
    } else {
      const res = await fetch(url, { method: 'POST', headers, body: payload, signal });
      status = res.status;
      if (status === 401) await res.body?.cancel(); else body = await gatewayBody(method, status, () => res.json());
    }
    // The cookie ends after 30 days, and is refused while the clock is behind its issue time. The gateway refuses it before the
    // handler runs, and the launch token lives as long as the process: renew the cookie and send the call once more.
    if (status === 401 && !renewed && !this.#closed) { await this.connect({ signal }); return this.rpc(method, args, { signal }, true); }
    const result = body?.result;
    if (!result?.ok) {
      const e = result?.error ?? {};
      throw new GatewayError(`${method}: ${e.message ?? `HTTP ${status}`}`, { code: e.code ?? 'gateway/error', details: e.details });
    }
    return result.value;
  }

  /**
   * Open a logical stream on the mux. Handlers: `onItem(value)`, `onEnd()`, `onError(error)`.
   * The stream is re-opened after a socket reconnect and `onItem` receives it from the start again
   * (a `session/follow` opens with a fresh snapshot, so callers de-duplicate by sequence number).
   */
  openStream(endpoint, args, handlers) {
    const streamId = `s${++this.#nextStream}`;
    const entry = { streamId, endpoint, args, ...handlers, closed: false };
    // A stream opened on a gateway that is closed (a Harness the bridge already replaced) can never deliver: the owner is told, so a turn
    // that follows it ends with a plain error instead of waiting for items that will not come.
    if (this.#closed) {
      entry.closed = true;
      queueMicrotask(() => handlers.onError?.(new GatewayError('the agent connection was closed', { code: 'gateway/closed' })));
      return { streamId, close: () => {} };
    }
    this.#streams.set(streamId, entry);
    // A socket that fails to open is retried by the reconnect below, which tells the owner when that fails too; a client closed before the stream
    // was ever opened retries nothing, and close() tells the owner (so a follower is never left waiting on a connection that is gone).
    void this.#ensureSocket().then(() => this.#sendOpen(entry), () => {});
    return {
      streamId,
      close: () => {
        entry.closed = true;
        this.#streams.delete(streamId);
        if (this.#ws?.readyState === 1) {
          try { this.#ws.send(JSON.stringify({ type: 'cancel', streamId })); } catch { /* socket going away */ }
        }
      },
    };
  }

  /** Answer one forwarded approval waterfall. `outcome` is `allowed-once`, `rejected`, or `next`. */
  async answerEvent({ clientId, eventId, outcome }, { signal } = {}) {
    const wire = outcome === 'next' ? { kind: 'next' } : { kind: 'result', value: outcome };
    return this.rpc('$events/result', { clientId, eventId, outcome: wire }, { signal });
  }

  /** True once close() was called: nothing opened on this client afterwards can deliver. */
  get closed() { return this.#closed; }

  close() {
    this.#closed = true;
    clearTimeout(this.#reconnectTimer);
    const neverOpened = [];
    for (const s of this.#streams.values()) { s.closed = true; if (!s.opened) neverOpened.push(s); }
    this.#streams.clear();
    for (const s of neverOpened) queueMicrotask(() => s.onError?.(new GatewayError('the agent connection was closed before the stream opened', { code: 'gateway/closed' })));
    try { this.#ws?.close(); } catch { /* already closed */ }
    this.#ws = null;
  }

  // -- socket ---------------------------------------------------------------------------------------

  #ensureSocket() {
    if (this.#closed) return Promise.reject(new GatewayError('closed', { code: 'gateway/closed' }));
    if (this.#ws && this.#ws.readyState === 1) return Promise.resolve();
    if (this.#wsReady) return this.#wsReady;
    this.#wsReady = new Promise((resolve, reject) => {
      const url = `${this.#base.replace(/^http/, 'ws')}/api/remote.mux`;
      const ws = new WebSocket(url, { headers: { cookie: this.#cookie } });
      this.#ws = ws;
      ws.onopen = () => {
        if (this.#ws !== ws || this.#closed) { ws.close(); reject(new GatewayError('closed', { code: 'gateway/closed' })); return; }
        this.#wsReady = null;
        // A subscriber may have requested a replacement while the previous
        // socket was still closing, before its reconnect timer was scheduled.
        for (const entry of this.#streams.values()) this.#sendOpen(entry);
        this.#onState('open');
        resolve();
      };
      ws.onmessage = e => { if (this.#ws === ws && !this.#closed) this.#onMessage(String(e.data)); };
      ws.onerror = () => { /* the close handler reports it */ };
      ws.onclose = () => {
        if (this.#ws !== ws) { reject(new GatewayError('closed', { code: 'gateway/closed' })); return; }
        const wasReady = this.#wsReady;
        this.#wsReady = null;
        if (this.#ws === ws) this.#ws = null;
        this.#onState('closed');
        if (wasReady) reject(new GatewayError('the agent socket closed before it opened', { code: 'gateway/socket' }));
        if (this.#closed) return;
        // Streams are re-opened by a new socket; a dropped socket must not strand a follower.
        clearTimeout(this.#reconnectTimer);
        if (this.#streams.size) this.#reconnectTimer = setTimeout(() => {
          this.connect({ signal: AbortSignal.timeout(5000) }).catch(() => {}).then(() => this.#ensureSocket()).catch(() => {
            for (const s of [...this.#streams.values()]) s.onError?.(new GatewayError('the agent socket could not be re-opened', { code: 'gateway/socket' }));
          });
        }, 500);
      };
    });
    return this.#wsReady;
  }

  #sendOpen(entry) {
    // A new subscription can open the replacement socket before the reconnect
    // timer fires. Each logical stream gets exactly one open on each socket.
    if (entry.closed || this.#ws?.readyState !== 1 || entry.socket === this.#ws) return;
    entry.socket = this.#ws;
    entry.opened = true;
    this.#ws.send(JSON.stringify({ type: 'open', streamId: entry.streamId, endpoint: entry.endpoint, payload: { args: entry.args } }));
  }

  #onMessage(text) {
    let m; try { m = JSON.parse(text); } catch { return; }
    const s = this.#streams.get(m.streamId);
    if (!s) return;
    // No single event ends the app: only the stream it came in. A follower that first reads missed events gives back a promise.
    const unread = e => { this.#log(`agent · an event of ${s.endpoint} could not be read: ${e.stack}`); s.onError?.(new GatewayError('an event could not be read')); };
    if (m.type === 'item') try { s.onItem?.(m.value)?.catch?.(unread); } catch (e) { unread(e); }
    else if (m.type === 'end') { this.#streams.delete(s.streamId); s.onEnd?.(); }
    else if (m.type === 'error') s.onError?.(new GatewayError(m.error?.message ?? 'stream failed', { code: m.error?.code, details: m.error?.details }));
  }
}
