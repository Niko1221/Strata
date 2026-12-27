/** Shared helpers for the Strata host. */
import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { whichCommand } from './platform-paths.mjs';

export const exec = promisify(execFile);
export const uid = (prefix = 'id') => `${prefix}_${randomUUID().slice(0, 8)}`;
export const nowIso = () => new Date().toISOString();
export const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
export const round = (n, d = 1) => Number(n.toFixed(d));

export function json(res, status, body) {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
    'cache-control': 'no-store',
  });
  res.end(payload);
}

export function error(res, status, message, extra = {}) {
  json(res, status, { error: message, ...extra });
}

/**
 * Two secrets compared in constant time (#4535). Both sides are hashed first, so the comparison always runs over two
 * 32-byte digests: neither the content nor the length of the given value can end it early. Anything that is not a
 * non-empty string never matches (an empty secret is "not set", not "equal to an empty header").
 */
export function sameSecret(given, wanted) {
  const ok = typeof given === 'string' && typeof wanted === 'string' && given.length > 0 && wanted.length > 0;
  const digest = value => createHash('sha256').update(typeof value === 'string' ? value : '', 'utf8').digest();
  return timingSafeEqual(digest(given), digest(wanted)) && ok;
}

/**
 * The request's URL, or null when the request cannot be read as one (#4397). The Host header is the caller's: an empty
 * value, one with a space, a path, credentials or an unclosed bracket used to make `new URL` throw before the routing
 * try/catch and end the whole process. A missing Host (HTTP/1.0) is read as localhost; a good one keeps its port and IPv6 form.
 */
export function requestUrl(req) {
  const host = req.headers?.host;
  try {
    let authority = 'localhost';
    if (host !== undefined) {
      if (typeof host !== 'string' || !host.trim() || /[\s/?#@\\]/.test(host)) return null;
      const base = new URL(`http://${host}`);
      if (!base.host || base.username || base.password || base.search || base.hash || base.pathname !== '/') return null;
      authority = host;
    }
    return new URL(req.url ?? '/', `http://${authority}`);
  } catch {
    return null;
  }
}

/** The answer to a request that could not be read as a URL: bounded, and the connection closes. */
export function badRequest(res) {
  if (res.headersSent) return res.end();
  const payload = '{"error":"bad_host"}';
  res.writeHead(400, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(payload), 'cache-control': 'no-store', connection: 'close' });
  res.end(payload);
}

export class InvalidJsonError extends Error {}
export class BodyTooLargeError extends Error {
  constructor(limit) {
    super('Request body too large');
    this.limit = limit;
  }
}

/** Inference request JSON body byte limit (#10675): 128 MiB by default for 1M-context agent sessions,
 *  configurable via `STRATA_MAX_BODY_MIB` (clamped 1..1024 MiB). */
export const DEFAULT_INFERENCE_BODY_MIB = 128;
export function inferenceBodyLimit(env = process.env) {
  const raw = env?.STRATA_MAX_BODY_MIB;
  if (raw !== undefined && raw !== null && String(raw).trim() !== '') {
    const mib = Number(raw);
    if (Number.isFinite(mib) && mib >= 1) return Math.round(Math.min(1024, mib) * 1024 * 1024);
  }
  return DEFAULT_INFERENCE_BODY_MIB * 1024 * 1024;
}

export async function readBody(req, limit = 4 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw new BodyTooLargeError(limit);
    chunks.push(chunk);
  }
  if (!chunks.length) return {};
  const raw = Buffer.concat(chunks).toString('utf8');
  try {
    return JSON.parse(raw);
  } catch {
    throw new InvalidJsonError('Body must be JSON');
  }
}

/** Run a command, returning stdout or '' when it is missing or fails. */
export async function probe(cmd, args = [], timeout = 4000) {
  try {
    const { stdout } = await exec(cmd, args, { timeout, maxBuffer: 4 * 1024 * 1024 });
    return stdout.trim();
  } catch {
    return '';
  }
}

/** Where `binary` is on PATH, or null. `/usr/bin/env which` on POSIX, System32\where.exe on Windows (first match). */
export async function which(binary, { env = process.env, platform = process.platform, run = probe } = {}) {
  const { command, args } = whichCommand(binary, env, platform);
  const out = await run(command, args);
  return out.split(/\r?\n/)[0].trim() || null;
}

/**
 * What may wait, unsent, for one event stream client (#6153). A window that stops reading (a hidden or suspended WebView, a frozen tab) leaves
 * its socket open, and Node keeps every frame it cannot send in memory. The host sends a monitor frame of about 100 KB every second, so one such
 * window filled the host's 4 GB heap in about 9 hours. A snapshot that the next one replaces is not queued behind an unsent one; any other
 * event may queue up to this much, then the client is let go: the page reconnects by itself and asks for the state again.
 */
export const EVENT_BACKLOG_MAX = 4 * 1024 * 1024;
/** A skipped monitor update forces a full snapshot on the next writable tick. */
const REPLACEABLE = new Set(['monitor']);

// The host keeps immutable samples and replaces its array on each tick. Phase
// changes can reuse the same array. Other sources can replace history wholesale,
// so never infer an overlap from timestamps alone.
function monitorUpdate(previous, value, seq) {
  const { history } = value;
  if (!previous || !history?.length) return;
  if (previous === history) return { seq, keep: history.length, value: { ...value, history: [] } };
  const keep = history.length - 1;
  if (keep > previous.length) return;
  const start = previous.length - keep;
  for (let i = 0; i < keep; ++i) if (previous[start + i] !== history[i]) return;
  return { seq, keep, value: { ...value, history: [history.at(-1)] } };
}

const sse = (event, payload) => `event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`;

/** Minimal SSE hub. */
export class EventHub {
  // null for legacy readers, otherwise the last monitor sequence written.
  #clients = new Map();
  #monitorSeq = 0;
  #history;

  add(res, { monitorDelta = false } = {}) {
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
      'x-accel-buffering': 'no',
    });
    res.write(': connected\n\n');
    this.#clients.set(res, monitorDelta ? -1 : null);
    const cleanup = () => {
      clearInterval(ping);
      this.#clients.delete(res);
    };
    const ping = setInterval(() => {
      if (res.destroyed || res.writableEnded) { cleanup(); return; }
      if (!res.writableNeedDrain) {
        try { res.write(': ping\n\n'); } catch { cleanup(); }
      }
    }, 15000);
    ping.unref?.();
    res.on('close', cleanup);
    res.on('error', cleanup);
  }

  send(event, payload) {
    if (!this.#clients.size) return;
    // Serialize only the variants in use, once each regardless of tab count.
    const monitor = event === 'monitor';
    const seq = monitor ? ++this.#monitorSeq : 0;
    let frame, snapshot, update;
    for (const [res, last] of [...this.#clients]) {
      try {
        if (res.destroyed || res.writableEnded) { this.#clients.delete(res); continue; }
        if (res.writableNeedDrain && REPLACEABLE.has(event)) continue;
        if (res.writableLength > EVENT_BACKLOG_MAX) { this.#clients.delete(res); res.destroy(); continue; }
        if (!monitor || last === null) {
          res.write(frame ??= sse(event, payload));
          continue;
        }
        if (last === seq - 1 && update === undefined) {
          const delta = monitorUpdate(this.#history, payload, seq);
          update = delta ? sse('monitor-update', delta) : null;
        }
        if (last === seq - 1 && update) res.write(update);
        else res.write(snapshot ??= sse('monitor-update', { seq, value: payload }));
        this.#clients.set(res, seq);
      } catch {
        this.#clients.delete(res);
      }
    }
    if (monitor) this.#history = payload.history;
  }

  get size() {
    return this.#clients.size;
  }

  monitorSnapshot(value) {
    return { seq: this.#monitorSeq, value };
  }
}

/** The raw bytes of a request body (an upload), up to `limit`. */
export async function readRaw(req, limit = 16 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw new Error('That upload is too big.');
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}
