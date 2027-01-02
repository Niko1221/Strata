/**
 * Response settings for agent turns.
 *
 * The chat's own path sends non-default Expert sampling (temperature, top-p, top-k, repeat penalty, seed) and the composer's thinking budget with
 * every request. The agent's requests are made by the Harness, which has no place for either, so they never reached the model. The agent's
 * model route goes through the small forwarding endpoint below (on this computer only), which adds exactly the fields that differ from the
 * defaults and passes everything else through untouched; with every setting at its default the request and the reply pass byte for byte.
 * Since TOOLCALL-B (0.2.16) the route is forwarded always, not only while a setting differs: the endpoint also reads, without changing
 * anything, whether the reply carries a tool call the server could not run (`strata_rejected_tool_calls`, `strata_unread_tool_markup`), so
 * the agent bridge can tell the model and let it go on (tool-fix.mjs). `STRATA_AGENT_FORWARD=0` restores the older choice (agent-bridge.mjs).
 *
 * Only a local model, or an OpenAI-style server on this computer or this network, is shaped: a cloud service would reject fields it does not know.
 */

import http from 'node:http';
import https from 'node:https';

/** The thinking budgets the composer offers (0 = no limit is not a budget). */
export const BUDGETS = Object.freeze([2048, 8192, 32768]);
const NATIVE_AGENT_COMPLETION_FLOOR = 1024;
/** The offered budget nearest to what a chat asks for (0 stays 0). */
export function nearestBudget(value) {
  const n = Number(value);
  if (!Number.isFinite(n) || n <= 0) return 0;
  return BUDGETS.reduce((best, b) => (Math.abs(b - n) < Math.abs(best - n) ? b : best), BUDGETS[0]);
}

/** Expert setting id -> request field, and the default each one has (the catalog's recommended value). */
const SAMPLING = Object.freeze({
  'sample.temp': ['temperature', 0.6],
  'sample.topP': ['top_p', 0.95],
  'sample.topK': ['top_k', 40],
  'sample.repeat': ['repeat_penalty', 1.05],
  'sample.seed': ['seed', -1],
});

/** The request fields for the Expert settings that are not at their default, or null when all are. */
export function samplingFromExpert(expert) {
  const out = {};
  for (const [id, [field, recommended]] of Object.entries(SAMPLING)) {
    const v = expert?.[id];
    if (typeof v === 'number' && Number.isFinite(v) && v !== recommended) out[field] = v;
  }
  if (expert?.['sample.speedProjection'] === false) out.experimental_speed_projection = false;
  const cap = Number(expert?.['sample.maxTokens']);
  if (Number.isFinite(cap) && cap > 0) out.max_tokens = Math.floor(cap);
  return Object.keys(out).length ? out : null;
}

const HY4_EFFORT_CLAMP = Object.freeze({
  none: 'no_think', off: 'no_think', no_think: 'no_think', disabled: 'no_think',
  minimal: 'high', min: 'high', low: 'high', medium: 'high', med: 'high', high: 'high', auto: 'high', default: 'high',
  xhigh: 'max', max: 'max', maximum: 'max',
});

/** Clamp any reasoning_effort on a Hy4-Flash request into its valid template set (no_think | [low] | high | [max]) so invalid efforts never reach strata-hy4 (#6680). */
export function clampHy4Effort(value, { allowLow = false, allowMax = true } = {}) {
  if (typeof value !== 'string') return value;
  const key = value.trim().toLowerCase();
  if (allowLow && key === 'low') return 'low';
  const mapped = HY4_EFFORT_CLAMP[key];
  if (mapped === 'max' && !allowMax) return 'high';
  return mapped ?? 'high';
}

function isImageContentPart(part) {
  return Boolean(part && typeof part === 'object' && /^(?:image_url|image|input_image)$/i.test(String(part.type ?? '')));
}

function hasImagePart(messages) {
  return messages.some(m => Array.isArray(m?.content) && m.content.some(isImageContentPart));
}

function isToolResultImageContainer(messages, idx) {
  const m = messages[idx];
  if (!m || !Array.isArray(m.content)) return false;
  if (m.role === 'tool') return true;
  // Some OpenAI-completions adapters wrap tool-returned images into a synthetic `role: "user"` message right after `role: "tool"`.
  if (m.role === 'user') {
    for (let j = idx - 1; j >= 0; j--) {
      const prevRole = messages[j]?.role;
      if (prevRole === 'user') continue;
      return prevRole === 'tool';
    }
  }
  return false;
}

/**
 * Keep only the `keepLatest` most recent tool-produced screenshots in multi-step agent history so local vision models
 * do not re-encode 5–15 superseded browser/canvas frames on every subsequent step. Genuine user-attached chat photos are untouched.
 */
export function pruneSupersededToolImages(messages, keepLatest = 1) {
  if (!Array.isArray(messages) || messages.length <= 2) return messages;
  const coords = [];
  const names = new Map(messages.flatMap(m => Array.isArray(m?.tool_calls) ? m.tool_calls : []).map(c => [c?.id, String(c?.function?.name ?? '')]));
  const browserLook = i => {                                  // every result of the step this picture belongs to came from a browser tool
    let j = i; while (j >= 0 && messages[j]?.role !== 'tool') j--;
    if (messages[i].role === 'user' && j !== i - 1) return false;
    if (messages[i].role === 'user' && !/^Attached image\(s\) from tool result|^Tool screenshot/.test(String(messages[i].content.find(p => p?.type === 'text')?.text ?? ''))) return false;
    for (; j >= 0 && messages[j]?.role === 'tool'; j--) if (!/browser/.test(names.get(messages[j].tool_call_id) ?? '')) return false;
    return true;
  };
  for (let i = 0; i < messages.length; i++) {
    if (!isToolResultImageContainer(messages, i) || !browserLook(i)) continue;
    const content = messages[i].content;
    for (let j = 0; j < content.length; j++) {
      if (isImageContentPart(content[j])) coords.push([i, j]);
    }
  }
  if (coords.length <= keepLatest) return messages;
  const drop = new Map();
  for (const [mi, pj] of coords.slice(0, coords.length - keepLatest)) {
    let set = drop.get(mi);
    if (!set) { set = new Set(); drop.set(mi, set); }
    set.add(pj);
  }
  return messages.map((m, mi) => {
    const indices = drop.get(mi);
    if (!indices) return m;
    return {
      ...m,
      content: m.content.map((part, pj) => (indices.has(pj)
        ? { type: 'text', text: '[Earlier screenshot omitted — latest view is included below]' }
        : part)),
    };
  });
}

function leadingInstructionCount(messages) {
  let count = 0;
  for (const m of messages) {
    if (m?.role === 'system' || m?.role === 'developer') count++;
    else break;
  }
  return count;
}

/**
 * The request body with the person's settings added. A field the request already carries is left alone (the Harness's own wins), the
 * thinking budget is only added while thinking is on, and an output cap only ever lowers the request's own.
 */
export function shapeBody(body, { sampling = null, budget = 0, nativeAgent = false, hy4 = false, hy41 = false, hy41TwoLevel = false } = {}) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return body;
  const out = { ...body };
  // Only the Strata-native tool descriptions. Manual already asks via
  // strata-gate. Plan cannot escalate. A redundant workspace-write on an
  // approved Write/Edit is rejected by upstream after the user's approval.
  // Never rewrite generated arguments, permissions or approval decisions.
  if (nativeAgent && Array.isArray(out.tools)) out.tools = out.tools.map(tool => {
    const fn = tool?.function, schema = fn?.parameters;
    if (!['write','edit'].includes(fn?.name) || !schema?.properties?.sandbox_permissions ||
        schema.required?.includes('sandbox_permissions')) return tool;
    const { sandbox_permissions, ...properties } = schema.properties;
    return { ...tool, function:{ ...fn, parameters:{ ...schema, properties } } };
  });
  const isHy41 = hy41 || /^hy4\.1-flash/i.test(String(out.model ?? ''));
  const isHy4 = hy4 || isHy41 || /^hy4-flash/i.test(String(out.model ?? ''));
  const isInkling = /^inkling-2-mini/i.test(String(out.model ?? ''));
  const isLing = /^(deepseek-v4\.1-flash|deepseek41|ling-3\.2-air|nemochonk|qwen4-35b-a3b)/i.test(String(out.model ?? ''));   // Standalone engines manage their own prefix cache
  const isGlimmer = /^(muse-glimmer|glimmer-)/i.test(String(out.model ?? ''));
  if (isHy4) {
    const clampOpts = { allowLow: isHy41 && !hy41TwoLevel, allowMax: !hy41TwoLevel };
    if (typeof out.reasoning_effort === 'string') out.reasoning_effort = clampHy4Effort(out.reasoning_effort, clampOpts);
    if (out.chat_template_kwargs && typeof out.chat_template_kwargs === 'object' && !Array.isArray(out.chat_template_kwargs)) {
      const ctk = { ...out.chat_template_kwargs };
      if (ctk.enable_thinking === false) {
        if (typeof ctk.reasoning_effort === 'string') ctk.reasoning_effort = 'no_think';
      } else if (typeof ctk.reasoning_effort === 'string') {
        ctk.reasoning_effort = clampHy4Effort(ctk.reasoning_effort, clampOpts);
        if (ctk.reasoning_effort === 'no_think') ctk.enable_thinking = false;
      }
      out.chat_template_kwargs = ctk;
    }
  }
  for (const [field, value] of Object.entries(sampling ?? {})) {
    if (field === 'max_tokens' || field === 'max_completion_tokens') continue;
    if (out[field] === undefined) out[field] = value;
  }
  if (sampling?.max_tokens) {
    for (const key of ['max_tokens', 'max_completion_tokens']) if (Number.isFinite(out[key])) out[key] = Math.min(out[key], sampling.max_tokens);
    if (out.max_tokens === undefined && out.max_completion_tokens === undefined) out.max_tokens = sampling.max_tokens;
  }
  const thinkingOff = out.chat_template_kwargs?.enable_thinking === false;
  if (budget > 0 && !thinkingOff && out.reasoning_budget_tokens === undefined) out.reasoning_budget_tokens = budget;
  // The SDK can estimate a one-token completion even when the rendered prompt fits.
  // A native server can make the final decision with its own tokenizer. An explicit
  // small Expert output limit still wins. Titles and tool-free calls keep their cap.
  if (nativeAgent && Array.isArray(out.tools) && out.tools.length
      && !(sampling?.max_tokens > 0 && sampling.max_tokens < NATIVE_AGENT_COMPLETION_FLOOR)) {
    const field = out.max_completion_tokens > 0 ? 'max_completion_tokens' : 'max_tokens';
    if (Number.isSafeInteger(out[field]) && out[field] > 0) {
      out[field] = Math.max(out[field], NATIVE_AGENT_COMPLETION_FLOOR);
      out.strata_min_completion_tokens = NATIVE_AGENT_COMPLETION_FLOOR;
    }
  }
  // Prune superseded tool/browser screenshots on multi-step local agent turns so context & prefill stay fast.
  if (nativeAgent && Array.isArray(out.messages) && out.messages.length > 2) {
    out.messages = pruneSupersededToolImages(out.messages, 1);
  }
  // Pin the shared system + tool-schema prefix on Turn 1 of an agent session so every new chat and subagent reuses the ~10.8K root checkpoint.
  // Inkling-2 handles its own chunk-aligned prefix pinning inside serve/server.py via STRATA_INKLING_SHARED_PREFIX=1.
  if (nativeAgent && !isHy4 && !isInkling && !isGlimmer && !isLing && out.strata_prefix === undefined
      && Array.isArray(out.tools) && out.tools.length > 0
      && Array.isArray(out.messages) && out.messages.length >= 2
      && !out.messages.some(m => m?.role === 'assistant' || m?.role === 'tool')
      && !hasImagePart(out.messages)) {
    const lead = leadingInstructionCount(out.messages);
    if (lead > 0 && lead < out.messages.length) out.strata_prefix = { messages: lead };
  }
  return out;
}

/** An address on this computer or on a private network: where the person's own model servers live. */
export function isPrivateHost(url) {
  let host;
  try { host = new URL(url).hostname.toLowerCase(); } catch { return false; }
  host = host.replace(/^\[|\]$/g, '');
  // A name without a dot (nas) and these endings never lead to the internet, and neither do fc00::/7 and fe80::/10.
  if (/^[^.:]+$|\.(?:local|localhost|lan|home|home\.arpa|internal|fritz\.box)$|^::1?$|^0\.0\.0\.0$|^f[cd][0-9a-f]{2}:|^fe[89ab][0-9a-f]:/.test(host)) return true;
  const m = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(host);
  if (!m) return false;
  const [a, b] = [Number(m[1]), Number(m[2])];
  return a === 127 || a === 10 || (a === 192 && b === 168) || (a === 172 && b >= 16 && b <= 31) || (a === 169 && b === 254) || (a === 100 && b >= 64 && b <= 127);
}

const HOP = new Set(['host', 'connection', 'content-length', 'transfer-encoding', 'keep-alive', 'upgrade', 'proxy-connection']);

const MARKER_HINT = /strata_(?:rejected_tool_calls|unread_tool_markup)/;

/** The two fields of one reply object, wherever the server puts them: top level (chat chunk or body, Anthropic message_delta or message), or the response object (/v1/responses). */
export function markersOf(obj) {
  if (!obj || typeof obj !== 'object') return null;
  for (const o of [obj, obj.response, obj.message]) {
    if (!o || typeof o !== 'object') continue;
    const rejected = Array.isArray(o.strata_rejected_tool_calls) && o.strata_rejected_tool_calls.length ? o.strata_rejected_tool_calls : null;
    const unread = o.strata_unread_tool_markup && typeof o.strata_unread_tool_markup === 'object' ? o.strata_unread_tool_markup : null;
    if (rejected || unread) return { rejected, unread };
  }
  return null;
}

/** The text of a chat message's content (a string, or text parts). */
const contentText = c => (typeof c === 'string' ? c : Array.isArray(c) ? c.map(p => (typeof p?.text === 'string' ? p.text : '')).join('') : '');

/** What a request asked: its user-role texts (newest last) and the tool names it declared. Read only when a reply carried a marker. */
export function requestFacts(body) {
  let doc;
  try { doc = JSON.parse(Buffer.isBuffer(body) ? body.toString('utf8') : String(body ?? '')); } catch { return { users: [], declared: [] }; }
  const users = (Array.isArray(doc?.messages) ? doc.messages : []).filter(m => m?.role === 'user').map(m => contentText(m.content));
  if (Array.isArray(doc?.input)) for (const m of doc.input) if (m?.role === 'user') users.push(contentText(m.content));
  const declared = (Array.isArray(doc?.tools) ? doc.tools : []).map(t => t?.function?.name ?? t?.name).filter(n => typeof n === 'string' && n);
  return { users, declared };
}

/**
 * Reads a reply as it passes, without changing it: SSE lines (`data: {...}`) or one JSON body. Only a line that names one of the two fields is
 * parsed, so an ordinary reply costs a substring search per line. `found(markers)` is called the moment a marker is read (before those bytes are
 * passed on), at most once per reply.
 */
export class MarkerTap {
  constructor({ found, sse = true, limit = 8 << 20 }) {
    this.found = found; this.sse = sse; this.limit = limit;
    this.decoder = new TextDecoder('utf-8'); this.line = ''; this.body = ''; this.done = false; this.overflow = false;
  }
  #take(text) {
    if (this.done || !MARKER_HINT.test(text)) return;
    let obj = null;
    try { obj = JSON.parse(text); } catch { return; }
    const m = markersOf(obj);
    if (m) { this.done = true; this.found(m); }
  }
  push(chunk) {
    if (this.done) return;
    const text = this.decoder.decode(chunk, { stream: true });
    if (!this.sse) { if (!this.overflow) { this.body += text; if (this.body.length > this.limit) { this.overflow = true; this.body = ''; } } return; }
    this.line += text;
    let at;
    while ((at = this.line.indexOf('\n')) >= 0) {
      const one = this.line.slice(0, at).replace(/\r$/, '');
      this.line = this.line.slice(at + 1);
      if (one.startsWith('data:')) this.#take(one.slice(5).trim());
    }
    if (this.line.length > this.limit) this.line = '';
  }
  end() {
    if (this.done) return;
    const rest = this.decoder.decode();
    if (!this.sse) { if (!this.overflow) this.#take(this.body + rest); return; }
    const one = (this.line + rest).replace(/\r$/, '');
    if (one.startsWith('data:')) this.#take(one.slice(5).trim());
  }
}

/**
 * The forwarding endpoint. `targetOf(key)` gives the real base address of a shaped route (or null), `samplingNow()` the Expert fields that
 * differ from the defaults right now. Called for `/api/internal/agent-llm/<key>/<path>`; this computer's own address only.
 * `onMarker({key, at, users, declared, rejected, unread})` hears of a reply whose tool call could not run (the agent bridge turns it into a tool
 * error for the model, TOOLCALL-B). `onRefused(key, text)` hears of a 503. The reply's bytes are passed on unchanged either way.
 */
export function createLlmProxy({ targetOf, samplingNow, onMarker = null, onBytes = null, onRefused = null }) {
  return function handle(req, res, key, rest) {
    const remote = req.socket?.remoteAddress ?? '';
    if (!/^(::1|127\.|::ffff:127\.)/.test(remote)) { res.writeHead(403, { 'content-type': 'application/json' }); res.end(JSON.stringify({ error: 'This endpoint is for the assistant on this computer only.' })); return; }
    const resolved = targetOf(key);
    const base = typeof resolved === 'string' ? resolved : resolved?.baseUrl ?? null;
    if (!base) {
      if (/^strata-local(?:-|~|$)/.test(key)) {
        res.writeHead(503, { 'content-type': 'application/json', 'retry-after': '1' });
        res.end(JSON.stringify({ error: 'Local model route unavailable.' }));
      } else {
        res.writeHead(404, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ error: 'Unknown model route.' }));
      }
      return;
    }
    const hy4 = Boolean(typeof resolved === 'object' && resolved?.hy4);
    const hy41 = Boolean(typeof resolved === 'object' && resolved?.hy41);
    const hy41TwoLevel = Boolean(typeof resolved === 'object' && resolved?.hy41TwoLevel);
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('error', () => res.destroy());
    req.on('end', () => {
      const current = targetOf(key);
      if ((typeof current === 'string' ? current : current?.baseUrl ?? null) !== base) {
        res.writeHead(409, { 'content-type':'application/json' });
        res.end(JSON.stringify({ error:'The model changed while preparing this request.' }));
        return;
      }
      let body = Buffer.concat(chunks);
      const sent = body;
      const budget = nearestBudget(req.headers['x-strata-budget']);
      const sampling = samplingNow();
      const nativeAgent = /^strata-local(?:-|~|$)/.test(key);
      // Only the app's native routes advertise the completion floor. A user's compatible API keeps its own contract.
      const passthrough = nativeAgent && !key.includes('~');
      if (!passthrough && req.method === 'POST' && /\/chat\/completions\/?$/.test(rest) && body.length && (budget || sampling || nativeAgent || hy4 || hy41 || /hy4(?:\.1)?-flash/i.test(body.toString('utf8', 0, Math.min(body.length, 512))))) {
        try { body = Buffer.from(JSON.stringify(shapeBody(JSON.parse(body.toString('utf8')), { sampling, budget, nativeAgent, hy4, hy41, hy41TwoLevel }))); } catch { /* not JSON: pass it on untouched */ }
      }
      // The route's address is the model's own base (it ends in /v1): the assistant's /v1 is that same prefix.
      const target = new URL(base.replace(/\/+$/, '') + rest.replace(/^\/v1(?=\/|$|\?)/, ''));
      const headers = {};
      for (const [k, v] of Object.entries(req.headers)) if (!HOP.has(k) && !k.startsWith('x-strata-')) headers[k] = v;
      headers['content-length'] = String(body.length);
      const lib = target.protocol === 'https:' ? https : http;
      const upstream = lib.request(target, { method: req.method, headers }, reply => {
        const out = { ...reply.headers }; delete out['transfer-encoding']; delete out.connection;
        res.writeHead(reply.statusCode ?? 502, out);
        // Read the reply for the two markers as it passes (this listener runs before pipe's own, so a marker is known before the assistant
        // has the reply's end). An encoded body (gzip) is not read.
        const type = String(reply.headers['content-type'] ?? '');
        if (onBytes) reply.on('data', () => onBytes(key));
        if (onRefused && reply.statusCode === 503) { let said = ''; reply.on('data', c => { if (said.length < 4096) said += c; }); reply.on('end', () => onRefused(key, said)); }
        if (onMarker && req.method === 'POST' && !reply.headers['content-encoding'] && (reply.statusCode ?? 0) < 300 && /event-stream|json/i.test(type)) {
          const tap = new MarkerTap({ sse: /event-stream/i.test(type), found: m => {
            try { onMarker({ key, at: Date.now(), ...requestFacts(sent), ...m }); } catch { /* the reply goes on regardless */ }
          } });
          reply.on('data', c => tap.push(c));
          reply.on('end', () => tap.end());
        }
        if (/event-stream/i.test(type) && !reply.headers['content-encoding']) {
          let tail = '', finished = false, timer = null;
          reply.on('data', c => {
            tail = (tail + c.toString('latin1')).slice(-4096);
            finished ||= /"finish_reason"\s*:\s*"[^"]/.test(tail);   // some servers write an empty word in every piece
            clearTimeout(timer);
            if (finished) timer = setTimeout(() => { reply.unpipe(res); res.end('\n\ndata: [DONE]\n\n'); upstream.destroy(); }, 5000);
          });
          reply.on('close', () => clearTimeout(timer));
        }
        reply.pipe(res);
        reply.on('error', () => res.destroy());
      });
      upstream.on('error', e => { if (!res.headersSent) { res.writeHead(502, { 'content-type': 'application/json' }); res.end(JSON.stringify({ error: `The model server could not be reached: ${e.message}` })); } else res.destroy(); });
      // The assistant stopped waiting (Stop): stop the model too.
      res.on('close', () => { if (!res.writableEnded) upstream.destroy(); });
      upstream.end(body);
    });
  };
}
