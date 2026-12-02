/** Text-only Hakua dialog transport for an exact Host-owned native load. */
import http from 'node:http';
import { isAbsolute } from 'node:path';
import { sameMemoryOrigin } from './llama-memory.mjs';
import { error, json, readBody, sameSecret } from './util.mjs';

const MAX_RESPONSE = 1024 * 1024;
const problem = (message, status = 400) => Object.assign(new Error(message), { status });
const local = req => sameMemoryOrigin(req) && ['127.0.0.1', '::1', '::ffff:127.0.0.1'].includes(req.socket?.remoteAddress);

function turnRequest(body) {
  const allowed = new Set(['runtimeId', 'messages', 'strata_memory', 'agent_memory', 'stream', 'max_tokens', 'temperature', 'top_p']);
  if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).some(key => !allowed.has(key))) {
    throw problem('Memory chat accepts text turns and sampling settings only.');
  }
  const messages = body.messages;
  if (!Array.isArray(messages) || messages.length < 1 || messages.length > 32 ||
      messages.some(m => !m || typeof m !== 'object' || Array.isArray(m) || Object.keys(m).sort().join(',') !== 'content,role' ||
        !['system', 'user', 'assistant'].includes(m.role) || typeof m.content !== 'string') ||
      messages.reduce((size, m) => size + m.content.length, 0) > 65536 ||
      messages.at(-1).role !== 'user' || !messages.at(-1).content.trim() || messages.at(-1).content.length > 16384) {
    throw problem('Memory chat needs a current text user message and at most 32 messages within 65536 characters.');
  }
  const consent = body.strata_memory;
  if (!consent || typeof consent !== 'object' || Array.isArray(consent) || Object.keys(consent).sort().join(',') !== 'read,store_summary,turn_id' ||
      typeof consent.read !== 'boolean' || typeof consent.store_summary !== 'boolean' ||
      typeof consent.turn_id !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(consent.turn_id)) {
    throw problem('Choose read and save consent for this memory turn.');
  }
  if (body.stream !== undefined && typeof body.stream !== 'boolean') throw problem('stream must be a boolean.');
  const maximum = body.max_tokens ?? 512;
  if (!Number.isInteger(maximum) || maximum < 1 || maximum > 4096) throw problem('max_tokens must be 1..4096.');
  const request = { messages: messages.map(m => ({ ...m })), strata_memory: { ...consent }, max_tokens: maximum,
    stream: false, n: 1, cache_prompt: false, strata_mcp: false, chat_template_kwargs: { enable_thinking: false } };
  for (const [name, limit] of [['temperature', 2], ['top_p', 1]]) {
    if (body[name] === undefined) continue;
    if (typeof body[name] !== 'number' || !Number.isFinite(body[name]) || body[name] < 0 || body[name] > limit) throw problem('Invalid memory chat sampling value.');
    request[name] = body[name];
  }
  return request;
}

// Direct node:http deliberately bypasses proxy environment variables and never follows redirects.
function nativeCompletion(target, body, signal) {
  return new Promise((resolveResult, reject) => {
    const payload = JSON.stringify({ ...body, model: target.model });
    const request = http.request({ hostname: '127.0.0.1', port: target.port, path: '/v1/chat/completions', method: 'POST',
      agent: false, signal, headers: { 'content-type': 'application/json', 'content-length': Buffer.byteLength(payload), authorization: `Bearer ${target.profileKey}` } }, response => {
      if (response.statusCode !== 200) {
        response.destroy();
        reject(problem('The native memory request was refused. Reopen memory chat after checking the model.', 502));
        return;
      }
      const chunks = []; let size = 0;
      response.on('data', chunk => {
        size += chunk.length;
        if (size > MAX_RESPONSE) { response.destroy(); reject(problem('The native memory response was too large.', 502)); }
        else chunks.push(chunk);
      });
      response.on('error', () => reject(problem('The native memory response ended before completion.', 502)));
      response.on('aborted', () => reject(problem('The native memory response ended before completion.', 502)));
      response.on('end', () => {
        try {
          const value = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
          const choice = value?.choices?.[0];
          if (value?.error || !Array.isArray(value?.choices) || value.choices.length !== 1 ||
              typeof choice?.message?.content !== 'string' || typeof choice.finish_reason !== 'string' ||
              choice.message.tool_calls || choice.message.function_call) throw new Error();
          resolveResult({ choices: [{ index: 0, message: { role: 'assistant', content: choice.message.content }, finish_reason: choice.finish_reason }] });
        } catch { reject(problem('The native model returned an invalid text response.', 502)); }
      });
    });
    request.on('error', () => reject(problem('The native memory request stopped before completion.', 502)));
    request.end(payload);
  });
}

export function createNativeHakuaChat({ target, agentMemoryBridge = null, timeoutMs = 600000, now = Date.now, sessionMs = 30 * 60 * 1000 } = {}) {
  const sessions = new Map(), active = new Map();
  function owned(instanceId) {
    let value;
    try { value = target(instanceId); } catch { throw problem('The native model changed. Load it and reopen memory chat.', 409); }
    if (!value || typeof value.runtimeId !== 'string' || !value.runtimeId || !value.instanceId ||
        !Number.isInteger(value.port) || value.port < 1024 || value.port > 65535 ||
        typeof value.profileKey !== 'string' || !/^[\x21-\x7e]{16,1024}$/.test(value.profileKey) ||
        typeof value.profileRoot !== 'string' || !isAbsolute(value.profileRoot) || typeof value.model !== 'string' || !value.model) {
      throw problem('This model has no owned local memory profile. Reopen its native memory page.', 409);
    }
    return value;
  }
  const sameLoad = session => {
    const current = owned(session.instanceId);
    if (['runtimeId', 'port', 'model', 'profileKey', 'profileRoot'].some(key => current[key] !== session[key])) {
      throw problem('The native model changed. Close and reopen memory chat.', 409);
    }
  };
  function access(instanceId) {
    const runtime = owned(instanceId);
    for (const [id, session] of sessions) if (now() - session.opened >= sessionMs) sessions.delete(id);
    while (sessions.size >= 32 && !sessions.has(runtime.runtimeId)) sessions.delete(sessions.keys().next().value);
    sessions.set(runtime.runtimeId, { ...runtime, opened: now() });
    return { profileKey: runtime.profileKey, profileRoot: runtime.profileRoot, runtimeId: runtime.runtimeId,
      localMemory: true, transport: 'native', ...(agentMemoryBridge ? { memorySessionId: agentMemoryBridge.openSession(runtime.runtimeId) } : {}) };
  }
  async function chat(req, res) {
    res.removeHeader('access-control-allow-origin');
    if (!local(req)) return error(res, 403, 'Open native memory chat in the local Strata app.');
    let body;
    try { body = await readBody(req, 512 * 1024); }
    catch { return error(res, 400, 'Memory chat needs a valid JSON request within 512 KiB.'); }
    const session = typeof body?.runtimeId === 'string' ? sessions.get(body.runtimeId) : null;
    const given = /^Bearer ([^\s]+)$/.exec(req.headers.authorization ?? '')?.[1] ?? '';
    if (!session || !sameSecret(given, session.profileKey)) return error(res, 401, 'A valid native memory session and key are required.');
    if (now() - session.opened >= sessionMs) return error(res, 409, 'Reopen native memory chat before continuing.');
    if (active.has(session.runtimeId)) return error(res, 409, 'Wait for this memory turn to finish or stop it.');
    let request;
    try { sameLoad(session); request = turnRequest(body); }
    catch (e) { return error(res, e.status ?? 400, e.message); }
    const abort = new AbortController();
    active.set(session.runtimeId, abort);
    const closed = () => abort.abort();
    res.once('close', closed); req.once('aborted', closed);
    let stale = false, timedOut = false;
    const timer = setTimeout(() => { timedOut = true; abort.abort(); }, timeoutMs);
    const watch = setInterval(() => { try { sameLoad(session); } catch { stale = true; abort.abort(); } }, 100);
    try {
      let agentMemoryResult = null;
      if (body.agent_memory !== undefined) {
        if (!agentMemoryBridge) throw problem('Agent memory lookup is unavailable in this installation.');
        try {
          agentMemoryResult = await agentMemoryBridge.recallForTurn({ consent: body.agent_memory, runtimeId: session.runtimeId, messages: request.messages, signal: abort.signal });
        } catch (e) {
          if (e?.status === 400 || e?.status === 409) throw e;
          agentMemoryResult = { status: 'unavailable', count: 0, context: '' };
        }
        if (agentMemoryResult.context) request.messages = [{ role: 'system', content: agentMemoryResult.context }, ...request.messages];
        if (request.messages.length > 32 || request.messages.reduce((size, m) => size + m.content.length, 0) > 65536) throw problem('The memory notes exceed this turn’s text budget.');
      }
      if (abort.signal.aborted) throw problem('The memory turn stopped before generation.', 409);
      sameLoad(session);
      const response = await nativeCompletion(session, request, abort.signal);
      sameLoad(session);
      if (abort.signal.aborted || res.destroyed) return;
      res.writeHead(200, { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' });
      if (agentMemoryResult) res.write(JSON.stringify({ type: 'agent-memory', status: agentMemoryResult.status, count: agentMemoryResult.count }) + '\n');
      res.write(JSON.stringify({ response }) + '\n');
      // Native Python deliberately keeps its public response unchanged: it does not report summary writeback status.
      res.end(JSON.stringify({ done: true, memory: request.strata_memory.store_summary ? 'unreported' : 'not-stored' }) + '\n');
    } catch (e) {
      if (!res.destroyed && !res.writableEnded) error(res, stale ? 409 : timedOut ? 504 : e.status ?? 502,
        stale ? 'The native model changed. Close and reopen memory chat.' : timedOut ? 'The native memory turn timed out.' : e.message);
    } finally {
      clearTimeout(timer); clearInterval(watch);
      res.off('close', closed); req.off('aborted', closed);
      active.delete(session.runtimeId);
    }
  }
  return { access, chat, close() { for (const abort of active.values()) abort.abort(); sessions.clear(); } };
}
