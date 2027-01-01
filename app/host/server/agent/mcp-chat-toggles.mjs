/**
 * Per-chat MCP tool toggles & context token cost calculation (#7935, #8924, #11206, PR #11207 / G-19).
 *
 * Opt-in (OFF by default via Settings -> perChatMcpToggles). When enabled:
 * - Calculates each connected MCP server's tool count & estimated context token cost using the same
 *   4 chars/token heuristic as `context-budget.mjs` (`CHARS_PER_TOKEN`).
 * - Stores per-chat disabled server names in `<dataDir>/agent/chat-mcp-toggles.json` (indexed by
 *   both chatId and Harness sessionId so `strata-context.mjs` filters `options.tools` per chat without
 *   affecting other chats or the default byte-identical prompt when OFF).
 */
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { CHARS_PER_TOKEN } from './context-budget.mjs';
import { agentEnvironment } from './harness-runtime.mjs';
import { negotiateMcpConnection } from './mcp-protocol.mjs';

const BLOCK_OVERHEAD = 4;
const MAX_CACHED_TOOLS_PER_SERVER = 200;
const MAX_TOOL_DESCRIPTION_CHARS = 2000;
const MAX_TOOL_SCHEMA_CHARS = 32768;

/** Extract MCP server name from a Harness/Strata tool name (`mcp__<server>__<tool>`), or null for built-in tools. */
export function serverNameFromTool(toolName) {
  if (typeof toolName !== 'string' || !toolName.startsWith('mcp__')) return null;
  const rest = toolName.slice(5);
  const split = rest.indexOf('__');
  if (split <= 0) return null;
  return rest.slice(0, split);
}

/** Estimate prompt token cost of one MCP server's tool definitions (matching context-budget.mjs). */
export function estimateMcpServerTokens(tools) {
  if (!Array.isArray(tools) || !tools.length) return 0;
  let chars = 0;
  for (const tool of tools) {
    if (typeof tool === 'string') {
      // Name-only fallback: realistic JSON schema overhead per tool is ~220 chars (~55 tokens).
      chars += tool.length + 200;
    } else if (tool && typeof tool === 'object') {
      const serialized = JSON.stringify(tool);
      // Native /mcp lists sometimes omit full `inputSchema`; add conservative floor if only name+description present.
      const hasSchema = Boolean(tool.parameters || tool.inputSchema || tool.input_schema);
      chars += hasSchema ? serialized.length : serialized.length + 140;
    }
  }
  return Math.ceil(chars / CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
}

/**
 * Filter an array of tool definitions for a chat session by removing tools belonging to disabled MCP servers.
 * Returns the original array reference unchanged when `disabledServers` is empty (zero prompt drift by default).
 */
export function filterToolsForSession(tools, disabledServers) {
  if (!Array.isArray(tools) || !tools.length) return tools;
  const off = disabledServers instanceof Set
    ? disabledServers
    : new Set((Array.isArray(disabledServers) ? disabledServers : []).map(s => String(s).trim().toLowerCase()).filter(Boolean));
  if (!off.size) return tools;
  const kept = tools.filter(tool => {
    const server = serverNameFromTool(tool?.name);
    if (!server) return true;
    const lower = server.toLowerCase();
    // Match both exact Harness name (`custom-foo`) and user display name (`foo`).
    return !off.has(lower) && !off.has(lower.replace(/^custom-/, ''));
  });
  return kept.length === tools.length ? tools : kept;
}

/** Read disabled MCP servers for a Harness session from the host toggle file (safe sync read inside plugin). */
export function readDisabledServersForSession(filePath, sessionId) {
  if (!filePath || !sessionId || !existsSync(filePath)) return null;
  try {
    const raw = JSON.parse(readFileSync(filePath, 'utf8'));
    if (raw?.enabled !== true) return null;
    const list = raw?.bySession?.[String(sessionId)];
    if (!Array.isArray(list) || !list.length) return null;
    return new Set(list.map(s => String(s).trim().toLowerCase()).filter(Boolean));
  } catch {
    return null;
  }
}

/** Summarize connected MCP servers with tool counts, estimated context tokens, enabled state, and >25% warning. */
export function summarizeChatMcpServers(servers, disabledList = [], contextWindow = 0) {
  const off = new Set((Array.isArray(disabledList) ? disabledList : []).map(s => String(s).trim().toLowerCase()).filter(Boolean));
  const rows = [];
  const seen = new Set();
  for (const s of servers ?? []) {
    const name = String(s?.name ?? '').trim();
    if (!name) continue;
    const key = name.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    const tools = Array.isArray(s.tools) ? s.tools : [];
    const toolCount = Number.isInteger(s.toolCount) ? s.toolCount : tools.length;
    const tokens = Number.isFinite(Number(s.tokens)) && Number(s.tokens) >= 0
      ? Math.round(Number(s.tokens))
      : estimateMcpServerTokens(tools);
    const enabled = !off.has(key) && !off.has(key.replace(/^custom-/, ''));
    rows.push({
      name,
      displayName: String(s.displayName || name),
      state: String(s.state || 'ready').toLowerCase(),
      transport: s.transport ? String(s.transport) : undefined,
      toolCount,
      tokens,
      enabled,
      tools: tools.map(t => (typeof t === 'string' ? t : String(t?.name ?? t?.tool ?? ''))).filter(Boolean).slice(0, 60),
    });
  }
  const totalTools = rows.reduce((sum, r) => sum + r.toolCount, 0);
  const activeTools = rows.reduce((sum, r) => sum + (r.enabled ? r.toolCount : 0), 0);
  const totalTokens = rows.reduce((sum, r) => sum + r.tokens, 0);
  const activeTokens = rows.reduce((sum, r) => sum + (r.enabled ? r.tokens : 0), 0);
  const savedTokens = Math.max(0, totalTokens - activeTokens);
  const windowNum = Number(contextWindow) || 0;
  return {
    servers: rows,
    totalTools,
    activeTools,
    totalTokens,
    activeTokens,
    savedTokens,
    contextWindow: windowNum > 0 ? windowNum : null,
    overQuarterContext: windowNum > 0 && activeTokens > windowNum * 0.25,
    activeServers: rows.filter(r => r.enabled).map(r => r.name),
  };
}

/** Persistent per-chat MCP toggle store synced to `<dataDir>/agent/chat-mcp-toggles.json`. */
export function createChatMcpTogglesStore({ filePath }) {
  function readRaw() {
    try {
      const parsed = JSON.parse(readFileSync(filePath, 'utf8'));
      return {
        enabled: parsed?.enabled === true,
        byChat: parsed?.byChat && typeof parsed.byChat === 'object' ? parsed.byChat : {},
        bySession: parsed?.bySession && typeof parsed.bySession === 'object' ? parsed.bySession : {},
      };
    } catch {
      return { enabled: false, byChat: {}, bySession: {} };
    }
  }

  function writeRaw(data) {
    try {
      mkdirSync(dirname(filePath), { recursive: true });
      const tmp = `${filePath}.${process.pid}.tmp`;
      writeFileSync(tmp, JSON.stringify(data, null, 2), { mode: 0o600 });
      renameSync(tmp, filePath);
    } catch { /* best effort */ }
  }

  function setFeatureEnabled(enabled) {
    const data = readRaw();
    data.enabled = enabled === true;
    writeRaw(data);
    return data.enabled;
  }

  function disabledForChat(chatId) {
    const data = readRaw();
    const list = data.byChat[String(chatId)];
    return Array.isArray(list) ? list : [];
  }

  function setChatDisabled(chatId, disabled, sessionId = null) {
    const data = readRaw();
    const clean = [...new Set((Array.isArray(disabled) ? disabled : []).map(s => String(s).trim()).filter(Boolean))].slice(0, 100);
    if (clean.length) data.byChat[String(chatId)] = clean;
    else delete data.byChat[String(chatId)];
    if (sessionId) {
      if (clean.length) data.bySession[String(sessionId)] = clean;
      else delete data.bySession[String(sessionId)];
    }
    writeRaw(data);
    return clean;
  }

  function toggleServer(chatId, serverName, enabled, sessionId = null) {
    const name = String(serverName ?? '').trim();
    if (!name) throw new Error('Server name is required.');
    const cur = new Set(disabledForChat(chatId).map(s => s.toLowerCase()));
    const kept = disabledForChat(chatId).filter(s => s.toLowerCase() !== name.toLowerCase());
    const next = enabled ? kept : [...kept, name];
    if (enabled && !cur.has(name.toLowerCase())) return setChatDisabled(chatId, kept, sessionId);
    return setChatDisabled(chatId, next, sessionId);
  }

  function bindSession(chatId, sessionId) {
    if (!chatId || !sessionId) return;
    const data = readRaw();
    const list = data.byChat[String(chatId)];
    if (Array.isArray(list) && list.length) {
      data.bySession[String(sessionId)] = list;
      writeRaw(data);
    }
  }

  return {
    filePath,
    readRaw,
    setFeatureEnabled,
    disabledForChat,
    setChatDisabled,
    toggleServer,
    bindSession,
  };
}

function sanitizeMcpSchema(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  try {
    const serialized = JSON.stringify(raw);
    if (!serialized || serialized === '{}') return undefined;
    if (serialized.length > MAX_TOOL_SCHEMA_CHARS) return { type: 'object' };
    return JSON.parse(serialized);
  } catch {
    return undefined;
  }
}

/** Normalize one MCP or Harness tool definition into public, secret-free metadata (`name`, `description`, `inputSchema`). */
export function sanitizeMcpTool(tool, serverPrefix = '') {
  if (typeof tool === 'string') {
    const raw = serverPrefix && tool.startsWith(serverPrefix) ? tool.slice(serverPrefix.length) : tool;
    const name = raw.trim().slice(0, 128);
    return name ? { name } : null;
  }
  if (!tool || typeof tool !== 'object') return null;
  const rawName = String(tool.rawName ?? tool.name ?? tool.tool ?? '').trim();
  if (!rawName) return null;
  const name = (serverPrefix && rawName.startsWith(serverPrefix) ? rawName.slice(serverPrefix.length) : rawName).trim().slice(0, 128);
  if (!name) return null;
  const description = typeof tool.description === 'string' && tool.description.trim()
    ? tool.description.trim().slice(0, MAX_TOOL_DESCRIPTION_CHARS)
    : undefined;
  const inputSchema = sanitizeMcpSchema(tool.inputSchema ?? tool.input_schema ?? tool.parameters);
  return {
    name,
    ...(description ? { description } : {}),
    ...(inputSchema ? { inputSchema } : {}),
  };
}

/** Group Harness-registered `mcp__<server>__<tool>` definitions by server name with sanitized public schemas. */
export function extractMcpServerTools(tools) {
  const byServer = new Map();
  for (const tool of tools ?? []) {
    const fullName = typeof tool === 'string' ? tool : String(tool?.name ?? '');
    const server = serverNameFromTool(fullName);
    if (!server) continue;
    const prefix = `mcp__${server}__`;
    const clean = sanitizeMcpTool(tool, prefix);
    if (!clean) continue;
    let map = byServer.get(server);
    if (!map) {
      map = new Map();
      byServer.set(server, map);
    }
    if (map.size < MAX_CACHED_TOOLS_PER_SERVER && !map.has(clean.name)) {
      map.set(clean.name, clean);
    }
  }
  return Object.fromEntries([...byServer.entries()].map(([server, map]) => [server, [...map.values()]]));
}

/** Read cached MCP tool definitions written by the Harness (`<dataDir>/agent/mcp-tools-cache.json`). */
export function readMcpToolsCache(filePath) {
  if (!filePath || !existsSync(filePath)) return { updatedAt: 0, servers: {} };
  try {
    const parsed = JSON.parse(readFileSync(filePath, 'utf8'));
    const rawServers = parsed?.servers && typeof parsed.servers === 'object' && !Array.isArray(parsed.servers) ? parsed.servers : {};
    const servers = {};
    for (const [name, list] of Object.entries(rawServers)) {
      if (!name || !Array.isArray(list)) continue;
      servers[name] = list.map(t => sanitizeMcpTool(t)).filter(Boolean).slice(0, MAX_CACHED_TOOLS_PER_SERVER);
    }
    return { updatedAt: Number(parsed?.updatedAt) || 0, servers };
  } catch {
    return { updatedAt: 0, servers: {} };
  }
}

/** Atomically write sanitized MCP tool definitions discovered by the Harness (public schemas only, zero secrets). */
export function writeMcpToolsCache(filePath, serversByName, { replace = false } = {}) {
  if (!filePath) return;
  try {
    const existing = replace ? {} : readMcpToolsCache(filePath).servers;
    const merged = { ...existing };
    for (const [name, list] of Object.entries(serversByName ?? {})) {
      if (!name || !Array.isArray(list)) continue;
      merged[name] = list.map(t => sanitizeMcpTool(t)).filter(Boolean).slice(0, MAX_CACHED_TOOLS_PER_SERVER);
    }
    mkdirSync(dirname(filePath), { recursive: true });
    const tmp = `${filePath}.${process.pid}.tmp`;
    writeFileSync(tmp, JSON.stringify({ updatedAt: Date.now(), servers: merged }, null, 2), { mode: 0o600 });
    renameSync(tmp, filePath);
  } catch { /* best effort */ }
}

function parseJsonRpcHttpBody(text, contentType = '', expectedId = undefined) {
  const raw = String(text ?? '').trim();
  if (!raw) return null;
  if (!/text\/event-stream/i.test(contentType) && (raw.startsWith('{') || raw.startsWith('['))) {
    try { return JSON.parse(raw); } catch { /* fall through to SSE scan */ }
  }
  const messages = [];
  for (const line of raw.split(/\r?\n/)) {
    const m = /^data:\s*(.+)$/.exec(line.trim());
    if (!m || m[1] === '[DONE]') continue;
    try {
      const parsed = JSON.parse(m[1]);
      if (parsed && typeof parsed === 'object') messages.push(parsed);
    } catch { /* skip non-JSON SSE event */ }
  }
  if (!messages.length) return null;
  if (expectedId !== undefined) {
    const exact = messages.find(msg => msg.id === expectedId);
    if (exact) return exact;
  }
  return messages.find(msg => msg.result !== undefined || msg.error !== undefined) ?? messages[messages.length - 1];
}

async function listAllMcpTools(rpc) {
  const tools = [];
  const seen = new Set();
  let cursor = undefined;
  for (let page = 0; page < 5 && tools.length < MAX_CACHED_TOOLS_PER_SERVER; page++) {
    const resp = await rpc.request('tools/list', cursor ? { cursor } : {});
    for (const item of Array.isArray(resp?.tools) ? resp.tools : []) {
      const clean = sanitizeMcpTool(item);
      if (!clean || seen.has(clean.name)) continue;
      seen.add(clean.name);
      tools.push(clean);
      if (tools.length >= MAX_CACHED_TOOLS_PER_SERVER) break;
    }
    const next = typeof resp?.nextCursor === 'string' && resp.nextCursor.trim() ? resp.nextCursor.trim() : undefined;
    if (!next || next === cursor) break;
    cursor = next;
  }
  return tools;
}

async function probeStdioMcpTools(spec, { timeoutMs = 2500 } = {}) {
  const command = String(spec?.command ?? '').trim();
  if (!command) return [];
  const args = Array.isArray(spec.args) ? spec.args.map(String) : [];
  const child = spawn(command, args, {
    cwd: spec.cwd ? String(spec.cwd) : undefined,
    windowsHide: true,
    stdio: ['pipe', 'pipe', 'ignore'],
    env: agentEnvironment(process.env, spec.env && typeof spec.env === 'object' ? spec.env : {}),
  });
  let rpcId = 0;
  let buffer = '';
  let closed = false;
  const pending = new Map();
  const rejectAll = err => {
    if (closed) return;
    closed = true;
    for (const entry of pending.values()) entry.reject(err);
    pending.clear();
  };
  const timer = setTimeout(() => rejectAll(new Error('MCP probe timed out.')), timeoutMs);
  timer.unref?.();
  child.once('error', err => rejectAll(err));
  child.once('exit', () => rejectAll(new Error('MCP server exited before responding.')));
  child.stdin?.on('error', () => { /* ignore EPIPE during teardown */ });
  child.stdout?.on('data', chunk => {
    buffer += chunk.toString('utf8');
    if (buffer.length > 2 * 1024 * 1024) {
      rejectAll(new Error('MCP server output exceeded probe limit.'));
      return;
    }
    let nl;
    while ((nl = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, nl).trim();
      buffer = buffer.slice(nl + 1);
      if (!line.startsWith('{')) continue;
      let msg;
      try { msg = JSON.parse(line); } catch { continue; }
      if (msg && msg.id !== undefined && pending.has(msg.id)) {
        const entry = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) {
          const e = new Error(String(msg.error.message ?? 'MCP error'));
          e.code = msg.error.code;
          entry.reject(e);
        } else {
          entry.resolve(msg.result);
        }
      }
    }
  });
  const rpc = {
    request(method, params = {}) {
      if (closed || !child.stdin?.writable) return Promise.reject(new Error('MCP server closed.'));
      const id = ++rpcId;
      return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject });
        try {
          child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
        } catch (err) {
          pending.delete(id);
          reject(err);
        }
      });
    },
    notify(method, params = {}) {
      if (closed || !child.stdin?.writable) return;
      try { child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method, params }) + '\n'); } catch { /* ignore */ }
    },
  };
  try {
    await negotiateMcpConnection(rpc, { name: 'strata-mcp-probe', version: '1.0.0' }, { enableTasks: false });
    return await listAllMcpTools(rpc);
  } finally {
    clearTimeout(timer);
    rejectAll(new Error('MCP probe closed.'));
    try { child.stdin?.end(); } catch { /* ignore */ }
    try { if (!child.killed && child.exitCode === null) child.kill(); } catch { /* ignore */ }
  }
}

async function probeHttpMcpTools(spec, { timeoutMs = 2500, fetcher = fetch } = {}) {
  const url = String(spec?.url ?? '').trim();
  if (!/^https?:\/\//i.test(url)) return [];
  const baseHeaders = {
    'content-type': 'application/json',
    accept: 'application/json, text/event-stream',
    ...(spec.headers && typeof spec.headers === 'object' ? spec.headers : {}),
  };
  let rpcId = 0;
  let sessionId = null;
  const deadline = Date.now() + timeoutMs;
  const remaining = () => Math.max(100, deadline - Date.now());
  const sendRpc = async (body, expectedId) => {
    const res = await fetcher(url, {
      method: 'POST',
      headers: { ...baseHeaders, ...(sessionId ? { 'mcp-session-id': sessionId } : {}) },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(remaining()),
    });
    const sid = res.headers?.get?.('mcp-session-id');
    if (sid) sessionId = sid;
    if (res.status === 202 || res.status === 204) return null;
    const text = await res.text();
    if (!res.ok) {
      const parsed = parseJsonRpcHttpBody(text, res.headers?.get?.('content-type') ?? '', expectedId);
      const err = new Error(String(parsed?.error?.message ?? `HTTP ${res.status}`));
      err.code = parsed?.error?.code;
      throw err;
    }
    const parsed = parseJsonRpcHttpBody(text, res.headers?.get?.('content-type') ?? '', expectedId);
    if (parsed?.error) {
      const err = new Error(String(parsed.error.message ?? 'MCP HTTP error'));
      err.code = parsed.error.code;
      throw err;
    }
    return parsed?.result ?? null;
  };
  const rpc = {
    async request(method, params = {}) {
      const id = ++rpcId;
      return sendRpc({ jsonrpc: '2.0', id, method, params }, id);
    },
    async notify(method, params = {}) {
      try { await sendRpc({ jsonrpc: '2.0', method, params }, undefined); } catch { /* notification best-effort */ }
    },
  };
  await negotiateMcpConnection(rpc, { name: 'strata-mcp-probe', version: '1.0.0' }, { enableTasks: false });
  return await listAllMcpTools(rpc);
}

/**
 * Bounded, secret-free MCP `tools/list` probe for one configured custom MCP server (stdio or Streamable HTTP).
 * Uses MCP 2.0 `server/discover` with automatic MCP 1.x `initialize` fallback and returns sanitized public tool metadata.
 */
export async function probeMcpServerTools(spec, opts = {}) {
  if (!spec || typeof spec !== 'object') return [];
  if (spec.url) return probeHttpMcpTools(spec, opts);
  if (spec.command) return probeStdioMcpTools(spec, opts);
  return [];
}

/**
 * Host-side MCP tool metadata resolver combining live Harness tool-cache entries (`mcp-tools-cache.json`)
 * with cached, deduplicated on-demand MCP probes so the G-19 Performance sidebar displays real tool counts
 * and token estimates for Harness-attached custom MCP servers without leaking any secrets.
 */
export function createMcpToolsDiscovery({
  cacheFile = null,
  probeImpl = probeMcpServerTools,
  ttlMs = 60_000,
  failTtlMs = 15_000,
  probeTimeoutMs = 2500,
  now = () => Date.now(),
} = {}) {
  const probeCache = new Map();
  const inFlight = new Map();
  let cacheClearedAt = 0;

  function fingerprint(name, spec) {
    return createHash('sha256').update(JSON.stringify([
      String(name ?? ''),
      String(spec?.command ?? ''),
      Array.isArray(spec?.args) ? spec.args.map(String) : [],
      String(spec?.cwd ?? ''),
      String(spec?.url ?? ''),
      Object.entries(spec?.env && typeof spec.env === 'object' ? spec.env : {}).sort(([a], [b]) => a.localeCompare(b)),
      Object.entries(spec?.headers && typeof spec.headers === 'object' ? spec.headers : {}).sort(([a], [b]) => a.localeCompare(b)),
    ])).digest('hex');
  }

  function cachedHarnessTools(name) {
    if (!cacheFile || !name) return null;
    const { updatedAt, servers } = readMcpToolsCache(cacheFile);
    if (cacheClearedAt > 0 && updatedAt <= cacheClearedAt) return null;
    if (Array.isArray(servers[name]) && servers[name].length > 0) return servers[name];
    const lower = name.toLowerCase();
    for (const [k, list] of Object.entries(servers)) {
      if (k.toLowerCase() === lower && Array.isArray(list) && list.length > 0) return list;
    }
    return null;
  }

  async function toolsFor(name, spec = null) {
    const fromHarness = cachedHarnessTools(name);
    if (fromHarness) return fromHarness;
    if (!spec || (!spec.command && !spec.url)) return [];
    const key = fingerprint(name, spec);
    const hit = probeCache.get(key);
    if (hit && now() < hit.expiresAt) return hit.tools;
    if (inFlight.has(key)) return inFlight.get(key);
    const pending = Promise.resolve()
      .then(() => probeImpl(spec, { timeoutMs: probeTimeoutMs }))
      .then(raw => {
        const tools = (Array.isArray(raw) ? raw : []).map(t => sanitizeMcpTool(t)).filter(Boolean).slice(0, MAX_CACHED_TOOLS_PER_SERVER);
        probeCache.set(key, { tools, expiresAt: now() + (tools.length > 0 ? ttlMs : failTtlMs) });
        return tools;
      })
      .catch(() => {
        probeCache.set(key, { tools: [], expiresAt: now() + failTtlMs });
        return [];
      })
      .finally(() => {
        inFlight.delete(key);
      });
    inFlight.set(key, pending);
    return pending;
  }

  function clear() {
    probeCache.clear();
    cacheClearedAt = now();
  }

  return { toolsFor, cachedHarnessTools, clear };
}
