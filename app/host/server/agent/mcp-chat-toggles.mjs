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
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { CHARS_PER_TOKEN } from './context-budget.mjs';

const BLOCK_OVERHEAD = 4;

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
