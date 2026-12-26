#!/usr/bin/env node
/**
 * Stdio JSON-RPC MCP server exposing Strata's Cognitive Memory & Hybrid Workspace Index tools
 * (`strata-memory`) to the Agent Harness. Proxies calls to the host's `/api/internal/memory/call`
 * loopback endpoint with a per-launch 256-bit bearer token.
 */
import { createInterface } from 'node:readline';

const API_BASE = process.env.STRATA_MEMORY_API || '';
const TOKEN = process.env.STRATA_MEMORY_TOKEN || '';

export const STRATA_MEMORY_TOOLS = [
  {
    name: 'memory_remember',
    description: 'Save a durable project convention, user preference, architectural decision, or verified bugfix lesson so future chat sessions remember it automatically.',
    annotations: { readOnlyHint: false },
    parameters: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Short summary title (e.g. "KV error code prefix").' },
        content: { type: 'string', description: 'Clear, self-contained convention, decision, or lesson to persist.' },
        kind: { type: 'string', enum: ['convention', 'preference', 'architecture', 'decision', 'bugfix', 'fact'], description: 'Category of memory (default: convention).' },
        scope: { type: 'string', enum: ['workspace', 'global'], description: '"workspace" for this folder only (default), or "global" across all projects.' },
        workspace_path: { type: 'string', description: 'Working folder path for workspace-scoped memories (optional; defaults to active workspace).' },
        cited_files: { type: 'array', items: { type: 'string' }, description: 'Optional relative or absolute file paths this note depends on, used for staleness checks.' },
      },
      required: ['content'],
      additionalProperties: false,
    },
  },
  {
    name: 'memory_recall',
    description: 'Search saved cross-session workspace and global memories using hybrid BM25 + semantic vector retrieval.',
    annotations: { readOnlyHint: true },
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Keywords or question to recall relevant conventions, past decisions, or bugfixes.' },
        kind: { type: 'string', enum: ['convention', 'preference', 'architecture', 'decision', 'bugfix', 'fact'], description: 'Optional filter by memory kind.' },
        workspace_path: { type: 'string', description: 'Optional working folder path.' },
        limit: { type: 'integer', minimum: 1, maximum: 20, description: 'Maximum results to return (default: 6).' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'memory_list',
    description: 'List saved cross-session memories for the current workspace and global scope.',
    annotations: { readOnlyHint: true },
    parameters: {
      type: 'object',
      properties: {
        workspace_path: { type: 'string', description: 'Optional working folder path.' },
        limit: { type: 'integer', minimum: 1, maximum: 50, description: 'Maximum memories to list (default: 20).' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'memory_forget',
    description: 'Delete an outdated or unwanted saved memory by ID or matching query.',
    annotations: { readOnlyHint: false },
    parameters: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Exact memory ID (e.g. "mem_...") to delete.' },
        query: { type: 'string', description: 'If ID is unknown, deletes the top matching memory for this query.' },
        workspace_path: { type: 'string', description: 'Optional working folder path.' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'workspace_search',
    description: 'Hybrid codebase search combining AST symbol definitions, SQLite FTS5 BM25, and semantic vectors via Reciprocal Rank Fusion (RRF). Returns ranked file + scope + line-range code excerpts in one call.',
    annotations: { readOnlyHint: true },
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Symbol name, concept, error message, or architectural question to search for.' },
        workspace_path: { type: 'string', description: 'Workspace folder path to search (optional; defaults to active workspace).' },
        path_filter: { type: 'string', description: 'Optional substring filter on relative file path (e.g. "server/agent" or ".py").' },
        limit: { type: 'integer', minimum: 1, maximum: 15, description: 'Maximum ranked code excerpts to return (default: 6).' },
      },
      required: ['query'],
      additionalProperties: false,
    },
  },
];

function write(msg) {
  process.stdout.write(`${JSON.stringify(msg)}\n`);
}

function nonEmpty(value) {
  return typeof value === 'string' && value.trim() ? value.trim() : null;
}

/** Extract per-chat sessionId and workspacePath injected by strata-session-context without leaking internal keys to the host tool args. */
export function extractCallContext(rawArgs = {}, meta = null, env = process.env) {
  const args = rawArgs && typeof rawArgs === 'object' && !Array.isArray(rawArgs) ? { ...rawArgs } : {};
  const sessionId = nonEmpty(args.__strata_session_id)
    ?? nonEmpty(meta?.sessionId)
    ?? nonEmpty(meta?.strataSessionId)
    ?? nonEmpty(args.sessionId)
    ?? nonEmpty(args.session_id)
    ?? nonEmpty(env?.STRATA_SESSION_ID);
  const workspacePath = nonEmpty(args.__strata_workspace_path)
    ?? nonEmpty(meta?.workspacePath)
    ?? nonEmpty(meta?.strataWorkspacePath)
    ?? nonEmpty(env?.STRATA_WORKSPACE_PATH);
  delete args.__strata_session_id;
  delete args.__strata_workspace_path;
  return { args, sessionId, workspacePath };
}

export async function callHostTool(name, rawArgs, { apiBase = API_BASE, token = TOKEN, fetchImpl = fetch, meta = null, env = process.env } = {}) {
  if (!apiBase || !token) {
    throw new Error('Strata cognitive memory bridge is not configured on this host.');
  }
  const { args, sessionId, workspacePath } = extractCallContext(rawArgs, meta, env);
  const response = await fetchImpl(`${apiBase}/call`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({
      name,
      args,
      ...(sessionId ? { sessionId } : {}),
      ...(workspacePath ? { workspacePath } : {}),
    }),
    signal: AbortSignal.timeout(30_000),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body?.error || `Memory tool failed (${response.status}).`);
  }
  return { content: [{ type: 'text', text: String(body.text ?? 'Done.') }] };
}

if (import.meta.url === `file://${process.argv[1]?.replace(/\\/g, '/')}` || process.argv[1]?.endsWith('strata-memory-mcp.mjs')) {
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', async line => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let req;
    try { req = JSON.parse(trimmed); } catch { return; }
    if (req.id === undefined || req.id === null) return;

    try {
      if (req.method === 'initialize') {
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            protocolVersion: '2024-11-05',
            capabilities: { tools: {} },
            serverInfo: { name: 'strata-memory', version: '1.0.0' },
          },
        });
        return;
      }
      if (req.method === 'ping') {
        write({ jsonrpc: '2.0', id: req.id, result: {} });
        return;
      }
      if (req.method === 'tools/list') {
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            tools: STRATA_MEMORY_TOOLS.map(t => ({
              name: t.name,
              description: t.description,
              annotations: t.annotations,
              inputSchema: t.parameters,
            })),
          },
        });
        return;
      }
      if (req.method === 'tools/call') {
        const name = req.params?.name;
        const args = req.params?.arguments ?? {};
        const meta = req.params?._meta ?? null;
        try {
          const result = await callHostTool(name, args, { meta });
          write({ jsonrpc: '2.0', id: req.id, result });
        } catch (err) {
          write({
            jsonrpc: '2.0',
            id: req.id,
            result: {
              isError: true,
              content: [{ type: 'text', text: String(err?.message ?? err) }],
            },
          });
        }
        return;
      }
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32601, message: `Method not found: ${req.method}` } });
    } catch (err) {
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32000, message: String(err?.message ?? err) } });
    }
  });
}
