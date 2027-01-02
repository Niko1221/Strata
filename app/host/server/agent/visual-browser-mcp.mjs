#!/usr/bin/env node
/**
 * Stdio JSON-RPC MCP server exposing Strata's Live Sidebar Visual Browser tools (`strata-visual-browser`)
 * to the Agent Harness. Proxies calls to the host's `/api/visual-browser/call` loopback endpoint so
 * every browser step streams live viewport frames, cursor glide trajectories, and `@eN` highlights
 * directly into the open chat's right-hand sidebar.
 */

import { createInterface } from 'node:readline';
import { VISUAL_BROWSER_TOOLS } from '../visual-browser-tools.mjs';
import { formatProgressNotification, handleMcpHandshake } from './mcp-protocol.mjs';

const API_BASE = process.env.STRATA_VISUAL_BROWSER_API || '';
const TOKEN = process.env.STRATA_VISUAL_BROWSER_TOKEN || '';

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
  // The exact tool event of this call (strata-session-context.mjs): the host claims it once.
  const origin = args.__strataOrigin && typeof args.__strataOrigin === 'object' ? args.__strataOrigin : null;
  delete args.__strataOrigin;
  delete args.__strata_session_id;
  delete args.__strata_workspace_path;
  return { args, sessionId, workspacePath, ...(origin ? { origin } : {}) };
}

export async function callHostTool(name, rawArgs, { apiBase = API_BASE, token = TOKEN, fetchImpl = fetch, meta = null, env = process.env, signal: stop = null } = {}) {
  if (!apiBase || !token) {
    throw new Error('Visual browser bridge is not configured on this host.');
  }
  const { args, sessionId, workspacePath, origin } = extractCallContext(rawArgs, meta, env);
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
      ...(origin ? { origin } : {}),
    }),
    // The host sees the closed connection when the person stops the reply: a step that still waits there is not done.
    signal: stop ? AbortSignal.any([AbortSignal.timeout(60_000), stop]) : AbortSignal.timeout(60_000),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body?.error || `Visual browser failed (${response.status}).`);
  }
  const content = [{ type: 'text', text: String(body.text ?? 'Done.') }];
  if (body.includeImage === true && typeof body.frame === 'string' && body.frame.startsWith('data:image/jpeg;base64,')) {
    content.push({
      type: 'image',
      data: body.frame.slice('data:image/jpeg;base64,'.length),
      mimeType: 'image/jpeg',
    });
  }
  return { content };
}

if (import.meta.url === `file://${process.argv[1]?.replace(/\\/g, '/')}` || process.argv[1]?.endsWith('visual-browser-mcp.mjs')) {
  const running = new Map();   // request id -> what stops it
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', async line => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let req;
    try { req = JSON.parse(trimmed); } catch { return; }
    if (req.method === 'notifications/cancelled') { running.get(req.params?.requestId)?.abort(); return; }
    if (req.id === undefined || req.id === null) return;

    try {
      const handshake = handleMcpHandshake(req, { serverInfo: { name: 'strata-visual-browser', version: '2.0.0' }, capabilities: { tools: {} } });
      if (handshake) {
        write({ jsonrpc: '2.0', id: req.id, result: handshake.result });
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
            tools: VISUAL_BROWSER_TOOLS.map(t => ({
              name: t.name,
              description: t.description,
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
        const stop = new AbortController();
        running.set(req.id, stop);
        try {
          const pStart = formatProgressNotification(meta?.progressToken, 0, 1, `Running ${name}`);
          if (pStart) write(pStart);
          const result = await callHostTool(name, args, { meta, signal: stop.signal });
          const pDone = formatProgressNotification(meta?.progressToken, 1, 1, 'Completed');
          if (pDone) write(pDone);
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
        } finally { running.delete(req.id); }
        return;
      }
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32601, message: `Method not found: ${req.method}` } });
    } catch (err) {
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32000, message: String(err?.message ?? err) } });
    }
  });
}
