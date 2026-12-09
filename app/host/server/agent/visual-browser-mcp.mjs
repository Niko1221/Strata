#!/usr/bin/env node
/**
 * Stdio JSON-RPC MCP server exposing Strata's Live Sidebar Visual Browser tools (`strata-visual-browser`)
 * to the Agent Harness. Proxies calls to the host's `/api/visual-browser/call` loopback endpoint so
 * every browser step streams live viewport frames, cursor glide trajectories, and `@eN` highlights
 * directly into the open chat's right-hand sidebar.
 */

import { createInterface } from 'node:readline';
import { VISUAL_BROWSER_TOOLS } from '../visual-browser-tools.mjs';

const API_BASE = process.env.STRATA_VISUAL_BROWSER_API || '';
const TOKEN = process.env.STRATA_VISUAL_BROWSER_TOKEN || '';

function write(msg) {
  process.stdout.write(`${JSON.stringify(msg)}\n`);
}

async function callHostTool(name, args) {
  if (!API_BASE || !TOKEN) {
    throw new Error('Visual browser bridge is not configured on this host.');
  }
  const response = await fetch(`${API_BASE}/call`, {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      authorization: `Bearer ${TOKEN}`,
    },
    body: JSON.stringify({ name, args: args ?? {} }),
    signal: AbortSignal.timeout(60_000),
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
          serverInfo: { name: 'strata-visual-browser', version: '1.0.0' },
        },
      });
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
      try {
        const result = await callHostTool(name, args);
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
