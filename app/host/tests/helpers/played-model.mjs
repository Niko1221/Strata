// A model server that plays a list of replies, one for each request with tools, in front of the real Harness, with the forwarder of the app between them.
// A reply is { text, calls: [[tool, args], ...], finish, marks } (marks: what the Strata server adds to the last piece, such as strata_rejected_tool_calls)
// or a function that returns one (it may change something on the disk first). The text comes in small pieces. After the last reply: "Finished."
import http from 'node:http';
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { zstdDecompressSync } from 'node:zlib';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { createLlmProxy } from '../../server/agent/llm-shape.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';

export const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'no Harness' : false;
export const shell = process.platform === 'win32' ? 'pwsh' : 'bash';
const textOf = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('');

export async function played(t, { context = 65536, vision, ...options } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'played-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const requests = []; let steps = [], ids = 0;
  const server = http.createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (!req.url.endsWith('/chat/completions')) { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify({ object: 'list', data: [{ id: 'm', object: 'model' }] })); return; }
    const body = JSON.parse(raw);
    let step = { text: 'Title' };
    if (body.tools?.length) { requests.push(body); step = steps.shift() ?? { text: 'Finished.' }; if (typeof step === 'function') step = await step(body); }
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null, marks = {}) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }], ...marks })}\n\n`);
    for (let i = 0; i < (step.text ?? '').length; i += 7) send({ content: step.text.slice(i, i + 7) });
    (step.calls ?? []).forEach(([name, args], index) => { send({ tool_calls: [{ index, id: `call_${++ids}`, type: 'function', function: { name, arguments: '' } }] }); send({ tool_calls: [{ index, function: { arguments: JSON.stringify(args) } }] }); });
    send({}, step.finish ?? (step.calls ? 'tool_calls' : 'stop'), step.marks); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  let bridge; const proxy = createLlmProxy({ targetOf: key => bridge.llmTarget(key), samplingNow: () => null, onMarker: m => bridge.noteToolMarker(m) });
  const front = http.createServer((req, res) => { const m = /^\/llm\/([^/]+)(\/.*)$/.exec(req.url); proxy(req, res, m[1], m[2]); }); await new Promise(r => front.listen(0, '127.0.0.1', r));
  bridge = createAgentBridge({ dataDir: dir, proxyBase: `http://127.0.0.1:${front.address().port}/llm`, localInstances: () => [{ id: 'i', label: 'S', baseUrl: `http://127.0.0.1:${server.address().port}/v1`, modelId: 'm', context, vision, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000, ...options });
  t.after(async () => { await bridge.close(); for (const s of [front, server]) { s.closeAllConnections(); s.close(); } try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  /** One turn, a goal with this `line`, or what `run` starts. `answer` answers each card ('approve' or 'deny'). Returns what the page got and what the model was sent. */
  async function turn(replies, { chatId = 'chat', message = 'Do the work.', mode = 'bypass', line, answer, onFrame, run = turn => bridge[line ? 'goalCommand' : 'runTurn'](turn) } = {}) {
    const frames = [], from = requests.length; steps = [...replies];
    await run({ chatId, message, line, workspacePath: ws, mode, onFrame: f => {
      frames.push(f); onFrame?.(f);
      if (answer && f.type === 'agent-tool' && f.tool.state === 'proposed') void bridge.approve({ chatId, callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: answer }).catch(e => frames.push({ type: 'test-error', message: e.message }));
    } });
    const sent = requests.slice(from), last = new Map();
    for (const f of frames) if (f.type === 'agent-tool') last.set(f.tool.id, f.tool);
    const results = (sent.at(-1)?.messages ?? []).filter(m => m.role === 'tool').map(textOf);
    return { frames, sent, results, left: steps.length, cards: [...last.values()], asked: frames.filter(f => f.type === 'agent-tool' && f.tool.state === 'proposed').length,
      words: frames.filter(f => f.type === 'delta').map(f => f.text).join(''), said: sent.at(-1)?.messages.map(textOf).join('\n') ?? '' };
  }
  /** What the Harness keeps on the disk about the chats. */
  const log = () => readdirSync(join(dir, 'agent/home/sessions'), { recursive: true, withFileTypes: true }).filter(f => f.isFile() && /^session\.v\d+\.jsonl(\.zstd)?$/.test(f.name))
    .map(f => { const data = readFileSync(join(f.parentPath, f.name)); return f.name.endsWith('.zstd') ? frames(data) : data.toString('utf8'); }).join('\n');
  /** The log is many compressed frames, one behind the other; each begins with the same four bytes. */
  const frames = data => { const parts = [], at = i => data.indexOf(Buffer.from([0x28, 0xb5, 0x2f, 0xfd]), i); for (let i = at(0), next; i >= 0; i = next) { next = at(i + 4); parts.push(zstdDecompressSync(data.subarray(i, next < 0 ? data.length : next))); } return Buffer.concat(parts).toString('utf8'); };
  return { ws, dir, bridge, requests, turn, log, port: server.address().port };
}
