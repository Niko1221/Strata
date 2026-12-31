// The model server, the chat and the small helpers of stream-ends.test.mjs and stream-pause.test.mjs.
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../../server/agent/harness-runtime.mjs';
import { createLlmProxy } from '../../server/agent/llm-shape.mjs';

export const live = { skip: !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'no Harness' : false, timeout: 75_000 };
export const wait = ms => new Promise(r => setTimeout(r, ms));
export const piece = (delta, reason) => `data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, ...(reason === undefined ? {} : { finish_reason: reason }) }] })}\n\n`;
export const DONE = 'data: [DONE]\n\n';
export const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' ');
export async function listen(t, handler) {
  const server = http.createServer(handler);
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  t.after(() => { server.closeAllConnections(); server.close(); });
  return `http://127.0.0.1:${server.address().port}`;
}

/** The real bridge and Harness on a model server of this test. `reply(n, body, res)`: n counts the requests with tools. */
export async function rig(t, reply, { proxied = true } = {}) {
  const seen = [], log = []; let bridge;
  const model = await listen(t, async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (!/chat\/completions$/.test(req.url)) { res.writeHead(404); return res.end(); }
    const body = JSON.parse(raw);
    if (!body.tools?.length) { res.writeHead(200, { 'content-type': 'text/event-stream' }); return res.end(piece({ content: 'Title' }) + piece({}, 'stop') + DONE); }
    seen.push({ at: Date.now(), body });
    await reply(seen.length, body, res);
  });
  const proxy = createLlmProxy({ targetOf: k => bridge.llmTarget(k), samplingNow: () => null });
  const front = await listen(t, (req, res) => { const m = /^\/llm\/([^/]+)(\/.*)$/.exec(req.url); proxy(req, res, m[1], m[2]); });
  const dir = mkdtempSync(join(tmpdir(), 'ends-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const options = { dataDir: dir, env: process.env, log: text => log.push(text), startTimeoutMs: 90_000, localInstances: () => [], ...(proxied ? { proxyBase: front + '/llm' } : {}),
    connections: () => [{ id: 'conn1', name: 'My server', baseUrl: model + '/v1', protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'm', contextMax: 65536 }] }] };
  bridge = createAgentBridge(options);
  /** The app is closed, `change(dir)` does something with its files, and it is started again. */
  const again = async change => { await bridge.close(); change(dir); bridge = createAgentBridge(options); };
  t.after(async () => { await bridge.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); });
  const choice = { connectionId: 'conn1', modelId: 'm' }, frames = [];
  const say = async (how, words) => { await bridge[how]({ chatId: 'c', workspacePath: ws, mode: 'bypass', thinking: 'Off', choice, model: choice, ...words, onFrame: f => frames.push(f) }); return frames.at(-1); };
  return { seen, log, say, again, frames, ws, bridge, text: () => frames.reduce((s, f) => f.type === 'delta' ? s + f.text : f.type === 'resync' ? f.content : s, '') };
}

export const sse = (res, text) => { res.writeHead(200, { 'content-type': 'text/event-stream' }); res.end(text + DONE); };
export const call = (res, name, args) => sse(res, piece({ tool_calls: [{ index: 0, id: 'k' + Math.random(), type: 'function', function: { name, arguments: JSON.stringify(args) } }] }) + piece({}, 'tool_calls'));
export const refuse = res => { res.writeHead(400, { 'content-type': 'application/json' }); res.end('{"error":{"type":"invalid_request_error","message":"Model is not loaded yet."}}'); };
/** A model that reads the goal, calls it complete and says so. */
export function finishGoal(body, res) {
  const last = body.messages.at(-1), said = textOf(last);
  if (last.role === 'tool' && /"phase"\s*:\s*"complete"/.test(said)) return sse(res, piece({ content: 'Finished.' }) + piece({}, 'stop'));
  if (last.role === 'tool' && /"revision"/.test(said)) return call(res, 'update_goal', { goal_id: /"id"\s*:\s*"([^"]+)"/.exec(said)[1], revision: Number(/"revision"\s*:\s*(\d+)/.exec(said)[1]), action: 'complete' });
  return call(res, 'get_goal', {});
}

export const chat = bridge => bridge._debug().chats.get('c')?.turn;
/** Every call to the Harness goes through `how(method, send)`, so that a test meets a moment of some milliseconds each time. */
export async function between(bridge, how) {
  while (!bridge._debug().rt?.gw) await wait(20);
  const gw = bridge._debug().rt.gw, rpc = gw.rpc.bind(gw);
  gw.rpc = (method, ...more) => how(method, () => rpc(method, ...more), rpc, ...more);
}
export const within = (over, ms, what) => Promise.race([over, new Promise((_, no) => { setTimeout(() => no(new assert.AssertionError({ message: what })), ms).unref(); })]);
/** A round that works on until it is ended. */
export const work = async res => { res.writeHead(200, { 'content-type': 'text/event-stream' }); while (!res.destroyed) { res.write(piece({ content: 'w ' })); await wait(20); } };
export const POINTS = 'Make the notes: 1. write the first note 2. write the second note 3. write the third note';

export const shell = process.platform === 'win32' ? { name: 'pwsh', run: end => `Set-Content -LiteralPath busy.txt -Value 1; ${end}`, wait: 'Start-Sleep -Seconds 30', red: "Start-Sleep -Milliseconds 700; 'Error: the tests were aborted'; exit 1" }
  : { name: 'bash', run: end => `echo 1 > busy.txt; ${end}`, wait: 'sleep 30', red: "sleep 0.7; echo 'Error: the tests were aborted'; exit 1" };
/** Waits for something; the test fails in place of waiting for ever. */
export const until = async (is, what, ms = 40_000) => { for (const end = Date.now() + ms; !is(); await wait(5)) assert.ok(Date.now() < end, what); };
export const calledComplete = m => m.role === 'tool' && /"phase"\s*:\s*"complete"/.test(textOf(m));
