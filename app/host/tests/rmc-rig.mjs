// Fake paid providers (loopback only) with the API rules that matter here, driven through the real bridge, gateway and Harness runtime.
//   anthropic:  a thinking signature is a hash of the prefix that produced it (tools, system, earlier messages, without thinking blocks
//               and cache marks). A replayed block whose prefix changed is refused with the documented 400, unless drop_block is asked for.
//   responses:  store:false + a replayed reasoning item without encrypted_content = 404/400 "Item with id ... not found".
//   chat:       plain chat completions with usage.
// `script(ctx)` returns the reply for one request: { text, think, tool:{name,args}, stop, usage, status, error, streamError, raw }.
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const HOST = process.env.RMC_HOST ? resolve(process.env.RMC_HOST) : resolve(import.meta.dirname, '..');
export const load = path => import(pathToFileURL(join(HOST, path)).href);
const sha = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex').slice(0, 24);
const clean = v => JSON.parse(JSON.stringify(v, (k, x) => (k === 'cache_control' ? undefined : x)));

export const BOUND = (m, c) => `messages.${m}.content.${c}: Invalid \`signature\` in \`thinking\` block. The block is bound to a different conversation. Remove the block, or set \`thinking.block_binding.prefix_mismatch_behavior\` to "drop_block". That setting requires the \`thinking-binding-controls-2026-08-01\` value in the \`anthropic-beta\` header.`;
const strip = messages => messages.map(m => ({ role: m.role, content: Array.isArray(m.content) ? m.content.filter(b => !/thinking/.test(b.type)) : [{ type: 'text', text: m.content }] }));
const prefixOf = (body, n) => sha(clean({ tools: body.tools ?? [], system: body.system ?? [], messages: strip(body.messages.slice(0, n)) }));

function checkAnthropic(body) {
  for (const [i, m] of body.messages.entries()) {
    if (m.role !== 'assistant' || !Array.isArray(m.content)) continue;
    for (const [j, b] of m.content.entries()) if (b.type === 'thinking' && b.signature !== `sig-${prefixOf(body, i)}`) return BOUND(i, j);
  }
  return null;
}
export const marks = body => (JSON.stringify(body).match(/"cache_control":/g) ?? []).length;

export async function fakeProvider({ protocol, script, models = null, check = true, maxOutput = null, needsKey = false, cache = true }) {
  const requests = [], seen = new Set();
  const server = createServer(async (req, res) => {
    const chunks = []; for await (const c of req) chunks.push(c);
    const json = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.method === 'GET') return json(200, { object: 'list', has_more: false, data: models ?? [] });
    const raw = Buffer.concat(chunks).toString(); const body = JSON.parse(raw);
    const entry = { n: requests.length, path: req.url, headers: req.headers, body, status: 200, chars: raw.length };
    requests.push(entry);
    const refuse = (status, type, message) => { entry.status = status; entry.error = message; return json(status, protocol === 'anthropic' ? { type: 'error', error: { type, message }, request_id: 'req_fake' } : { error: { message, type, code: type, param: null } }); };
    if (needsKey && !(req.headers.authorization || req.headers['x-api-key'])) return refuse(401, 'authentication_error', 'missing key');
    const asked = body.max_tokens ?? body.max_completion_tokens ?? body.max_output_tokens;
    if (maxOutput && asked > maxOutput) return refuse(400, 'invalid_request_error', `max_tokens is too large: ${asked}. This model supports at most ${maxOutput} completion tokens, whereas you provided ${asked}.`);
    const drop = body.thinking?.block_binding?.prefix_mismatch_behavior === 'drop_block';
    if (check && protocol === 'anthropic' && !drop) { const bad = checkAnthropic(body); if (bad) return refuse(400, 'invalid_request_error', bad); }
    if (check && protocol === 'openai-responses') {
      const lost = (body.input ?? []).find(x => x.type === 'reasoning' && !x.encrypted_content);
      if (lost && body.store === false) return refuse(404, 'invalid_request_error', `Item with id '${lost.id}' not found. Items are not persisted when \`store\` is set to false. Try again with \`store\` set to true, or remove this item from your input.`);
    }
    // Usage: 4 characters a token. The cached part is the longest marked (Anthropic) prefix this server has answered before.
    const size = Math.ceil(raw.length / 4);
    let read = 0; const key = sha(clean({ t: body.tools, s: body.system ?? body.instructions }));
    if (cache && seen.has(key) && (protocol !== 'anthropic' || marks(body))) read = Math.floor(size * 0.9);
    seen.add(key);
    const reply = await script({ n: entry.n, body, entry, size, read });
    if (reply.status) return refuse(reply.status, reply.error?.type ?? 'error', reply.error?.message ?? 'error');
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const ev = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`);
    const usage = { in: size - read, read, write: 0, out: 20, ...(reply.usage ?? {}) };
    if (protocol === 'anthropic') {
      ev('message_start', { message: { id: `msg_${entry.n}`, type: 'message', role: 'assistant', model: body.model, content: [], stop_reason: null, usage: { input_tokens: usage.in, cache_read_input_tokens: usage.read, cache_creation_input_tokens: usage.write, output_tokens: 1 } } });
      if (reply.streamError) { ev('error', { error: reply.streamError }); return res.end(); }
      let i = 0;
      if (reply.think) { ev('content_block_start', { index: i, content_block: { type: 'thinking', thinking: '', signature: '' } }); ev('content_block_delta', { index: i, delta: { type: 'signature_delta', signature: `sig-${prefixOf(body, body.messages.length)}` } }); ev('content_block_stop', { index: i++ }); }
      if (reply.text) { ev('content_block_start', { index: i, content_block: { type: 'text', text: '' } }); ev('content_block_delta', { index: i, delta: { type: 'text_delta', text: reply.text } }); ev('content_block_stop', { index: i++ }); }
      for (const [k, t] of [reply.tool ?? []].flat().entries()) { ev('content_block_start', { index: i, content_block: { type: 'tool_use', id: `toolu_${entry.n}_${k}`, name: t.name, input: {} } }); ev('content_block_delta', { index: i, delta: { type: 'input_json_delta', partial_json: JSON.stringify(t.args) } }); ev('content_block_stop', { index: i++ }); }
      ev('message_delta', { delta: { stop_reason: reply.stop ?? (reply.tool ? 'tool_use' : 'end_turn'), stop_sequence: null }, usage: { output_tokens: usage.out } });
      ev('message_stop', {});
    } else if (protocol === 'openai-responses') {
      ev('response.created', { response: { id: `resp_${entry.n}`, status: 'in_progress', output: [] } });
      if (reply.streamError) { if (reply.streamError.failed) ev('response.failed', { response: { id: 'r', status: 'failed', error: reply.streamError.failed } }); else ev('error', reply.streamError); return res.end(); }
      const output = []; let i = 0;
      const put = (item, mid = () => {}) => { ev('response.output_item.added', { output_index: i, item: { ...item, ...(item.type === 'function_call' ? { arguments: '' } : {}), ...(item.type === 'message' ? { content: [] } : {}) } }); mid(i); ev('response.output_item.done', { output_index: i, item }); output.push(item); i++; };
      if (reply.think) put({ type: 'reasoning', id: `rs_${entry.n}`, summary: [], ...((body.include ?? []).includes('reasoning.encrypted_content') ? { encrypted_content: `enc_${entry.n}` } : {}) });
      if (reply.text) put({ type: 'message', id: `msg_${entry.n}`, role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: reply.text, annotations: [] }] }, at => { ev('response.content_part.added', { output_index: at, content_index: 0, part: { type: 'output_text', text: '', annotations: [] } }); ev('response.output_text.delta', { output_index: at, content_index: 0, delta: reply.text }); });
      for (const [k, t] of [reply.tool ?? []].flat().entries()) put({ type: 'function_call', id: `fc_${entry.n}_${k}`, call_id: `call_${entry.n}_${k}`, name: t.name, arguments: JSON.stringify(t.args), status: 'completed' });
      const inc = reply.stop === 'length';
      ev(inc ? 'response.incomplete' : 'response.completed', { response: { id: `resp_${entry.n}`, status: inc ? 'incomplete' : 'completed', ...(inc ? { incomplete_details: { reason: 'max_output_tokens' } } : {}), output, usage: { input_tokens: usage.in + usage.read, input_tokens_details: { cached_tokens: usage.read }, output_tokens: usage.out, output_tokens_details: { reasoning_tokens: 0 }, total_tokens: usage.in + usage.read + usage.out } } });
    } else {
      const c = (delta, finish_reason = null, extra = {}) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', model: body.model, choices: [{ index: 0, delta, finish_reason }], ...extra })}\n\n`);
      if (reply.streamError) { res.write(`data: ${JSON.stringify({ error: reply.streamError })}\n\n`); return res.end(); }
      if (reply.think) c({ reasoning_content: 'thinking' });
      if (reply.text) c({ content: reply.text });
      for (const [k, t] of [reply.tool ?? []].flat().entries()) c({ tool_calls: [{ index: k, id: `call_${entry.n}_${k}`, type: 'function', function: { name: t.name, arguments: JSON.stringify(t.args) } }] });
      c({}, reply.stop ?? (reply.tool ? 'tool_calls' : 'stop'));
      res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', model: body.model, choices: [], usage: { prompt_tokens: usage.in + usage.read, completion_tokens: usage.out, prompt_tokens_details: { cached_tokens: usage.read }, total_tokens: usage.in + usage.read + usage.out } })}\n\ndata: [DONE]\n\n`);
    }
    res.end();
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/v1`;
  return { url, requests, close: () => { server.closeAllConnections(); return new Promise(r => server.close(r)); } };
}

/** The bridge with one connection to the fake. Extra fields of the connection (provider, reasoningFormat, apiKey) come from `conn`. */
export async function rig(t, fake, { conn = {}, model = {} } = {}) {
  const { createAgentBridge } = await load('server/agent/agent-bridge.mjs');
  const dir = mkdtempSync(join(tmpdir(), 'rmc-')), ws = join(dir, 'ws'); mkdirSync(ws, { recursive: true });
  const connection = { id: 'paid', kind: 'custom', provider: null, name: 'Paid', baseUrl: fake.url, apiKey: 'sk-ant-fake', ...conn, models: [{ id: 'm', name: 'm', contextMax: null, maxOutput: null, vision: null, reasoning: null, ...model }] };
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [], connections: () => [connection], env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await fake.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* best effort */ } });
  const run = async (message, extra = {}) => { const frames = []; try { await bridge.runTurn({ chatId: 'c', message, workspacePath: ws, mode: 'bypass', choice: { connectionId: 'paid', modelId: connection.models[0].id }, onFrame: f => frames.push(f), ...extra }); } catch (e) { frames.push({ type: 'thrown', message: e.message, code: e.code }); } return frames; };
  return { bridge, run, ws, dir, connection, goal: () => bridge.goalState('c'), log: () => { try { return readFileSync(join(dir, 'agent', 'harness.log'), 'utf8'); } catch { return ''; } } };
}
export const textOf = frames => frames.filter(f => f.type === 'delta').map(f => f.text).join('');
export const errorOf = frames => frames.find(f => f.type === 'error' || f.type === 'thrown') ?? null;
export const brief = f => f && JSON.stringify({ type: f.type, code: f.code, message: f.message?.slice(0, 330), finishReason: f.finishReason });
export { HOST };
