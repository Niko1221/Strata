// A model server that stops in the middle of a tool call: half a file must never be written, whatever protocol it speaks and whichever event
// carried the arguments. The real host and the staged Harness (STRATA_HARNESS_DIR) with a fake server on the loopback address.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { rig } from './rmc-rig.mjs';

const live = { skip: process.env.STRATA_HARNESS_DIR ? false : 'Set STRATA_HARNESS_DIR to a staged Harness.' };
const HALF = '{"file_path":"half.txt","content":"line 1\\nline 2\\nli', WHOLE = '{"file_path":"whole.txt","content":"line 1\\nline 2\\n"}';

/** First a write with the given argument text, then a plain answer. `way`: which events of the Responses protocol carry the arguments. */
async function server(protocol, way, args) {
  const requests = [];
  const s = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') { res.writeHead(200, { 'content-type': 'application/json' }); return res.end('{"object":"list","data":[]}'); }
    requests.push(JSON.parse(raw)); const call = requests.length === 1;
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const ev = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`);
    if (protocol === 'anthropic') {
      ev('message_start', { message: { id: 'm', type: 'message', role: 'assistant', model: 'm', content: [], stop_reason: null, usage: { input_tokens: 9, output_tokens: 1 } } });
      ev('content_block_start', { index: 0, content_block: call ? { type: 'tool_use', id: 'toolu_1', name: 'write', input: {} } : { type: 'text', text: '' } });
      ev('content_block_delta', { index: 0, delta: call ? { type: 'input_json_delta', partial_json: args } : { type: 'text_delta', text: 'Finished.' } });
      ev('content_block_stop', { index: 0 }); ev('message_delta', { delta: { stop_reason: call ? 'tool_use' : 'end_turn' }, usage: { output_tokens: 5 } }); ev('message_stop', {});
    } else if (protocol === 'openai-responses') {
      const item = call ? { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'write', arguments: args } : { type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'Finished.', annotations: [] }] };
      ev('response.created', { response: { id: 'r', status: 'in_progress', output: [] } });
      ev('response.output_item.added', { output_index: 0, item: call ? { ...item, arguments: way === 'added' ? args : '' } : { ...item, content: [] } });
      if (call && way === 'delta') { ev('response.function_call_arguments.delta', { output_index: 0, delta: args }); ev('response.function_call_arguments.done', { output_index: 0, arguments: args }); }
      ev('response.output_item.done', { output_index: 0, item });
      ev('response.completed', { response: { id: 'r', status: 'completed', output: [item], usage: { input_tokens: 9, output_tokens: 5, total_tokens: 14 } } });
    } else {
      const c = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
      if (call) c({ tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'write', arguments: args } }] }); else c({ content: 'Finished.' });
      c({}, call ? 'tool_calls' : 'stop'); res.write('data: [DONE]\n\n');
    }
    res.end();
  });
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${s.address().port}/v1`, requests, close: () => { s.closeAllConnections(); return new Promise(r => s.close(r)); } };
}

for (const [protocol, way] of [['openai-chat', 'delta'], ['anthropic', 'delta'], ['openai-responses', 'delta'], ['openai-responses', 'done'], ['openai-responses', 'added']]) {
  test(`${protocol}, arguments in ${way}: half a call is refused, a whole one runs`, live, async t => {
    for (const args of [HALF, WHOLE]) {
      const fake = await server(protocol, way, args), r = await rig(t, fake, { conn: { protocol } });
      const frames = await r.run('Write the file.'), card = frames.filter(f => f.type === 'agent-tool').at(-1)?.tool;
      if (args === WHOLE) assert.equal(readFileSync(join(r.ws, 'whole.txt'), 'utf8'), 'line 1\nline 2\n', JSON.stringify(card));
      else assert.equal(existsSync(join(r.ws, 'half.txt')), false, 'half a file was written: ' + JSON.stringify(card));
      assert.equal(fake.requests.length, 2);
    }
  });
}
