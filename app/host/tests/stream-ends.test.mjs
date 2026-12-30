// Model servers with an odd or missing end of a reply: an empty finish reason, none at all, a short refusal in a goal.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';
import * as streamRepair from '../server/agent/plugins/strata-stream-repair.mjs';
import { DONE, call, finishGoal, listen, live, piece, refuse, rig, sse, textOf, wait } from './helpers/stream-rig.mjs';

/** What the Harness reads when the server sends these bytes in pieces of `size`. */
async function read(text, size = text.length) {
  const bytes = new TextEncoder().encode(text), parts = [];
  for (let i = 0; i < bytes.length; i += size) parts.push(bytes.slice(i, i + size));
  return new Response(ReadableStream.from(parts).pipeThrough(streamRepair.endReason())).text();
}
const reasons = text => [...text.matchAll(/^data: (\{.*\})\r?$/gm)].map(m => JSON.parse(m[1]).choices?.[0]?.finish_reason).filter(Boolean);

test('a reply that ends with [DONE] and gave no reason gets one, in front of [DONE]', async () => {
  const call = piece({ tool_calls: [{ index: 0, id: 'a', function: { name: 'x', arguments: '{}' } }] });
  for (const size of [1, 7, 100_000]) {
    for (const none of [undefined, null, '']) {
      const out = await read(piece({ content: 'Grüße.' }, none) + piece({}, none) + DONE, size);
      assert.deepEqual(reasons(out), ['stop']);
      assert.match(out, /Grüße\./); assert.ok(out.endsWith(DONE)); assert.ok(out.indexOf('"stop"') < out.indexOf('[DONE]'));
    }
    assert.deepEqual(reasons(await read(call + DONE, size)), ['tool_calls']);
    assert.deepEqual(reasons(await read(piece({ reasoning_content: 'hm' }) + 'data: {"choices":[],"usage":{"total_tokens":3},"error":null}\n\n' + DONE, size)), ['stop'], 'thinking counts, and "error": null is no error');
    assert.deepEqual(reasons(await read((piece({ content: 'a' }) + 'data: [DONE]').replaceAll('\n', '\r\n'), size)), ['stop'], 'CRLF, no last line end');
  }
});

test('every other reply passes as it is', async () => {
  for (const text of [
    piece({ content: 'a' }, null) + piece({}, 'length') + 'data: ' + JSON.stringify({ choices: [], usage: { x: 'y'.repeat(9000) } }) + '\n\n' + DONE,   // the reason lies far before the end
    piece({ content: 'cut in the mid' }) + 'data: {"choices":[{"del',                                                                                 // a broken connection: no [DONE], so no reason
    piece({ content: 'said {"finish_reason":"stop"} and\ndata: [DONE]\n' }),                                                                         // the words in an answer are no end
    DONE, piece({ role: 'assistant', content: '' }, null) + DONE,                                                                                    // an empty reply is asked again
    ...['error: {"code":500,"message":"Compute error."}', 'event: error', 'data: {"object":"error","message":"CUDA out of memory","code":500}', 'data: {"text":"NETWORK ERROR","error_code":50001}', 'data: {"detail":"overloaded"}',
      'data: {"choices":null,"base_resp":{"status_code":1002,"status_msg":"rate limit"}}', 'data: {"status":"failed","status_msg":"out of memory"}', 'data: {"type":"error","reason":"CUDA out of memory"}',
      'data: {"success":false,"reason":"worker died"}', 'data: {"code":500,"reason":"worker died"}', 'data: {"code":null,"message":"overloaded"}', ': error: worker died', '{"error":{"message":"worker died"}}',
      'data: {"status_code":500,"reason":"worker died"}', 'data: {"status":500,"reason":"worker died"}', 'data: {"statusCode":503}', 'data: {"exception":"CUDA out of memory"}', 'data: {"type":"server_error","reason":"worker died"}', 'data: {"errors":[{"reason":"worker died"}]}',
      'data: {"status":"completed","code":500,"message":"worker died"}', 'data: {"status_code":500,"message":"done"}', 'data: {"success":true,"code":"503"}', 'data: {"choices":[{"index":0,"delta":{},"finish_reason":null}],"code":500,"message":"worker died"}',
      'data: {"choices":[{"index":0,"delta":{},"finish_reason":null}],"error_msg":"worker died"}', 'data: {"choices":[{"index":0,"delta":{},"finish_reason":null,"error":{"code":502}}]}']
      .map(line => piece({ content: 'Half an ans' }) + line + '\n\n' + DONE),                                                                        // the server reports an error in a form of its own: the answer is not whole
  ]) for (const size of [5, 100_000]) assert.equal(await read(text, size), text);
});

test('a good status line after a whole answer is no error', async () => {
  for (const line of ['{"code":0,"message":"success"}', '{"code":200,"msg":"The stream has ended"}', '{"code":20000,"message":"Success"}', '{"status":"success","message":"all sent"}', '{"success":true,"detail":"all sent"}', '{"message":"ok"}',
    '{"choices":[],"base_resp":{"status_code":0,"status_msg":""}}', '{"choices":[{"index":0,"delta":{}}],"error_code":0,"error_msg":"","message":"m1"}',
    '{"choices":[{"index":0,"delta":{}}],"errors":[]}', '{"choices":[{"index":0,"delta":{}}],"error":{},"error_type":"none"}', '{"status":"completed","message":"Stream finished"}', '{"status":"done","detail":"all sent"}', '{"status_code":200,"message":"Stream finished"}'])
    assert.deepEqual(reasons(await read(piece({ content: 'A whole answer.' }) + 'data: ' + line + '\n\n' + DONE)), ['stop'], line);
});

const chunks = text => [...text.matchAll(/^data: (\{.*\})\r?$/gm)].map(m => JSON.parse(m[1]));
const callsIn = text => chunks(text).flatMap(o => o.choices?.[0]?.delta?.tool_calls ?? []).map(c => [c.index, c.id, c.function?.arguments]);
test('text in parts becomes text and thinking, and the number of an error stands before its words', async () => {
  const [a, b] = chunks(await read(piece({ content: [{ type: 'thinking', thinking: [{ type: 'text', text: 'I ' }, { type: 'text', text: 'think.' }] }] }) + piece({ content: [{ type: 'text', text: 'All ' }, { type: 'text', text: 'good.' }] }, 'stop') + DONE)).map(o => o.choices[0].delta);
  assert.deepEqual([a, b], [{ content: '', reasoning_text: 'I think.' }, { content: 'All good.' }]);
  const error = { code: 502, message: 'Provider disconnected' }, line = o => `data: ${JSON.stringify({ ...o, choices: [{ index: 0, delta: { content: '' }, finish_reason: 'error', ...o.choice }] })}\n\n`;
  for (const text of [line({ error }), line({ choice: { error } })]) assert.equal(chunks(await read(piece({ content: 'I start' }) + text))[1].error.message, '502: {"code":502,"message":"Provider disconnected"}');
  assert.equal(streamRepair.reasonOf({ kind: 'error', failure: { code: 'PI_AI_ERROR', message: 'Provider finish_reason: error' } }).failure.code, 'SERVER');
});

test('two calls with one index or one id stay two calls, and a call that comes in pieces stays one', async () => {
  const one = (index, id, args, name = 'x') => ({ index, ...(id ? { id } : {}), function: { ...(name ? { name } : {}), arguments: args } }), all = async (...pieces) => callsIn(await read(pieces.map(p => piece({ tool_calls: [p].flat() })).join('')));
  assert.deepEqual(await all(one(0, 'a', '{"n":'), one(0, '', '1}', ''), one(0, 'b', '{"n":2}'), one(0, '', ' ', '')), [[0, 'a', '{"n":'], [0, undefined, '1}'], [1, 'b', '{"n":2}'], [1, undefined, ' ']]);
  assert.deepEqual(await all([one(0, 'k', '{}'), one(1, 'k', '{"n":2}')]), [[0, 'k', '{}'], [1, 'k_1', '{"n":2}']]);
  for (const pieces of [[one(0, 'a', '{"n":'), one(0, 'other', '1}', '')], [one(0, 'a', '{"n":'), one(0, 'a', '1}')], [one(1, 'a', '{}'), one(2, 'b', '{}')]]) assert.deepEqual(await all(...pieces), pieces.map(p => [p.index, p.id, p.function.arguments]), 'as it came');
});

test('only good replies to a model request are read, and the fetch from before comes back at the end', async t => {
  const hooks = {}, first = globalThis.fetch, reply = new Response(piece({ content: 'a' }) + DONE), refusal = new Response('no', { status: 400 });
  t.after(() => { globalThis.fetch = first; });
  const plain = globalThis.fetch = async url => /refuse/.test(url) ? refusal : reply;
  streamRepair.apply({ on: (name, f) => { hooks[name] = f; } });
  assert.equal(await fetch('http://x/refuse/chat/completions'), refusal);
  assert.equal(await fetch('http://x/v1/models'), reply);
  assert.equal(await fetch('http://x/messages', { method: 'POST', body: '{"jsonrpc":"2.0"}' }), reply, 'a tool server may have the same path');
  assert.deepEqual(reasons(await (await fetch('http://x/v1/chat/completions')).text()), ['stop']);
  hooks.dispose();
  assert.equal(globalThis.fetch, plain);
});

test('a page or a whole JSON answer is no stream: it is named at once, in every form of request', async t => {
  const page = '<!doctype html>\n<html><head><title>Sign in</title></head></html>', whole = JSON.stringify({ choices: [{ index: 0, message: { content: 'Whole.' }, finish_reason: 'stop' }] }, null, 1);
  const only = (text, size) => new Response(ReadableStream.from(new TextEncoder().encode(text).reduce((parts, byte, i) => { if (i % size === 0) parts.push([]); parts.at(-1).push(byte); return parts; }, []).map(p => new Uint8Array(p))).pipeThrough(streamRepair.onlyStream())).text();
  for (const size of [3, 100_000]) {
    for (const text of [page, whole, '\n' + whole.replaceAll('\n', '')]) await assert.rejects(only(text, size), { message: streamRepair.NO_STREAM });
    for (const text of ['', '{"error":{"message":"model is loading"}}', '{\n "error": {\n  "message": "model is loading"\n }\n}', ': ping\n\n' + piece({ content: '<p>' })]) assert.equal(await only(text, size), text);
  }
  const hooks = {}, first = globalThis.fetch; t.after(() => { globalThis.fetch = first; });
  globalThis.fetch = async () => new Response(page); streamRepair.apply({ on: (name, f) => { hooks[name] = f; } });
  for (const path of ['chat/completions', 'responses', 'messages?beta=true']) await assert.rejects(fetch('http://x/v1/' + path, { method: 'POST', body: '{"stream":true}' }).then(r => r.text()), { message: streamRepair.NO_STREAM });
  hooks.dispose();
});

test('an engine that is not started again for minutes is not asked again', () => {
  const said = message => streamRepair.reasonOf({ kind: 'error', failure: { code: 'SERVER', message } }).failure.code;
  assert.equal(said('503: {"message":"The engine stopped 3 times in 10 minutes, so it is not started again for now (restarting does not help when the same fault repeats)."}'), 'INVALID_REQUEST');
  assert.equal(said('503: {"message":"the model is still loading; try again shortly"}'), 'SERVER');
});

test('a refusal of the rate, the key or the credit is no full window, whatever its words say', () => {
  const code = message => streamRepair.reasonOf({ kind: 'error', failure: { code: 'CONTEXT_WINDOW_EXCEEDED', message } }).failure.code;
  assert.deepEqual(['429: {"message":"Too many tokens"}', 'my-api API error (429): {"message":"Too many tokens"}', '403: {"message":"maximum context length"}', '402: {"message":"context length exceeded"}', '400: {"message":"Too many tokens"}', 'Prompt too long: 429 tokens'].map(code),
    ['RATE_LIMIT', 'RATE_LIMIT', 'AUTH', 'QUOTA', 'CONTEXT_WINDOW_EXCEEDED', 'CONTEXT_WINDOW_EXCEEDED']);
  assert.equal(streamRepair.reasonOf({ kind: 'error', failure: { code: 'RATE_LIMIT', message: '429: {"message":"Request too large for m on tokens per min (TPM): Limit 30000, Requested 40133."}' } }).failure.code, 'CONTEXT_WINDOW_EXCEEDED', 'waiting never makes one request smaller');
});

test('"Too many tokens" with 429 waits and asks again; 403 about the window ends the turn: no summary is asked for', live, async t => {
  const refusal = (res, status, message) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify({ error: { message, type: 'x' } })); };
  const r = await rig(t, (n, body, res) => n === 2 ? refusal(res, 429, 'Too many tokens per minute, please wait before trying again.') : n === 4 ? refusal(res, 403, 'Your plan does not include the maximum context length of 1000000 tokens') : sse(res, piece({ content: 'A full answer.' }, 'stop')), { proxied: false });
  await r.say('runTurn', { message: 'hello' }); let end = await r.say('runTurn', { message: 'and now?' });
  assert.equal(end.type, 'done', end.message); assert.equal(r.seen.length, 3); assert.ok(r.seen[2].at - r.seen[1].at > 300, 'it waited');
  end = await r.say('runTurn', { message: 'and then?' });
  assert.deepEqual([end.code, r.seen.length], ['AUTH', 4]); assert.match(end.message, /Your plan does not include/);
});

test('one request that is larger than the limit of a minute is not asked again as it is: a summary makes it smaller, and the answer comes', live, async t => {
  let over = Infinity; const size = body => JSON.stringify(body).length, summary = body => /Current Work/.test(textOf(body.messages.at(-1)));
  const r = await rig(t, (n, body, res) => {
    if (size(body) > over) { res.writeHead(429, { 'content-type': 'application/json' }); return res.end(JSON.stringify({ error: { message: `Request too large for m in organization o on tokens per min (TPM): Limit ${Math.round(over / 4)}, Requested ${Math.round(size(body) / 4)}. The input or output tokens must be reduced in order to run successfully.`, type: 'tokens', code: 'rate_limit_exceeded' } })); }
    sse(res, piece({ content: summary(body) ? '## Goal\nThe person asks about the shop.\n## Current Work\nEverything was answered.' : over < Infinity ? 'A short answer.' : 'The shop has many parts and each has its rules. '.repeat(500) }, 'stop'));
  }, { proxied: false });
  for (let i = 0; i < 4; i++) await r.say('runTurn', { message: `Tell me about part ${i}.` });
  over = size(r.seen[0].body) + 45_000; const before = r.seen.length; assert.ok(size(r.seen.at(-1).body) > over);
  const end = await r.say('runTurn', { message: 'And now?' }), asked = r.seen.slice(before).map(x => `${summary(x.body) ? 'summary' : 'chat'}${size(x.body) > over ? ' refused' : ''}`);
  assert.equal(end.type, 'done', end.message); assert.equal(asked[0], 'chat refused'); assert.equal(asked.at(-1), 'chat'); assert.ok(asked.includes('summary') && asked.length < 9, asked.join(', ')); t.diagnostic(asked.join(', '));
});

test('an empty finish_reason in every piece is no end: a pause of 6 seconds cuts nothing', { timeout: 25_000 }, async t => {
  const model = await listen(t, async (req, res) => {
    req.resume(); res.writeHead(200, { 'content-type': 'text/event-stream' });
    if (/open/.test(req.url)) { res.write(piece({ content: 'whole' }, 'stop')); return; }   // a real end, and the connection stays open
    res.write(piece({ content: 'First half, ' }, '')); await wait(6000); res.end(piece({ content: 'second half.' }, '') + piece({}, 'stop') + DONE);
  });
  const proxy = createLlmProxy({ targetOf: () => model + '/v1', samplingNow: () => null });
  const front = await listen(t, (req, res) => proxy(req, res, 'k', req.url));
  const ask = path => fetch(front + path, { method: 'POST', body: '{}' }).then(r => r.text());
  const [paused, open] = await Promise.all([ask('/v1/chat/completions'), ask('/v1/open')]);
  assert.match(paused, /First half, [\s\S]*second half\./);
  assert.match(open, /whole[\s\S]*\[DONE\]/, 'a connection that stays open after a real reason is still closed');
});

for (const proxied of [true, false]) test(`a server that never gives a finish reason: the call runs, the answer is whole, nothing is asked twice (${proxied ? 'forwarded' : 'direct, as for a cloud address'})`, live, async t => {
  const r = await rig(t, (n, body, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    if (n === 1) return res.end(piece({ tool_calls: [{ index: 0, id: 'a1', type: 'function', function: { name: 'write', arguments: '{"file_path":"a.txt","content":"A"}' } }] }) + piece({}) + DONE);
    if (n === 2) return res.destroy(void res.write(piece({ content: 'Half an ans' })));   // a break without [DONE] is still asked again
    res.end(piece({ content: 'A full answer.' }, '') + piece({}, '') + DONE);
  }, { proxied });
  const end = await r.say('runTurn', { message: 'write a.txt' });
  assert.equal(end.type, 'done', end.message);
  assert.equal(r.seen.length, 3);
  assert.match(textOf(r.seen[2].body.messages.findLast(m => m.role === 'tool')), /a\.txt/);
  assert.equal(r.text(), 'A full answer.');
});

test('half an answer with an error in a form of its own, then an empty reply: both are asked again', live, async t => {
  const r = await rig(t, (n, body, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    res.end((n === 1 ? piece({ content: 'Half an ans' }) + 'error: {"code":500,"message":"Compute error."}\n\n' : n === 2 ? '' : piece({ content: 'A full answer.' }, 'stop')) + DONE);
  });
  const end = await r.say('runTurn', { message: 'hello' });
  assert.equal(end.type, 'done', end.message);
  assert.equal(r.seen.length, 3);
  assert.equal(r.text(), 'A full answer.');
});

test('a provider that answers in parts: its thinking is shown and not sent back; an error in the stream is asked again; both calls under one index run', live, async t => {
  const parts = (type, value) => piece({ content: [{ type, [type]: value }] }), write = (id, file) => piece({ tool_calls: [{ index: 0, id, type: 'function', function: { name: 'write', arguments: JSON.stringify({ file_path: file, content: 'A' }) } }] });
  const r = await rig(t, (n, body, res) => {
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    res.end(n === 1 ? parts('text', 'I sta') + `data: ${JSON.stringify({ error: { code: 502, message: 'Provider disconnected' }, choices: [{ index: 0, delta: { content: '' }, finish_reason: 'error' }] })}\n\n`
      : n === 2 ? parts('thinking', [{ type: 'text', text: 'Two files.' }]) + write('w1', 'a.txt') + write('w2', 'b.txt') + piece({}, 'tool_calls') + DONE : parts('text', 'A full ') + parts('text', 'answer.') + piece({}, 'stop') + DONE);
  }, { proxied: false });
  const end = await r.say('runTurn', { message: 'write both' });
  assert.equal(end.type, 'done', end.message); assert.equal(r.text(), 'A full answer.');
  assert.deepEqual(['a.txt', 'b.txt'].map(f => existsSync(join(r.ws, f))), [true, true]); assert.equal(r.seen.length, 3);
  assert.match(JSON.stringify(r.frames), /Two files\./, 'the person sees the thinking'); assert.doesNotMatch(JSON.stringify(r.seen[2].body.messages), /Two files\.|reasoning/);
});

test('the chat reads why its helper failed', live, async t => {
  const said = m => textOf(m ?? {}), r = await rig(t, (n, body, res) => {
    const chat = body.messages.some(m => /ASK-A-HELPER/.test(said(m)));
    if (!chat) { res.writeHead(402, { 'content-type': 'application/json' }); return res.end('{"error":{"message":"Insufficient credits","type":"billing"}}'); }
    if (!body.messages.some(m => m.role === 'tool')) return call(res, 'subagent', { description: 'Reader', prompt: 'READ-IT' });
    sse(res, piece({ content: 'Noted.' }, 'stop'));
  }, { proxied: false });
  await r.say('runTurn', { message: 'ASK-A-HELPER' });
  const notice = r.seen.flatMap(q => q.body.messages).map(said).find(x => /failed before it finished/.test(x));
  assert.match(notice, /The reason: The account of this model has no credit left/);
});

test('a sign-in page in place of an answer: one request, and the sentence for it', live, async t => {
  const r = await rig(t, (n, body, res) => { res.writeHead(200, { 'content-type': 'text/html' }); res.end('<html><head><title>Sign in</title></head><body>Please sign in</body></html>'); });
  const end = await r.say('runTurn', { message: 'hello' });
  assert.equal(end.type, 'error'); assert.equal(end.message, streamRepair.NO_STREAM);
  assert.equal(r.seen.length, 1);
});

test('the page tells a server that answers with an error from one that does not answer', live, async t => {
  const r = await rig(t, (n, body, res) => {
    if (n === 1) { res.writeHead(429, { 'content-type': 'application/json' }); return res.end('{"error":{"message":"Rate limit reached","type":"error"}}'); }
    if (n === 2) return res.destroy();
    sse(res, piece({ content: 'A full answer.' }, 'stop'));
  }, { proxied: false });
  const end = await r.say('runTurn', { message: 'hello' });
  assert.equal(end.type, 'done', end.message);
  assert.deepEqual(r.frames.filter(f => f.code === 'retrying').map(f => f.text), ['The model server gave an error. Trying again…', 'The model server did not answer. Trying again…']);
});

test('a goal waits 5, then 15 seconds after a refusal that is no outage, and goes on', live, async t => {
  const refused = [];
  const r = await rig(t, (n, body, res) => {
    if (n === 1) return call(res, 'write', { file_path: 'a.txt', content: 'A' });
    if (refused.length < 2) {
      // What the end of a helper does in the wait: the wait starts again, and no try is lost. Looks that run side by side count one try, not two.
      if (refused.push(Date.now()) === 1) setTimeout(async () => { for (let i = 0; i < 12; i++) { r.bridge._debug().chats.get('c').turn.rearm(); await wait(1); } }, 1500);
      return refuse(res);
    }
    refused.back ??= Date.now();
    finishGoal(body, res);
  });
  const end = await r.say('goalCommand', { line: 'write a.txt' });
  const gaps = [refused[1] - refused[0], refused.back - refused[1]];
  assert.ok(gaps[0] >= 6000 && gaps[0] < 14_000, `first wait: ${gaps[0]} ms`);
  assert.ok(gaps[1] >= 14_900, `second wait: ${gaps[1]} ms`);
  assert.equal(end.type, 'done', end.message);
  assert.equal(end.goalPhase, 'complete');
  assert.ok(r.frames.some(f => f.type === 'status' && f.text === 'The model server gave an error. Trying again…'), 'the page says why nothing happens');
});

test('a goal asks again at once after a cut reply and after empty ones', live, async t => {
  const r = await rig(t, (n, body, res) => n === 1 ? call(res, 'write', { file_path: 'a.txt', content: 'A' }) : sse(res, n === 2 ? piece({ content: 'Cut in the' }, 'length') : piece({}, 'stop')));
  const end = await r.say('goalCommand', { line: 'write a.txt' });
  assert.equal(end.code, 'EMPTY_RESPONSE'); assert.ok(r.seen.length > 3);
  const longest = Math.max(...r.seen.slice(1).map((x, i) => x.at - r.seen[i].at));
  assert.ok(longest < 4900, `longest wait: ${longest} ms`);
});

test('pause and complete end the wait after a refusal at once, and the goal can go on', live, async t => {
  let ready = false; const tries = { c: [], d: [] }, runs = {};
  const r = await rig(t, (n, body, res) => {
    if (ready) return finishGoal(body, res);
    const chat = /goal number two/.test(JSON.stringify(body.messages)) ? 'd' : 'c';
    tries[chat].push(Date.now());
    if (chat === 'c' && tries.c.length === 1) return sse(res, piece({ content: 'Some text' }, 'content_filter'));   // the server did answer: "refused" would be wrong
    refuse(res);
  });
  const start = (chatId, line) => { const frames = [], folder = join(r.ws, chatId); mkdirSync(folder, { recursive: true }); return { frames, over: r.bridge.goalCommand({ chatId, line, workspacePath: folder, mode: 'bypass', thinking: 'Off', choice: { connectionId: 'conn1', modelId: 'm' }, model: { connectionId: 'conn1', modelId: 'm' }, onFrame: f => frames.push(f) }).then(() => Date.now()) }; };
  await Promise.all([['c', 'goal number one', 'pause'], ['d', 'goal number two', 'complete']].map(async ([chatId, line, action]) => {
    const run = runs[chatId] = start(chatId, line);
    while (tries[chatId].length < 2) await wait(50);
    await wait(1500);   // in the wait of 15 seconds
    const asked = Date.now(); await r.bridge.goalControl({ chatId, action });
    const took = await run.over - asked;
    assert.ok(took < 8000, `${action}: the turn ended after ${took} ms`);
    assert.equal(tries[chatId].length, 2);
    // The person ended it: neither the raw error of the server nor "so I paused the goal" is the last word.
    const { type, message, goalPhase } = run.frames.at(-1);
    assert.deepEqual([type, message, goalPhase], ['done', undefined, action === 'pause' ? 'paused' : 'complete']);
  }));
  assert.deepEqual(runs.c.frames.filter(f => f.code === 'retrying').map(f => f.text).filter((k, i, all) => all.indexOf(k) === i), ['The model server gave an error. Trying again…']);
  ready = true;
  const again = start('c', 'resume'); await again.over;
  assert.equal(again.frames.at(-1).goalPhase, 'complete', again.frames.at(-1).message);
});
