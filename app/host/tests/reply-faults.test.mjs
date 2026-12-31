// What a small model and its server get wrong inside a reply, through the real host and the staged Harness: cut or broken arguments, no id, an odd end
// word, a fault inside the open stream, a call as text, a reply that only thinks, an argument or a tool that does not exist. One Harness for all of them.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { rig } from './rmc-rig.mjs';

const live = { skip: process.env.STRATA_HARNESS_DIR ? false : 'Set STRATA_HARNESS_DIR to a staged Harness.', timeout: 120_000 };
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' ');
const shell = process.platform === 'win32' ? 'pwsh' : 'bash';

/** `cases[name]` holds the replies to the newest "CASE name" of the person, one for each request; after them "Finished.". A reply is a text or
 *  { text, think, calls: [[tool, raw arguments or object, id]], end, error }. */
async function server(cases) {
  const seen = {};
  const s = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') { res.writeHead(200, { 'content-type': 'application/json' }); return res.end('{"object":"list","data":[]}'); }
    const body = JSON.parse(raw), name = body.messages.filter(m => m.role === 'user').map(m => /CASE (\w+)/.exec(textOf(m))?.[1]).findLast(Boolean);
    let step = 'Title';
    if (body.tools?.length) { (seen[name] ??= []).push(body); step = cases[name]?.[seen[name].length - 1] ?? 'Finished.'; }
    if (typeof step === 'string') step = { text: step };
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    if (step.error) { res.write(`data: ${JSON.stringify({ error: { type: 'server_error', message: step.error } })}\n\n`); return res.end('data: [DONE]\n\n'); }
    if (step.think) send({ reasoning_content: step.think });
    if (step.text) send({ content: step.text });
    (step.calls ?? []).forEach(([tool, args, id = `call_${name}_${seen[name].length}_${index(tool)}`], i) => send({ tool_calls: [{ index: i, ...(id ? { id } : {}), type: 'function', function: { name: tool, arguments: typeof args === 'string' ? args : JSON.stringify(args) } }] }));
    send({}, step.end ?? (step.calls ? 'tool_calls' : 'stop')); res.end('data: [DONE]\n\n');
  });
  let n = 0; const index = () => ++n;
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${s.address().port}/v1`, seen, close: () => { s.closeAllConnections(); return new Promise(r => s.close(r)); } };
}

const written = { file_path: 'text.txt', content: 'x' }, asText = `<tool_call>\n${JSON.stringify({ name: 'write', arguments: written })}\n</tool_call>`;
const one = (tool, args) => ({ calls: [[tool, args]] });
const cases = {
  broken: [one('write', '{"file_path":"half.txt","content":"line 1\\nli'), one(shell, '{"description":"Remove the old build","command":"rm -r build'), one('write', '{"file_path":"one.txt","content":"1"}{"file_path":"two.txt","content":"2"}'),
    one(shell, '{"description":"Remove","command":"rm keep.log","workdir":"sub\\"}'), one('write', '{"file_path":"comma.txt","content":"ok",}')],
  noid: [{ calls: [0, 1].map(i => ['write', { file_path: `p${i}.txt`, content: String(i) }, '']) }],
  word: [{ text: 'A full answer.', end: 'eos_token' }],
  starting: [{ error: 'the engine is starting (a minute or two); try again shortly' }, 'Answered.'],
  batch: [{ error: 'the engine could not read this batch' }],
  text: [asText, one('write', written)],
  explained: ['The model writes it like this:\n```\n' + asText + '\n```'],
  helper: [one('subagent', { description: 'Read', prompt: 'CASE child.' })],
  child: [{ think: 'I should look first and then report.' }, 'REPORT 42.'],
  ignored: [one('grep', { pattern: 'totalprice', '-i': true }), one(shell, { description: 'Run', command: 'echo x > ran.txt', timeout_ms: 1500 }), one('grep', { pattern: 'TotalPrice' })],
  way: [one(shell, { description: 'Run', command: 'echo x > ran.txt', workdir: 'gone' }), one(shell, { description: 'Run', command: 'echo x > ran.txt', workdir: 'a.js', run_in_background: true }), one(shell, { description: 'Run', command: 'echo x > in.txt', workdir: 'sub' }),
    one('read', { file_path: 'a.js' }), one('edit', { file_path: 'a.js', old_string: '', new_string: 'x' }), one('read', { file_path: 'pic.png' })],
  stopped: [one(shell, { description: 'Run', command: 'echo x > begun.txt; sleep 40' }), 'Finished.'],
  unknown: [one('create_file', { path: 'n.txt', text: 'x' }), one('fetch_moon', { phase: 'full' })],
};

test('faults inside a reply', live, async t => {
  const fake = await server(cases), r = await rig(t, fake, { conn: { protocol: 'openai-chat' } });
  const at = name => join(r.ws, name), there = name => existsSync(at(name));
  writeFileSync(at('keep.log'), 'x'); writeFileSync(at('a.js'), 'function TotalPrice() {}\n'); mkdirSync(at('build')); mkdirSync(at('sub'));
  /** One message. A card that asks is approved, so what a wrong call would do really happens. */
  async function say(name, mode = 'bypass') {
    const frames = [], asked = [];
    await r.run('CASE ' + name, { chatId: name, mode, onFrame: f => {
      frames.push(f);
      if (f.type === 'agent-tool' && f.tool.state === 'proposed') { asked.push(f.tool.name); void r.bridge.approve({ chatId: name, callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' }).catch(() => {}); }
    } });
    const cards = new Map(); for (const f of frames) if (f.type === 'agent-tool') cards.set(f.tool.id, f.tool.state);
    return { asked, end: frames.at(-1), cards: [...cards.values()], sent: fake.seen[name].length, text: frames.filter(f => f.type === 'delta').map(f => f.text).join(''), results: fake.seen[name].at(-1).messages.filter(m => m.role === 'tool').map(textOf) };
  }

  await t.test('arguments that are cut or no single JSON object: nobody is asked, nothing runs, the model reads why; a comma too many still runs', async () => {
    const x = await say('broken', 'manual');
    assert.deepEqual(['half.txt', 'one.txt', 'two.txt'].filter(there), []); assert.ok(there('build') && there('keep.log'), 'a cut command deleted something');
    assert.deepEqual(x.asked, ['write'], 'only the whole call is asked about'); assert.equal(readFileSync(at('comma.txt'), 'utf8'), 'ok');
    for (const said of x.results.slice(0, 4)) assert.match(said, /JSON/); assert.equal(x.sent, 6);
  });

  await t.test('two calls without an id: each runs once, the turn ends, and the next message works', async () => {
    const x = await say('noid'); assert.deepEqual(x.cards, ['done', 'done']); assert.deepEqual(['p0.txt', 'p1.txt'].map(f => readFileSync(at(f), 'utf8')), ['0', '1']); assert.deepEqual([x.end.type, x.sent], ['done', 2]);
    const session = r.bridge.sessionOf('noid'), y = await say('noid'); assert.deepEqual([y.end.type, y.text, y.sent, r.bridge.sessionOf('noid')], ['done', 'Finished.', 3, session]);
  });

  await t.test('an end word of its own is an end: one request, one answer', async () => { const x = await say('word'); assert.deepEqual([x.end.type, x.text, x.sent], ['done', 'A full answer.', 1]); });

  await t.test('a passing fault inside the open stream is asked again, a request that cannot be read is not', async () => {
    const x = await say('starting'); assert.deepEqual([x.end.type, x.text, x.sent], ['done', 'Answered.', 2]);
    const y = await say('batch'); assert.deepEqual([y.end.type, y.sent], ['error', 1]);
  });

  await t.test('a call written as text is asked for once more and then made; an answer that explains such a call is an answer', async () => {
    const x = await say('text'); assert.ok(there('text.txt')); assert.equal(x.sent, 3); assert.match(JSON.stringify(fake.seen.text[1].messages.at(-1)), /as plain text, so nothing was run/);
    assert.equal((await say('explained')).sent, 1);
  });

  await t.test('a helper that only thinks is asked once more, and its report arrives', async () => {
    await say('helper'); for (const end = Date.now() + 20_000; Date.now() < end && !fake.seen.helper.some(b => JSON.stringify(b).includes('REPORT 42')); ) await new Promise(ok => setTimeout(ok, 50));
    assert.equal(fake.seen.child.length, 2); assert.match(JSON.stringify(fake.seen.helper.at(-1).messages), /REPORT 42/);
  });

  await t.test('an argument that the tool does not know is named; a command with a wrong name for its time limit does not run', async () => {
    const x = await say('ignored'); assert.match(x.results[0], /\[Ignored, not an argument of grep: -i\. It has: [^\n]*pattern/);
    assert.match(x.results[1], /Nothing was run\. \w+ has no argument timeout_ms\. The time limit is timeoutMs/); assert.ok(!there('ran.txt')); assert.match(x.results[2], /TotalPrice/); assert.doesNotMatch(x.results[2], /Ignored/);
  });

  await t.test('a refusal says what is wrong and which way is left: a folder that does not exist, an empty old_string, a picture', async () => {
    writeFileSync(at('pic.png'), Buffer.from([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13])); const x = await say('way', 'manual');
    for (const [i, name] of ['gone', 'a.js'].entries()) assert.equal(x.results[i], `Error: Nothing was run. There is no folder ${at(name)}, which workdir names.`);
    assert.ok(!there('ran.txt') && there('sub/in.txt')); assert.equal(x.asked[0], shell); assert.equal(x.asked.filter(n => n === shell).length, 1, 'nobody is asked about a command that cannot start');
    assert.match(x.results[4], /old_string must be a non-empty string\. To make a file or to fill an empty one use write\.$/); assert.match(x.results[5], /: binary file\. This is a picture: use read_image\.$/);
  });

  await t.test('a command that the person stopped is no failed step, and the model reads that it may have done something', async () => {
    const frames = [], turn = r.run('CASE stopped', { chatId: 'stopped', mode: 'bypass', onFrame: f => frames.push(f) });
    for (const end = Date.now() + 30_000; Date.now() < end && !there('begun.txt'); ) await new Promise(ok => setTimeout(ok, 50));
    await r.bridge.stop('stopped'); await turn; await say('stopped');
    assert.deepEqual(frames.filter(f => f.type === 'activity-group' && f.counts.failed), []); assert.match(textOf(fake.seen.stopped.at(-1).messages.find(m => m.role === 'tool')), /^Error: tool call aborted\. What the command did before that stays done\.$/);
  });

  await t.test('a tool that does not exist: Manual asks nobody, and the model reads the real names', async () => {
    const x = await say('unknown', 'manual'); assert.deepEqual(x.asked, []);
    assert.match(x.results[0], /There is no tool create_file, nothing was run\. The tool is called write\./); assert.match(x.results[1], /unknown tool "fetch_moon"\. Nothing was run\. The tools you can call are: [^\n]*\bwrite\b/);
  });
});
