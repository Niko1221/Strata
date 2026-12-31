// A model that calls a tool by the name from its training (read_file), or writes the call as text. What only reads becomes a real call when it is
// whole; what changes something is never made out of text. A call that was not run leaves the history, and the model reads that it was not run.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { endReason } from '../server/agent/plugins/strata-stream-repair.mjs';
import { correctionText } from '../server/agent/tool-fix.mjs';
import { textCall } from '../server/agent/dead-reply.mjs';
import { cutNudge } from '../server/agent/reply-cut.mjs';
import { callItself, ourName, withoutLostCalls } from '../server/agent/written-calls.mjs';
import { played, skip } from './helpers/played-model.mjs';

const live = { skip, timeout: 90_000 };
const call = (name, args) => `<tool_call>\n<function=${name}>\n${Object.entries(args).map(([k, v]) => `<parameter=${k}>\n${v}\n</parameter>\n`).join('')}</function>\n</tool_call>`;
const states = r => r.cards.map(c => `${c.name} ${c.state}`);

// ------------------------------------------------------------------------------------------------ the stream

const string = { type: 'string' }, tool = (name, properties, required) => ({ type: 'function', function: { name, parameters: { type: 'object', properties, required } } });
const BODY = JSON.stringify({ tools: [tool('read', { file_path: string, offset: { type: 'integer' }, limit: { type: 'integer' } }, ['file_path']), tool('glob', { pattern: string, path: string }, ['pattern']),
  tool('grep', { pattern: string, case_sensitive: { type: 'boolean' } }, ['pattern']), tool('write', { file_path: string, content: string }, ['file_path', 'content'])] });
const piece = (delta, finish_reason = null) => `data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`;
const DONE = 'data: [DONE]\n\n';
/** A reply with this text in pieces of `size`, then these real calls. */
const reply = (text, { size = 5, calls = [], finish = calls.length ? 'tool_calls' : 'stop' } = {}) => {
  let out = piece({ role: 'assistant', content: '' }); for (let i = 0; i < text.length; i += size) out += piece({ content: text.slice(i, i + size) });
  calls.forEach(([name, args], index) => { out += piece({ tool_calls: [{ index, id: 'own' + index, type: 'function', function: { name, arguments: '' } }] }) + piece({ tool_calls: [{ index, function: { arguments: args } }] }); });
  return out + (finish ? piece({}, finish) : '') + DONE;
};
async function heard(text, body = BODY) {
  const raw = await new Response(new Response(text).body.pipeThrough(endReason(body))).text(), calls = []; let words = '', reason;
  for (const [, line] of raw.matchAll(/^data: (\{.*\})$/gm)) {
    const c = JSON.parse(line).choices[0]; words += c.delta.content ?? ''; reason = c.finish_reason ?? reason;
    for (const t of c.delta.tool_calls ?? []) { calls[t.index] ??= { id: t.id, name: '', args: '' }; calls[t.index].name += t.function.name ?? ''; calls[t.index].args += t.function.arguments ?? ''; }
  }
  return { raw, words, reason, ids: calls.map(c => c.id), calls: calls.map(c => [c.name, c.args]) };
}

test('a whole call of a reading tool at the end of a reply becomes a call of our tool', async () => {
  for (const size of [1, 5, 9000]) {
    const r = await heard(reply('I look.\n\n' + call('read_file', { file_path: 'a.txt', offset: 3, limit: 20 }) + '\n', { size }));
    assert.deepEqual(r.calls, [['read', '{"file_path":"a.txt","offset":3,"limit":20}']]); assert.equal(r.words.trim(), 'I look.'); assert.equal(r.reason, 'tool_calls'); assert.match(r.ids[0], /^call_/);
  }
  const two = await heard(reply(call('list_files', { pattern: '**/*.js' }) + '\n<tool_call>{"name": "grep_search", "arguments": {"pattern": "x < y", "case_sensitive": true}}</tool_call>', { finish: '' }));
  assert.deepEqual(two.calls, [['glob', '{"pattern":"**/*.js"}'], ['grep', '{"pattern":"x < y","case_sensitive":true}']]); assert.equal(two.reason, 'tool_calls', 'also without a reason'); assert.equal(two.words, ''); assert.notEqual(two.ids[0], two.ids[1]);
  // As the model wrote it in a recorded run: behind a colon, the second call directly behind the first.
  const glued = await heard(reply('I will look for errors:' + call('read_file', { file_path: '/w/lager/__main__.py', offset: 255, limit: 36 }) + call('read_file', { file_path: '/w/lager/bestand.py', offset: 1, limit: 30 })));
  assert.deepEqual(glued.calls.map(c => JSON.parse(c[1]).file_path), ['/w/lager/__main__.py', '/w/lager/bestand.py']); assert.equal(glued.words, 'I will look for errors:');
  const beside = await heard(reply(call('open_file', { file_path: 'b.txt' }), { calls: [['read', '{"file_path":"a.txt"}']] }));
  assert.deepEqual(beside.calls, [['read', '{"file_path":"a.txt"}'], ['read', '{"file_path":"b.txt"}']], 'beside a real call it comes after it');
});

test('everything else goes on byte for byte', async () => {
  const good = call('read_file', { file_path: 'a.txt' });
  for (const [why, text, more] of [
    ['a tool that changes something', call('write_file', { file_path: 'a.txt', content: 'x' })], ['a tool that runs a program', call('run_shell_command', { command: 'ls' })],
    ['our own name', call('read', { file_path: 'a.txt' })], ['an unknown name', call('fetch_moon', { file_path: 'a.txt' })], ['no object name', call('constructor', { file_path: 'a.txt' })],
    ['in a code fence', 'So:\n```xml\n' + good + '\n```'], ['in an open code fence', '```\n' + good], ['in the middle', good + '\nThis reads the file.'], ['quoted', 'Write `' + good + '`'],
    ['not closed', good.slice(0, -5)], ['a parameter that our tool does not know', call('read_file', { path: 'a.txt' })], ['a parameter too many', call('read_file', { file_path: 'a.txt', encoding: 'utf8' })],
    ['a parameter of another kind', call('read_file', { file_path: 'a.txt', offset: 'top' })], ['a parameter is missing', call('grep_search', {})], ['an enum or list', '<tool_call>{"name":"read_file","arguments":{"file_path":["a.txt"]}}</tool_call>'],
    ['cut by the length', good, { finish: 'length' }], ['a word that begins like it', 'a < b, <tool, <tool_call and more words'], ['an open tag at the end', 'It ends with <tool_c'], ['with a call that writes behind it', good + '\n' + call('write_file', { file_path: 'a', content: 'b' })],
  ]) for (const size of [1, 7, 9000]) { const sent = reply(text, { size, ...more }), r = await heard(sent); assert.equal(r.raw, sent, why); }
  const sent = reply(good); assert.equal((await heard(sent, JSON.stringify({ tools: [tool('write', {}, [])] }))).raw, sent, 'the tool is not offered');
  assert.equal((await heard(sent, 'no json')).raw, sent); assert.equal((await heard(sent, JSON.stringify({ tools: [...JSON.parse(BODY).tools, tool('read_file', {}, [])] }))).raw, sent, 'the server has a tool of this name');
  const broken = reply(good).split(piece({}, 'stop'))[0]; assert.equal((await heard(broken)).raw, broken, 'the connection broke');
});

test('a real call under such a name gets our name, and only when it fits', async () => {
  const r = await heard(reply('Look:', { calls: [['read_file', '{"file_path":"a.txt"}'], ['write_file', '{"file_path":"b"}'], ['ls', '{"dir":"."}'], ['find_files', '{"pattern":"*.md"}']] }));
  assert.deepEqual(r.calls.map(c => c[0]), ['read', 'write_file', 'ls', 'glob']); assert.deepEqual(r.ids, ['own0', 'own1', 'own2', 'own3']); assert.equal(r.words, 'Look:'); assert.equal(r.calls[0][1], '{"file_path":"a.txt"}');
  const numbers = await heard(reply('', { calls: [['read_file', '{"file_path":"a.txt","offset":"2","limit":"1"}'], ['write_file', '{"file_path":"b","limit":"1"}']] }));
  assert.deepEqual(numbers.calls, [['read', '{"file_path":"a.txt","offset":2,"limit":1}'], ['write_file', '{"file_path":"b","limit":"1"}']], 'as our tool takes them, like the same call as text');
});

test('text is shown while it comes: only a possible call is kept back', async () => {
  const s = endReason(BODY), w = s.writable.getWriter(), out = s.readable.getReader(), dec = new TextDecoder();
  void w.write(new TextEncoder().encode(piece({ content: 'First words ' }))); assert.match(dec.decode((await out.read()).value), /First words/);
  void w.write(new TextEncoder().encode(piece({ content: 'a <b> c' }))); assert.match(dec.decode((await out.read()).value), /<b> c/);
  // An open call that grows and grows is no read of a file: it is given on, not kept until the end.
  const next = out.read(), open = '<tool_call>\n<function=read_file>\n<parameter=file_path>\n'; let shown = false; void next.then(() => { shown = true; });
  void w.write(new TextEncoder().encode(piece({ content: open + 'x'.repeat(5000) }))); await new Promise(r => setTimeout(r, 20)); assert.equal(shown, false);
  void w.write(new TextEncoder().encode(piece({ content: 'x'.repeat(5000) }))); await new Promise(r => setTimeout(r, 200)); assert.equal(shown, true); assert.match(dec.decode((await next).value), /<function=read_file>/);
  void w.close(); while (!(await out.read()).done);
});

// ------------------------------------------------------------------------------------------------ what the model reads

test('the correction names the one tool that was meant, without the list', () => {
  const declared = ['pwsh', 'read', 'write', 'edit'];
  assert.equal(correctionText({ rejected: [{ name: 'write_file' }], declared }), 'Tool error: There is no tool write_file, nothing was run. The tool is called write.');
  assert.equal(correctionText({ rejected: [{ name: 'run_shell_command' }, { name: 'moon' }], declared }),
    'Tool error: There is no tool run_shell_command, nothing was run. The tool is called pwsh.\nTool error: no such tool: moon. Nothing was run. The tools you can call are: pwsh, read, write, edit.');
  assert.equal(ourName('bash', ['pwsh', 'bash']), undefined, 'a tool that is there keeps its name'); assert.equal(ourName('toString', declared), undefined);
  assert.equal(textCall(call('write_file', { file_path: 'a' }), declared), 'write_file'); assert.equal(textCall(call('moon', {}), declared), null);
  const open = 'I write.\n' + call('write_file', { file_path: 'a' }).replace('\n</tool_call>', ''); assert.equal(textCall(open, declared), 'write_file', 'only the last tag is missing');
  assert.equal(textCall(open + '\nThat is how it looks.', declared), null); assert.equal(textCall(open.replace('\n</function>', ''), declared), null, 'a call that is not whole');
});

test('the history loses the calls that were not run, and keeps every block', () => {
  const text = t => ({ type: 'text', text: t }), real = id => ({ type: 'tool-call', id, name: 'read', arguments: '{}' }), result = id => ({ role: 'tool', toolCallId: id, content: [text('ok')] });
  const tools = [{ name: 'read' }, { name: 'write' }], shape = messages => withoutLostCalls({ messages, tools }).messages;
  const alone = shape([{ role: 'user', content: [text(call('write_file', {}))] }, { role: 'assistant', content: [text('I write.\n' + call('write_file', {}) + '\n' + call('write_file', {}))] }, { role: 'assistant', content: [text(call('read', {}))] }]);
  assert.match(alone[0].content[0].text, /write_file/, 'the words of the person stay'); assert.deepEqual(alone[1].content, [text('I write.')]); assert.deepEqual(alone[2].content, [text('')]);
  const beside = shape([{ role: 'assistant', content: [text('A\n' + call('write_file', { file_path: 'x' }) + '\nB'), real('1'), real('2')] }, result('1'), result('2'), { role: 'assistant', content: [real('3')] }, result('3')]);
  assert.equal(beside[0].content.length, 3); assert.equal(beside[0].content[0].text, 'A\n\nB'); assert.equal(beside[1].content.length, 1); assert.equal(beside[4].content.length, 1);
  assert.equal(beside[2].content[1].text, '\n[Not run: write_file. You wrote this call as text in the same reply. write_file is called write here. If it is still needed, call the tool itself.]');
  for (const t of ['```\n' + call('write_file', {}) + '\n```', call('write_file', {}) + '\nThat was an example.', 'The tag <tool_call> opens a call.']) { const options = { messages: [{ role: 'assistant', content: [text(t)] }], tools }; assert.equal(withoutLostCalls(options), options); }
  const fence = '```\n' + call('write_file', {}) + '\n```', both = shape([{ role: 'assistant', content: [text(fence + '\n' + call('edit_file', {})), real('1')] }, result('1')]);
  assert.equal(both[0].content[0].text, fence, 'a call in a code fence stays, also beside a real call'); assert.match(both[1].content[1].text, /^\n\[Not run: edit_file\. /);
  const blocks = [text('One:\n' + call('write_file', {})), text('That was it.')]; assert.deepEqual(shape([{ role: 'assistant', content: blocks }])[0].content, blocks, 'only what the reply ends with');
});

test('an example and the start of a call that was cut stay in the history, a refused call goes out', () => {
  const text = t => [{ type: 'text', text: t }], tools = [{ name: 'read' }, { name: 'write' }], after = (reply, ...rest) => withoutLostCalls({ messages: [{ role: 'assistant', content: text(reply) }, ...rest], tools }).messages[0].content[0].text;
  const example = 'It looks like this:\n' + call('get_weather', { city: 'Berlin' }), cut = 'I write.\n' + call('write_file', { file_path: 'a', content: 'line one\nline two' }).split('\n</parameter>\n</function>')[0];
  const person = t => ({ role: 'user', content: text(t) }), refused = person(correctionText({ rejected: [{ name: 'get_weather' }], declared: ['read', 'write'] }));
  assert.equal(after(example), example); assert.equal(after(example, person('Explain the third line of it.')), example);
  assert.equal(after(example, person('Runtime context'), refused), 'It looks like this:', 'the correction names it');
  assert.equal(after(example, person('Thanks.'), { role: 'assistant', content: text('ok') }, refused), example, 'a correction of a later reply');
  assert.equal(after(cut), cut); assert.equal(after(call('write_file', {}) + '\n' + cut.slice(9)), '\n' + cut.slice(9), 'only the closed one goes');
});

test('each call that goes out of the history is named behind it: by the correction, or by a note at the next message', () => {
  const text = t => [{ type: 'text', text: t }], tools = [{ name: 'read' }, { name: 'write' }], says = t => ({ role: 'assistant', content: text(t) }), person = t => ({ role: 'user', content: text(t) }), shape = (...messages) => withoutLostCalls({ messages, tools }).messages.map(m => m.content.map(b => b.text ?? b.type).join('|'));
  const one = call('write_file', { file_path: 'a.html', content: 'x' }), two = call('write', { file_path: 'b.js', content: 'y' }), cut = two.split('\n</parameter>\n</function>')[0];
  assert.deepEqual(shape(says('I write.\n' + one + '\n' + cut), person('Runtime context'), person(cutNudge({}))), ['I write.\n\n' + cut, 'Runtime context', cutNudge({}) + '|\n[Not run: write_file a.html, write b.js. You wrote this call as text in your last reply. write_file is called write here. If it is still needed, call the tool itself.]'], 'the one that was cut stays and is named too');
  assert.deepEqual(shape(says('So:\n' + cut), person('Go on.')), ['So:\n' + cut, 'Go on.'], 'an open call in a reply that was not cut');
  assert.match(shape(says(one + '\n' + two), person('Go on.'))[1], /\[Not run: write_file a\.html, write b\.js\. /);
  for (const shown of [true, false]) {
    const asked = person(callItself('write_file', 'write', shown)), example = 'So:\n' + one;
    assert.deepEqual(shape(says(example), asked), ['So:', asked.content[0].text], 'the correction names it: no note'); assert.match(shape(says(two + '\n' + one), asked)[1], /\[Not run: write b\.js\. /, 'the other one is not named by it');
    assert.equal(shape(says(example), asked, says('It was only an example.'), person('Explain it.'))[0], shown ? example : 'So:', 'an example is there again, a call that was dropped is not');
    assert.equal(shape(says(example), asked, says(one), person('Go on.'))[0], 'So:'); assert.equal(shape(says(example), asked, { role: 'assistant', content: [{ type: 'tool-call', id: '1', name: 'write', arguments: '{}' }] })[0], 'So:');
  }
  const unread = person(correctionText({ unread: { reason: 'cut_off' } })), open = one.replace('\n</tool_call>', '');
  for (const t of [open, cut, '<tool_call>\n{"tool": "read"}\n</tool_call>']) assert.deepEqual(shape(says('So:\n' + t), unread), ['So:', unread.content[0].text], 'a call that could not be read goes too');
  assert.equal(shape(says('So:\n' + open), person(callItself('write_file', 'write', true)))[0], 'So:');
});

// ------------------------------------------------------------------------------------------------ with the real Harness

test('read_file as text and as a real call: one read each, no request for nothing, no markup anywhere', live, async t => {
  const m = await played(t); writeFileSync(join(m.ws, 'a.txt'), 'the first file\n'); writeFileSync(join(m.ws, 'b.txt'), 'the second file\n');
  for (const mode of ['bypass', 'plan', 'manual']) {
    const r = await m.turn([{ text: 'I read it.\n' + call('read_file', { file_path: 'a.txt' }) }, { calls: [['read_file', { file_path: 'b.txt' }]] }], { mode, chatId: mode });
    assert.deepEqual(states(r), ['read done', 'read done'], mode); assert.equal(r.sent.length, 3); assert.match(r.results[0], /the first file/); assert.match(r.results[1], /the second file/);
    assert.doesNotMatch(r.words + r.said, /tool_call|read_file/); assert.equal(r.asked, 0);
  }
});

test('write_file as text is never run: the model reads the real name at once, the next request has no markup, the log keeps it', live, async t => {
  const m = await played(t);
  for (const [mode, asked] of [['bypass', 0], ['manual', 1]]) {
    const file = mode + '.txt', r = await m.turn([{ text: 'I write.\n' + call('write_file', { file_path: file, content: 'x' }) }, () => { assert.ok(!existsSync(join(m.ws, file))); return { calls: [['write', { file_path: file, content: 'x' }]] }; }], { mode, chatId: mode, answer: 'approve' });
    assert.deepEqual(states(r), ['write done']); assert.equal(r.asked, asked); assert.ok(existsSync(join(m.ws, file))); assert.equal(r.sent.length, 3);
    assert.match(r.said, /There is no tool write_file, nothing was run\. The tool is called write\./); assert.doesNotMatch(r.said, /<tool_call>|<function=/);
  }
  assert.match(m.log(), /<function=write_file>/, 'the log of the chat keeps the reply');
  const plan = await m.turn([{ text: call('write_file', { file_path: 'p.txt', content: 'x' }) }], { mode: 'plan', chatId: 'plan' });
  assert.ok(!existsSync(join(m.ws, 'p.txt'))); assert.ok(!states(plan).includes('write done'));
});

test('the Strata server marks such a reply: a call that was run is not corrected as well, one that was not is corrected once', live, async t => {
  const m = await played(t), marks = name => ({ strata_rejected_tool_calls: [{ name, reason: 'undeclared' }] }); writeFileSync(join(m.ws, 'a.txt'), 'the first file\n');
  const read = await m.turn([{ text: call('read_file', { file_path: 'a.txt' }), marks: marks('read_file') }], { chatId: 'read' });
  assert.deepEqual(states(read), ['read done']); assert.equal(read.sent.length, 2); assert.doesNotMatch(read.said, /nothing was run|Tool error/); assert.equal(read.words, 'Finished.');
  const write = await m.turn([{ text: call('write_file', { file_path: 'b.txt', content: 'x' }), marks: marks('write_file') }, { calls: [['write', { file_path: 'b.txt', content: 'x' }]] }], { chatId: 'write' });
  assert.deepEqual(states(write), ['write done']); assert.equal(write.sent.length, 3); assert.equal(write.said.split('There is no tool write_file').length, 2);
  const twice = await m.turn([1, 2, 3, 4, 5, 6].map(() => ({ text: call('write_file', { file_path: 'c.txt', content: 'x' }), marks: marks('write_file') })), { chatId: 'twice' });
  assert.deepEqual(states(twice), []); assert.equal(twice.sent.length, 4, 'asked again once in the turn and corrected twice, not for ever'); assert.ok(!existsSync(join(m.ws, 'c.txt')));
});

test('a call as text beside a real one: the result of the real one says that it was not run', live, async t => {
  const m = await played(t); writeFileSync(join(m.ws, 'a.txt'), 'the first file\n');
  const r = await m.turn([{ text: call('write_file', { file_path: 'n.txt', content: 'x' }), calls: [['read', { file_path: 'a.txt' }]] }, { calls: [['read', { file_path: 'a.txt', offset: 1 }]] }]);
  assert.match(r.results[0], /the first file[\s\S]*\[Not run: write_file\. [^\n]*\]$/); assert.doesNotMatch(r.results[1], /Not run/); assert.doesNotMatch(r.said, /<tool_call>/); assert.ok(!existsSync(join(m.ws, 'n.txt')));
});

test('a call as text that the length limit cut: the model that is asked to carry on still reads what it wrote', live, async t => {
  const m = await played(t), body = call('write_file', { file_path: 'a.html', content: '<p>part one</p>\nLAST LINE' }).split('\n</parameter>\n</function>')[0];
  const r = await m.turn([{ text: 'I write the page now.\n' + body, finish: 'length' }]);
  assert.equal(r.sent.length, 2); assert.match(r.said, /Carry on from where it stopped/); assert.ok(r.said.includes(body), 'its text is still there'); assert.match(r.said, /\[Not run: write_file a\.html\. /, 'and it reads that nothing was written');
});

test('an example call that the person asked for is still there for the next question', live, async t => {
  const m = await played(t), example = 'Qwen writes a call like this:\n\n' + call('get_weather', { city: 'Berlin' });
  await m.turn([{ text: example }]); const r = await m.turn([{ text: 'Sure.' }], { message: 'Explain the third line of it.' }); assert.ok(r.said.includes(example));
});

test('an example of our own tools: the model is told that it may leave it, nothing asks a second time, and it is there again for the next question', live, async t => {
  const m = await played(t), marks = { strata_rejected_tool_calls: [{ name: 'write_file', reason: 'undeclared' }] };
  for (const [name, more] of [['write_file', { marks }], ['write_file', {}], ['write', {}]]) {
    const chatId = name + !!more.marks, example = 'Qwen writes a call like this:\n\n' + call(name, { file_path: 'config.json', content: '{}' });
    const r = await m.turn([{ text: example, ...more }, { text: 'It was only an example.' }], { chatId, message: 'Show me a raw call. Do not run it.' });
    assert.equal(r.sent.length, 2); assert.equal(r.left, 0); assert.match(r.said, /nothing was run\.[^\n]* If you meant to run it, call the tool itself\. If it was only an example for the person, run nothing and end your reply\./);
    const s = await m.turn([{ text: 'Sure.' }], { chatId, message: 'Explain the third line of it.' }); assert.ok(s.said.includes(example), name); assert.doesNotMatch(s.said, /\[Not run/); assert.ok(!existsSync(join(m.ws, 'config.json')));
  }
});

test('a whole call as text in a reply that was cut: the model that carries on reads which file was not written', live, async t => {
  const m = await played(t), one = call('write_file', { file_path: 'index.html', content: '<p>x</p>' }), cut = call('write_file', { file_path: 'app.js', content: 'let a = 1;' }).split('\n</parameter>\n</function>')[0];
  for (const [chatId, text] of [['two', one + '\n' + cut], ['one', one + '\n']]) {
    const r = await m.turn([{ text: 'I write.\n' + text, finish: 'length' }], { chatId }); assert.equal(r.sent.length, 2); assert.match(r.said, chatId === 'two' ? /Carry on from where it stopped[^\n]*\n+\[Not run: write_file index\.html, write_file app\.js\. / : /Carry on from where it stopped[^\n]*\n+\[Not run: write_file index\.html\. /); assert.equal(r.said.includes(cut), chatId === 'two');
  }
});

test('a call that is carried on as text after the cut, or lacks its last tag, does not end the turn as if it were done', live, async t => {
  const m = await played(t), whole = call('write_file', { file_path: 'a.html', content: '<p>one</p>\n<p>two</p>\n<p>three</p>' }), at = whole.indexOf('<p>two'), later = whole.indexOf('<p>three');
  for (const [chatId, replies] of [['two', [{ text: 'I write.\n' + whole.slice(0, at), finish: 'length' }, { text: whole.slice(at) }]], ['three', [{ text: whole.slice(0, at), finish: 'length' }, { text: whole.slice(at, later), finish: 'length' }, { text: whole.slice(later) }]], ['tag', [{ text: whole.replace('\n</tool_call>', '') }]]]) {
    const r = await m.turn([...replies, { calls: [['write', { file_path: chatId + '.html', content: 'x' }]] }], { chatId }); assert.deepEqual(states(r), ['write done'], chatId); assert.equal(r.sent.length, replies.length + 2); assert.match(r.said, /There is no tool write_file, nothing was run\. The tool is called write\./);
  }
  const tag = await m.turn([{ text: 'A call of Qwen ends with </tool_call>' }], { chatId: 'words' }); assert.equal(tag.sent.length, 1, 'the tag alone is no call');
});

test('a real call of write_file is refused with the one name', live, async t => {
  const m = await played(t);
  const r = await m.turn([{ calls: [['write_file', { file_path: 'n.txt', content: 'x' }]] }]);
  assert.match(r.results[0], /There is no tool write_file, nothing was run\. The tool is called write\./); assert.doesNotMatch(r.results[0], /The tools you can call/); assert.ok(!existsSync(join(m.ws, 'n.txt')));
});
