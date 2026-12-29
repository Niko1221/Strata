// What one step sends to the model. A result takes a share of the window in tokens, and the thinking of a reply that was stopped is never sent as spoken text.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { countTokens, tokenAt } from '../server/agent/context-budget.mjs';
import { apply } from '../server/agent/plugins/strata-results.mjs';
import { apply as applyContext, projectForeignReasoning } from '../server/agent/plugins/strata-context.mjs';

// Results of recorded requests, with the tokens that the engine of Qwen4-35B-A3B counted for them.
const COUNTED = [
  ['build log', Array.from({ length: 120 }, (_, i) => `[${String(i + 1).padStart(3)}/120] ${'boot kernel drivers network display fonts logo updater signature image'.split(' ')[i / 12 | 0]}: unit ${i % 12 + 1} of 12\n`).join('') + 'Build finished. Checksum 45aff219874d115e\n', 2330],
  ['matches', Array.from({ length: 30 }, (_, i) => `${3405 + 17 * i}:function preis_${200 + i}(menge) {\r\n`).join(''), 449],
  ['list of files', 'total 4\ndrwxr-xr-x 2 root root   29 Dec 25 12:46 .\ndrwxr-xr-x 4 root root   51 Dec 25 12:46 ..\n-rw-r--r-- 1 root root 1547 Dec 25 12:46 test_bestand.py\n---\ntest_abgang (test_bestand.TestBestand.test_abgang) ... ok\ntest_laden_nicht_vorhanden_leer (test_bestand.TestBestand.test_laden_nicht_vorhanden_leer) ... ok\ntest_laden_umlaut_utf8 (test_bestand.TestBestand.test_laden_umlaut_utf8) ... ok\ntest_speichern_und_laden (test_bestand.TestBestand.test_speichern_und_laden) ... ok\ntest_zugang (test_bestand.TestBestand.test_zugang) ... ok\n\n' + '-'.repeat(70) + '\nRan 5 tests in 0.000s\n\nOK\n', 228],
];
// Other scripts and letters that form no words, counted by the same engine. The small generator makes the same letters each time.
const mix = (...rows) => Array.from({ length: 60 }, (_, i) => rows[i % rows.length]).join('\n');
let seed = 1; const letters = Array.from({ length: 5000 }, () => String.fromCharCode(97 + (seed = seed * 48271 % 2147483647) % 26)).join('');
COUNTED.push(
  ['Russian', mix('Склад принимает товар с девяти утра до шести вечера.', 'Если количество меньше нуля, программа должна выдать ошибку.', 'Мы нашли причину сбоя и исправили её вчера.', 'Напишите тест для этой функции и запустите его ещё раз.'), 794],
  ['Thai', mix('ร้านเปิดเวลาเก้าโมงเช้าถึงหกโมงเย็น', 'กรุณาบันทึกไฟล์ก่อนปิดโปรแกรม', 'ราคาสินค้าทั้งหมดรวมภาษีแล้ว'), 559],
  ['Vietnamese', mix('Cửa hàng mở cửa từ chín giờ sáng đến sáu giờ chiều.', 'Vui lòng lưu tệp trước khi đóng chương trình.', 'Giá đã bao gồm thuế và phí vận chuyển.'), 759],
  ['Korean', mix('가게는 오전 아홉 시부터 오후 여섯 시까지 엽니다.', '프로그램을 닫기 전에 파일을 저장하세요.', '가격에는 세금이 포함되어 있습니다.'), 779],
  ['letters that form no words', letters, 2630],   // the count of 5,000 others
  ['a line of one sign', '='.repeat(5000), 79],
);
test('the price of a text is near what an engine counts', () => {
  for (const [kind, text, real] of COUNTED) { const n = countTokens(text); assert.ok(n > real * 0.8 && n < real * 1.6, `${kind}: ${n} for ${real}`); }
  for (const text of ['Überprüfung der Größe', '価格表を読みます', '3cc8eef8f157', '\x1b[31m✗\x1b[0m', '😀'.repeat(9)]) assert.ok(countTokens(text) >= text.length / 4, text);
  assert.equal(countTokens(''), 0); assert.equal(tokenAt('one two', 9), 7); assert.equal(tokenAt('one two', 1), 4);
  const started = performance.now(); for (const s of [' ', '\n', 'a', '=', '7', ' \n']) countTokens(s.repeat(1e6)); assert.ok(performance.now() - started < 5000);
});

/** What the model reads of a result in a window; `shownParts` for one of several texts. */
const shown = async (...a) => (await shownParts(...a))[0];
async function shownParts(name, texts, window, args = {}, inheritedEventCount = 0, limits) {
  const content = [texts].flat().map(text => ({ type: 'text', text }));
  const on = {}, services = { llm: { resolveModelInfo: async () => ({ context: { contextWindow: window } }) }, spillStore: { saveText: async () => ({ locator: '/t/whole.txt', retrievalHint: 'Read it.' }) } };
  apply({ on: (event, fn) => (on[event] ??= []).push(fn), get: key => services[key], tools: { register() {}, get: () => null } }, { limits });
  let decision = { kind: 'accept' }; const exec = { name, arguments: args, callId: 'c', agent: { id: 'a', session: { header: { id: 's' }, inheritedEventCount, requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } } };
  for (const fn of on['tools/post-execute']) { const before = decision; decision = await fn(exec, { content }, async () => before); }
  return (decision.content ?? content).map(b => b.text);
}
const WINDOWS = [16384, 32768, 65536, 131072, 262144, 1048576];
const code = Array.from({ length: 9000 }, (_, i) => `  { nr: ${1000 + i}, preis: ${i % 97}.${i % 10}5, menge: ${i % 13} },`);
const file = lines => `<path>/w/preise.js</path>\n<type>file</type>\n<content>\n${lines.map((l, i) => `${i + 1}: ${l}`).join('\n')}\n</content>`;

test('a read takes at most 15 % of the window in tokens and ends at a whole line with its true number', async () => {
  for (const window of WINDOWS) {
    const text = await shown('read', file(code), window, { file_path: '/w/preise.js' }), label = window + ': ' + countTokens(text) + ' tokens, ' + text.length + ' characters';
    assert.ok(countTokens(text) <= window * 0.15 + 60, label); assert.ok(text.length <= 61000, label);
    if (window >= 65536 && window <= 131072) assert.ok(countTokens(text) > window * 0.13, 'the room is used: ' + label);
    const [, last, next] = /Showing lines 1-(\d+)\. Use offset=(\d+) to continue/.exec(text); assert.equal(Number(next), Number(last) + 1);
    assert.ok(text.includes(`\n${last}: ${code[last - 1]}\n\n(Shortened`), label); assert.ok(!text.includes(`\n${next}: `));
  }
  assert.ok((await shown('read', file(Array(900).fill('a quiet line of words that takes few tokens')), 32768)).length <= 8192, 'up to 40K the pruner of the Harness must not cut it again');
  const small = file(code.slice(0, 300)); assert.equal(await shown('read', small, 65536), small, 'a small file is never cut');
  // A whole test log stays as it is: the request shows a preview of it, with the failure. A log without a preview is a file like any other.
  const tests = file(Array.from({ length: 2000 }, (_, i) => i === 1500 ? '--- FAIL: TestCase1500 (0.00s)' : `--- PASS: TestCase${i} (0.00s)`)), times = file(Array.from({ length: 2000 }, (_, i) => `12:07:${i} 3cc8eef8f1${i} GET /a/${i}`));
  assert.equal(await shown('read', tests, 65536, { file_path: '/w/a.log' }), tests); const cut = await shown('read', times, 65536, { file_path: '/w/a.log' }); assert.match(cut, /Showing lines 1-\d+\. Use offset=/); assert.ok(countTokens(cut) <= 65536 * 0.15 + 60);
  const branch = await shown('read', tests, 65536, { file_path: '/w/a.log' }, 5); assert.match(branch, /Showing lines 1-\d+\. Use offset=/, 'a branch of a chat is shown no previews'); assert.ok(countTokens(branch) <= 65536 * 0.15 + 60);
});

test('a line that does not fit is cut inside, so a read and a search always show something and stay in their share', async () => {
  const long = file(Array.from({ length: 24 }, (_, i) => `${i}${'確'.repeat(2000)}... (line truncated to 2000 chars)`)).replace('/w/preise.js', '/w/' + '資料'.repeat(120));
  const text = await shown('read', long, 16384); assert.match(text, /\n1: 0確{1500,}\.\.\. \(line truncated to \d+ chars\)\n\n\(Shortened for this context window\. Showing lines 1-1\. Use offset=2 to continue\.\)\n<\/content>$/); assert.ok(countTokens(text) <= 16384 * 0.15 + 60, String(countTokens(text)));
  const one = await shown('read', file(['確'.repeat(4000)]), 16384); assert.match(one, /確\.\.\. \(line truncated to \d+ chars\)\n<\/content>$/, 'there is no line 2 to go on with');
  const matches = Array.from({ length: 40 }, (_, i) => `Line ${i + 1}: ${'7'.repeat(1990)}`), head = 'Found 40 matches\n\n/w/a.min.js\n', foot = '\n\n(Full grep result stored at: /t/grep.txt. Read it.)';
  const found = await shown('grep', head + matches.join('\n') + foot, 16384); assert.ok(countTokens(found) <= 16384 * 0.1 + 60); assert.match(found, /^Found 40 matches\n\n\/w\/a\.min\.js\nLine 1: 7{1000,} \(line truncated\)\n\[39 more lines of this result do not fit\. [^\n]*\]\n\n\(Full grep result stored at: \/t\/grep\.txt\. Read it\.\)$/);
  assert.match(await shown('grep', head + matches[0], 16384), /^Found 40 matches\n\n\/w\/a\.min\.js\nLine 1: 7{1000,} \(line truncated\)$/);
  // The answer of curl -i, a script that says one word first, and a line end behind the one long line.
  const records = JSON.stringify(Array.from({ length: 1500 }, (_, i) => ({ id: i, name: 'item ' + i })));
  for (const before of ['HTTP/1.1 200 OK\ncontent-type: application/json\n\n', '']) for (const after of ['\n', '\n\nDone.\n', '']) {
    const out = await shown('bash', before + records + after, 65536), label = JSON.stringify([before, after, out.length]);
    assert.ok(out.startsWith(before + '[{"id":0,"name":"item 0"}'), label); assert.ok(out.includes('"name":"item 1499"}]' + after), label); assert.ok(countTokens(out) > 65536 * 0.07 && countTokens(out) <= 65536 * 0.1 + 60, label + countTokens(out));
  }
  for (const before of ['', 'a']) for (const name of ['bash', 'grep']) assert.ok((await shown(name, before + '😀'.repeat(20000), 65536)).isWellFormed(), 'half an emoji makes an engine refuse the whole request');
});

test('read_batch takes its share of the window too when a second text says what is missing; that one stays whole', async () => {
  const rows = JSON.stringify([1, 2].map(range => ({ range, ok: true, text: file(code.slice(0, 80)) }))), missing = '\nNot in this result (read_batch gives at most 4 ranges of 100 lines): /w/preise.js from line 101. Use read with offset and limit for the rest.';
  const alone = await shownParts('read_batch', rows, 16384), both = await shownParts('read_batch', [rows, missing], 16384);
  assert.ok(countTokens(alone[0]) <= 16384 * 0.1 + 60 && alone[0].length < rows.length); assert.deepEqual(both, [alone[0], missing]);
  assert.deepEqual(await shownParts('read_batch', [rows, missing], 131072), [rows, missing]);
  assert.deepEqual(await shownParts('mcp__a__t', [rows, missing], 16384), [rows, missing], 'the parts of another tool stay as they are');
});

test('the output of a command, a search, a web page and a tool server takes at most 10 % of the window in tokens', async () => {
  const log = Array.from({ length: 9000 }, (_, i) => `2026-12-25T12:${String(i % 60).padStart(2, '0')}:07.${String(i % 1000).padStart(3, '0')}Z 3cc8eef8f1${String(i).padStart(4, '0')} GET /a/${i} 200`);
  // Dense numbers at both ends, words in the middle: the density of the whole says too little about what is kept.
  const uneven = [...log.slice(0, 1500), ...Array(4000).fill('this is a quiet line of words that says nothing much'), ...log.slice(0, 1500)];
  // The end is denser than the beginning. And many errors in the part that is left out.
  const quiet = [...uneven.slice(1500, 5500), ...log.slice(0, 1500)], failing = [...uneven.slice(1500, 3500), ...log.map(l => 'ERROR ' + l), ...uneven.slice(1500, 3500)];
  const matches = 'Found 250 of 9000 matches\n\n/w/a.log\n' + log.slice(0, 250).map((l, i) => `Line ${i + 1}: ${l} ${l} ${l}`).join('\n') + '\n\n(Full grep result stored at: /t/grep.txt. Read it.)';
  const web = 'Fetched http://docs.example/api (HTTP 200)\n\n' + Array.from({ length: 1500 }, (_, i) => `Field number ${i} of the price object.`).join('\n') + '\n\nEnd: use basisPoints';
  for (const window of WINDOWS) for (const [name, text] of [['web_fetch', web], ['mcp__shop__list', JSON.stringify(log)], ['bash', log.join('\n')], ['bash', uneven.join('\n')], ['bash', quiet.join('\n')], ['bash', failing.join('\n')], ['pwsh', log.join(' ')], ['grep', matches]]) {
    const out = await shown(name, text, window), label = `${name} at ${window}: ${countTokens(out)} tokens, ${out.length} characters`;
    assert.ok(countTokens(out) <= window * 0.1 + 60, label); assert.ok(out.length <= 50000, label); assert.ok(countTokens(out) > Math.min(window * 0.05, 9000), 'the room is used: ' + label);
    if (name === 'grep' && window < 200000) assert.match(out, /^Found 250 of 9000 matches\n\n\/w\/a\.log\nLine 1: [^]*\n\[\d+ more lines of this result [^\n]*\]\n\n\(Full grep result stored at: \/t\/grep\.txt\. Read it\.\)$/, label);
    if (name === 'web_fetch' && window < 131072) assert.match(out, /^Fetched http:[^]*characters omitted[^]*End: use basisPoints\nWhole output: \/t\/whole\.txt/, label);
    if (name === 'bash') { assert.match(out, /characters omitted/, label); assert.match(out, /\nWhole output: \/t\/whole\.txt/, label); }
  }
  const paths = Array.from({ length: 90 }, (_, i) => `src/part${i}/index.js`).join('\n'); assert.equal(await shown('glob', paths, 65536), paths);
  const deep = Array.from({ length: 100 }, (_, i) => `src/kunde-${i}/${'deep/'.repeat(12)}index-${i}.tsx`).join('\n') + '\n\n(Showing 100 of 3456 paths, a sample. Full sorted result stored at: /t/g.txt. Read it.)', few = await shown('glob', deep, 16384);
  assert.ok(countTokens(few) <= 16384 * 0.1 + 60); assert.match(few, /index-20\.tsx\n[^]*\n\[\d+ more lines of this result do not fit\. [^\n]*\]\n\n\(Showing 100 of 3456 paths, [^\n]*\)$/);
  // The preview of a test run has the same limit. In a small window this one does not fit, in a larger one it does.
  const run = Array.from({ length: 600 }, (_, i) => `${i % 60 === 30 ? 'not ok' : 'ok'} ${i} 3cc8eef8f1${i} 0.${i}${i}${i} s 7741${i}`).join('\n');
  for (const window of [16384, 131072]) { const out = await shown('bash', run, window), label = window + ': ' + countTokens(out); assert.ok(countTokens(out) <= window * 0.1 + 60, label); assert.equal(/^Test log preview/.test(out), window > 16384 && countTokens(run) > window * 0.1, label); }
});

test('a skill gets a larger share than the output of a command: its rules are needed whole', async () => {
  const rules = Array.from({ length: 3000 }, (_, i) => `- Rule ${i}: 3cc8eef8f1${i}, 7741${i}`).join('\n');   // dense: the limit in characters is not reached before the share
  for (const [window, share] of [[16384, 0.18], [32768, 0.18], [65536, 0.15]]) {
    const out = countTokens(await shown('skill', rules, window)), other = countTokens(await shown('bash', rules, window));
    // Its beginning and its end stay, together four fifths of the share.
    assert.ok(out < window * share * 0.86 && out > window * share * 0.72, `${window}: ${out}`); assert.ok(other <= window * 0.1 + 60);
  }
  // In characters no more than the pruner of the Harness leaves whole (guardPruner): it would take the middle out again, and with it the note where the whole text is.
  const words = 'Always ask before you delete a file of the person. '.repeat(2000);
  for (const limit of [undefined, 32000, 40000, 90000]) {
    const [out] = await shownParts('skill', words, 131072, {}, 0, limit && { p: { m: limit } }), most = Math.min(limit ?? 32000, 49000);
    assert.ok(out.length <= most && out.length > most * 0.7, `${limit}: ${out.length}`); assert.match(out, /\nWhole output: \/t\/whole\.txt/);
  }
});

test('the thinking of a stopped reply of the same model stays out of the request, its words stay', () => {
  const source = { provider: 'p', model: 'm' }, thought = { type: 'reasoning', text: 'Half a thought' }, said = { type: 'text', text: 'Half an answer' };
  const whole = { role: 'assistant', source: { ...source, replayState: {} }, content: [thought, said] };
  const messages = [{ role: 'user', content: [] }, whole, { role: 'assistant', source, content: [thought] }, { role: 'assistant', source, content: [thought, said] }, { role: 'assistant', source, content: [said] }];
  assert.deepEqual(projectForeignReasoning({ ...source, messages }).messages, [messages[0], whole, { role: 'assistant', source, content: [said] }, messages[4]]);
  assert.equal(messages[3].content.length, 2, 'the page still has it');
});

test('the size of a chat leaves out the thinking that is not sent: that of a stopped reply and that of another model', () => {
  const thought = { type: 'reasoning', text: 'x'.repeat(40000) }, said = { type: 'text', text: 'x'.repeat(400) }, state = { blocks: [] };
  const answer = (model, replayState) => ({ type: 'assistant/message', data: { message: { id: model + !!replayState, role: 'assistant', source: { provider: 'p', model, ...(replayState && { replayState }) }, content: [thought, said] } } });
  const measure = (events, baseline, total) => {
    const nodes = events.map((e, seq) => ({ seq, tokens: 10112, heuristicTokens: 10112 })), surfaceTokens = 10112 * nodes.length;
    const meter = { measure: () => ({ nodes, surfaceTokens, totalTokens: total ?? surfaceTokens, baseline: { kind: baseline } }) }; applyContext({ tokenMeter: meter, on() {}, inject() {} });
    return meter.measure({ id: 's', eventAt: seq => events[seq], requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) });
  };
  const whole = answer('m', state), stopped = answer('m'), other = answer('other', state);
  assert.equal(measure([whole], 'estimated').totalTokens, 10112, 'the thinking of this model goes back to it');
  for (const lost of [stopped, other]) { const m = measure([lost, whole], 'estimated'); assert.equal(m.totalTokens, 10112 + 108); assert.deepEqual(m.nodes.map(n => n.tokens), [108, 10112]); }
  // The total rests on the server's own count of the last answer. It holds what that answer thought before Stop, and nothing of an older one.
  assert.equal(measure([whole, stopped], 'usage', 30000).totalTokens, 30000 - 10004);
  assert.equal(measure([stopped, stopped], 'usage', 30000).totalTokens, 30000 - 10004);
  assert.equal(measure([stopped, whole], 'usage', 30000).totalTokens, 30000);
});

/** The real Harness with a model that thinks and speaks as slowly as it is told. `script(user, body)` gives [thinking, words, wait before the end]. */
async function rig(t, script, context = 65536) {
  const requests = [], dir = mkdtempSync(join(tmpdir(), 'request-size-'));
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') return res.end(JSON.stringify({ object: 'list', data: [{ id: 'm', object: 'model' }] }));
    const body = JSON.parse(raw), words = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('');
    const chat = body.messages.map(m => ({ role: m.role, text: words(m), thinking: m.reasoning_content })); if (body.tools?.length || chat.some(m => /evolving goals/.test(m.text))) requests.push(chat);
    const [thinking, said, stay, call] = body.tools?.length ? script(chat) : [null, 'Title'], send = (delta, finish_reason = null) => res.write(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 0, model: 'm', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    for (let i = 0; i < thinking?.length; i += 4000) send({ role: 'assistant', reasoning_content: thinking.slice(i, i + 4000) }); if (said) send({ content: said });
    if (stay) return;   // it goes on until the person stops it
    if (call) send({ tool_calls: [{ index: 0, id: 'call_' + requests.length, type: 'function', function: { name: call[0], arguments: JSON.stringify(call[1]) } }] });
    send({}, call ? 'tool_calls' : 'stop'); res.end('data: [DONE]\n\n');
  });
  await new Promise(done => server.listen(0, '127.0.0.1', done));
  const make = () => createAgentBridge({ dataDir: join(dir, 'profile'), connections: () => [], localInstances: () => [{ id: 'm', label: 'M', modelId: 'm', context, slots: 2, baseUrl: `http://127.0.0.1:${server.address().port}/v1` }], startTimeoutMs: 90000 });
  let agent = make();
  t.after(async () => { await agent.close(); server.closeAllConnections(); server.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); });
  const turn = async (message, stopAt, more, late = 50) => {
    const frames = []; let stopped = false, timer;
    await agent.runTurn({ chatId: 'c', message, workspacePath: dir, mode: 'bypass', ...more, onFrame: f => { frames.push(f); if (stopAt && !stopped && stopAt(f)) { stopped = true; timer = setTimeout(() => agent.stop('c'), late); } } });
    clearTimeout(timer); return frames;
  };
  return { requests, turn, agent: () => agent, restart: async () => { await agent.close(); agent = make(); }, line: async (command, line) => { const frames = []; await agent[command]({ chatId: 'c', line, message: line, workspacePath: dir, mode: 'bypass', onFrame: f => frames.push(f) }); return frames; } };
}
// 100,000 characters without a passage that comes again: a thinking that goes round is stopped by the app itself.
const LONG = 'HALF-A-THOUGHT ' + Array.from({ length: 12500 }, (_, i) => ((i + 1) * 7919 % 99991).toString(26).replace(/\d/g, d => 'qrstuvwxyz'[d]).padEnd(7, 'e')).join(' ');
const REAL = { timeout: 120000, skip: !process.env.STRATA_HARNESS_DIR };
const thoughts = f => /HALF-A-THOUGHT/.test(JSON.stringify(f)), words = f => f.type === 'delta' && /HALF-AN-ANSWER/.test(f.text);
const clean = chat => { const old = chat.filter(m => m.role === 'assistant'); assert.ok(!JSON.stringify(chat).includes('HALF-A-THOUGHT'), JSON.stringify(old)); return old; };

test('the real Harness: Stop in the thinking and Stop in the answer leave no thinking in the next request, also after a restart', REAL, async t => {
  const { requests, turn, restart } = await rig(t, chat => { const at = chat.findLast(m => /TASK-/.test(m.text))?.text ?? ''; return at.includes('TASK-ONE') ? [LONG, null, true] : at.includes('TASK-TWO') ? ['HALF-A-THOUGHT two', 'HALF-AN-ANSWER', true] : [null, 'Fine.']; });
  await turn('TASK-ONE', thoughts, null, 1500);
  await turn('TASK-TWO', words); assert.deepEqual(clean(requests.at(-1)), [], 'nothing was said, so nothing is sent');
  await turn('TASK-THREE'); assert.deepEqual(clean(requests.at(-1)).map(m => m.text), ['HALF-AN-ANSWER']);
  await restart(); await turn('TASK-FOUR'); assert.deepEqual(clean(requests.at(-1)).map(m => m.text), ['HALF-AN-ANSWER', 'Fine.']);
});

test('the real Harness: after Stop in a long thinking no message costs a summary, and nobody is told that the chat was full', REAL, async t => {
  const { requests, turn, line } = await rig(t, chat => /TASK-LOOP/.test(chat.findLast(m => /TASK-/.test(m.text))?.text) ? [LONG, null, true] : [null, 'Fine. '.repeat(300)], 32768);
  await turn('TASK-A Never touch the folder legacy.'); await turn('TASK-B What is 2 + 2?'); const loop = await turn('TASK-LOOP Now do it.', thoughts, null, 1500);
  assert.ok(loop.filter(f => f.type === 'reasoning').reduce((n, f) => n + f.text.length, 0) >= LONG.length, 'the page has all of the thinking');
  for (const message of ['TASK-C Go on.', 'TASK-D ' + 'letter '.repeat(600), 'TASK-E More.']) {   // the size of the chat is asked for before a long message
    const before = requests.length, frames = await turn(message), sent = requests.slice(before);
    assert.equal(sent.length, 1, message.slice(0, 9) + ': ' + sent.map(c => c.at(-1).text.slice(0, 60)).join(' | ')); clean(sent[0]); assert.ok(sent[0].some(m => /folder legacy/.test(m.text)));
    assert.doesNotMatch(JSON.stringify(frames), /% full/);
  }
  const before = requests.length; await line('compactCommand', '/compact'); assert.equal(requests.length - before, 1, 'the summary is not asked for in pieces either'); clean(requests.at(-1));
});

test('the real Harness: the first request after a restart is a summary, and it holds no old thinking either', REAL, async t => {
  const { requests, turn, restart, line } = await rig(t, chat => chat.at(-1).text.includes('TASK-ONE') || /TASK-ONE/.test(chat.findLast(m => /TASK-/.test(m.text))?.text) ? ['HALF-A-THOUGHT', 'HALF-AN-ANSWER', true] : [null, 'Fine. '.repeat(400)]);
  await turn('TASK-ONE ' + 'Some earlier words. '.repeat(600), words); await turn('TASK-TWO'); await turn('TASK-THREE'); await restart(); const before = requests.length;
  await line('compactCommand', '/compact'); const asked = requests.slice(before); assert.ok(asked.length && asked[0].some(m => /evolving goals/.test(m.text)), 'a summary was asked for');
  assert.equal(clean(asked[0])[0].text, 'HALF-AN-ANSWER');
});

test('the real Harness: a stopped goal round and a stopped helper go on without their old thinking', REAL, async t => {
  let goes = 0, helper = 0;
  const { requests, turn, agent, line } = await rig(t, chat => {
    if (chat.some(m => m.role === 'user' && /^HELPER-/.test(m.text))) return helper++ ? [null, 'Fine.'] : ['HALF-A-THOUGHT of a helper', 'HALF-AN-ANSWER', true];
    if (chat.some(m => /<goal_round>/.test(m.text))) return goes++ ? [null, 'Fine.'] : ['HALF-A-THOUGHT of a goal', 'HALF-AN-ANSWER', true];
    const id = /started subagent ([0-9a-f-]{36})/i.exec(chat.map(m => m.text).join('\n'))?.[1], sent = chat.filter(m => m.role === 'tool').length;
    return sent === 0 ? [null, null, false, ['subagent', { description: 'One', prompt: 'HELPER-ONE' }]] : sent === 1 && chat.some(m => m.text === 'Go on.') ? [null, null, false, ['send_message', { agent_id: id, message: 'HELPER-TWO' }]] : [null, 'Fine.'];
  });
  let stop; await turn('Start it.', f => { if (!stop && f.type === 'agent' && f.agent.status === 'working') stop = new Promise(done => setTimeout(done, 1500)).then(() => agent().stopHelper({ chatId: 'c', helperId: f.agent.id })); });
  await stop; await turn('Go on.'); const helped = requests.filter(c => c.some(m => m.role === 'user' && /sent a message: HELPER-TWO/.test(m.text))); assert.ok(helped.length, 'the helper went on'); assert.deepEqual(clean(helped[0]).map(m => m.text), ['HALF-AN-ANSWER']);
  await turn(null, words, { goal: { action: 'create', objective: 'Do the thing.', maxRounds: 2 } }); assert.equal(goes, 1); await line('goalCommand', 'resume');
  const round = requests.findLast(c => c.some(m => /<goal_round>/.test(m.text))); assert.ok(goes > 1, 'the goal went on'); assert.ok(clean(round).some(m => m.text === 'HALF-AN-ANSWER'));
});
