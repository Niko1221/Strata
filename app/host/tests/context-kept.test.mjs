// What the model still has in front of it when a chat reaches the limit of its window: one real Harness with a played model that counts its prompt.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { crc32, deflateSync } from 'node:zlib';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { compactionThreshold, localOutputBudget } from '../server/agent/profile.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { materializeSkills } from '../server/skill-files.mjs';
import { createUserRules, rulesFile } from '../server/user-rules.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join('\n');
const SMALL = 32768, WIDE = 65536, LIMIT = compactionThreshold(WIDE, localOutputBudget(WIDE), {}), PICTURE = 2500;
const lines = (n, line) => Array.from({ length: n }, (_, i) => line(i)).join('\n') + '\n';
const shell = file => ({ call: [process.platform === 'win32' ? 'pwsh' : 'bash', { command: `${process.platform === 'win32' ? 'Get-Content' : 'cat'} ${file}`, description: 'Show the log' }] });
const code = name => lines(230, i => `export function ${name}${i}() { return ${i}; }`);

function png(side) {
  const chunk = (type, data) => { const b = Buffer.alloc(12 + data.length); b.writeUInt32BE(data.length, 0); b.write(type, 4); data.copy(b, 8); b.writeUInt32BE(crc32(b.subarray(4, 8 + data.length)), 8 + data.length); return b; };
  const head = Buffer.alloc(13); head.writeUInt32BE(side, 0); head.writeUInt32BE(side, 4); head[8] = 8;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', deflateSync(Buffer.alloc((side + 1) * side))), chunk('IEND', Buffer.alloc(0))]);
}

test('one Harness', { skip, timeout: 170_000 }, async main => {
  let play, asked;
  // Three characters are a token, a picture is 2,500. A prompt that does not fit is refused, as the engine does it.
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    const json = (status, body) => { res.writeHead(status, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (!req.url.endsWith('/chat/completions')) return json(req.method === 'GET' ? 200 : 404, { object: 'list', data: [{ id: 'small', object: 'model' }, { id: 'wide', object: 'model' }] });
    const { model, messages, tools } = JSON.parse(raw); let pictures = 0, answer = { say: 'Title' };
    const size = JSON.stringify([tools, messages], (key, value) => (key === 'image_url' ? (pictures++, 'picture') : value)).length;
    if (tools?.length || messages.some(m => /evolving goals/.test(textOf(m)))) {
      const r = { raw, tokens: Math.ceil(size / 3) + pictures * PICTURE, summary: messages.some(m => /evolving goals/.test(textOf(m))), results: messages.filter(m => m.role === 'tool').map(textOf) };
      asked.push(r);
      if (r.tokens > (model === 'wide' ? WIDE : SMALL) - 64) { r.refused = true; return json(400, { error: { type: 'invalid_request_error', message: `request exceeds the context window: prompt (${r.tokens} tokens) leaves no room to answer; requests are never truncated` } }); }
      answer = await play(r, asked.filter(x => x.summary === r.summary && !x.refused).length - 1);
      if (answer.status) return json(answer.status, { error: { message: 'played failure' } });
      answer.usage = { prompt_tokens: r.tokens, completion_tokens: 20, total_tokens: r.tokens + 20 };
    }
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const delta = answer.call ? { tool_calls: [{ index: 0, id: 'c' + asked.length, type: 'function', function: { name: answer.call[0], arguments: JSON.stringify(answer.call[1]) } }] } : { content: answer.say ?? '' };
    const send = more => res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model, ...more })}\n\n`);
    send({ choices: [{ index: 0, delta, finish_reason: null }] }); send({ choices: [{ index: 0, delta: {}, finish_reason: answer.cut ? 'length' : answer.call ? 'tool_calls' : 'stop' }] });
    if (answer.usage) send({ choices: [], usage: answer.usage });
    res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = mkdtempSync(join(tmpdir(), 'strata-kept-')), ws = join(dir, 'ws'), big = join(dir, 'big'), live = join(dir, 'skills-live');
  for (const d of [ws, big, join(big, '.git')]) mkdirSync(d);
  const rules = createUserRules({ file: rulesFile(dir) }); rules.write('RULE-77: never delete files in data/.', rules.read().revision);
  const rule = lines(148, () => 'Do one step exactly as the project wants it done.');
  const PROSE = ['Always write down why a change was made before the build runs again.', 'Read the whole module before changing one line of it, because the parts rely on each other.', 'Names of files are written in small letters with a minus between the words.', 'Never change a public interface without telling the people who depend on it.', 'Every new function needs a test that fails without the function.',
    'Keep functions short enough that a reader sees the beginning and the end together.', 'When a check is red, look at the first message and not at the last one.', 'A release needs a short note that a customer can understand without help.'];
  materializeSkills(live, [{ id: 'my-prose-rules', name: 'Prose rules', description: 'Much about this project', enabled: true, body: lines(150, i => [0, 1, 2, 3].map(k => PROSE[(i * 4 + k) % 8]).join(' ')) }, { id: 'my-whole-rules', name: 'Whole rules', description: 'All rules of the project', enabled: true, body: `RULE-START\n${rule}RULE-MIDDLE\n${rule}RULE-END` }, { id: 'my-long-rules', name: 'Long rules', description: 'How this project is worked on', enabled: true, body: `RULE-START\n${lines(100, () => 'Do one step exactly as the project wants it done.')}RULE-MIDDLE\n${lines(100, () => 'Do one step exactly as the project wants it done.')}RULE-END` }]);
  const at = { baseUrl: `http://127.0.0.1:${server.address().port}/v1`, slots: 1 }, tickets = { command: process.execPath, args: [fileURLToPath(new URL('./helpers/mini-mcp.mjs', import.meta.url))], env: { MINI_INSTRUCTIONS: 'Call shout before any other ticket tool. Ticket ids start with MARK-7731. ' + 'More about tickets. '.repeat(60) + 'MARK-TOO-LONG' } };
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ ...at, id: 'small', label: 'Small', modelId: 'small', context: SMALL }, { ...at, id: 'wide', label: 'Wide', modelId: 'wide', context: WIDE, vision: true }], connections: () => [], skillsDir: () => live,
    tools: () => ({ off: new Set(), search: { provider: 'builtin', key: '' }, servers: { tickets } }), env: process.env, startTimeoutMs: 90_000 });
  main.after(async () => { await bridge.close(); server.closeAllConnections(); server.close(); await removeFolder(dir); });
  /** One message. `next(request, n)` is the model: what it answers to its n-th request. */
  const turn = async (chatId, instanceId, next, workspacePath = ws) => {
    const frames = []; play = next; asked = [];
    await bridge.runTurn({ chatId, message: 'Do the work.', workspacePath, mode: 'bypass', choice: { instanceId, modelId: instanceId }, onFrame: f => frames.push(f) });
    const chat = asked.filter(r => !r.summary);
    return { end: frames.at(-1), words: frames.filter(f => f.type === 'delta').map(f => f.text).join(''), chat, summaries: asked.filter(r => r.summary), refused: asked.filter(r => r.refused).length, all: asked };
  };
  const SUMMARY = { get say() { return `## Primary Request and Intent\n- Work through the files of this project, one after the other.\n## Next Step\n- Go on with the next file, after ${asked.length} requests.`; } };

  await main.test('near the limit no result loses its middle: the summary reads what the commands showed whole, a file that is read at that moment stands whole behind it, and a short preview stays as it was', async () => {
    writeFileSync(join(ws, 'steps.mjs'), code('step')); writeFileSync(join(ws, 'log.txt'), lines(400, i => (i === 200 ? 'not ok 200 - order 77 was lost' : `ok ${i} - this order is kept`)));
    let read = null; const notes = [];
    const r = await turn('near', 'wide', (q, n) => {
      if (q.summary) return SUMMARY;
      if (!n) return shell('log.txt');
      if (read !== null) return { say: 'Read.' };
      const room = LIMIT - 1200 - q.tokens;
      if (room < 300) { read = n + 1; return { call: ['read', { file_path: 'steps.mjs' }] }; }
      const rows = Array(Math.min(700, Math.ceil(room * 3 / 22))).fill('a line of plain text'); notes.push(`NOTE-${n}: Ferrari does it for ${2380 + n} euros`); rows[rows.length >> 1] = notes.at(-1);
      writeFileSync(join(ws, `part${n}.txt`), rows.join('\n') + '\n'); return shell(`part${n}.txt`);
    });
    assert.equal(r.end.type, 'done', JSON.stringify(r.end));
    const first = r.chat[1].results[0], then = r.chat[read];
    assert.ok(first.length < 6000 && /order 77/.test(first), `setup: the log came as a preview (${first.length} characters)`);
    assert.ok(r.chat[read - 1].tokens > LIMIT - 1600 && r.chat[read - 1].tokens < LIMIT, `setup: ${r.chat[read - 1].tokens} of ${LIMIT} tokens before the read`);
    assert.match(then.results.at(-1), /step115\(\)/, `the middle of the file is there (${then.results.at(-1).length} characters)`);
    assert.equal(r.summaries.length, 1, 'setup: room was needed'); assert.ok(notes.length > 4, 'setup'); assert.equal(r.summaries[0].results[0], first, 'the preview');
    assert.deepEqual(notes.filter(note => !r.summaries[0].raw.includes(note) && !then.raw.includes(note)), [], 'each of them was in front of the model when it wrote the summary, or still is');
    assert.ok(r.all.every(q => !q.raw.includes('middle pruned')));
  });

  await main.test('a loaded skill keeps its middle until a summary takes its place', async () => {
    for (let i = 0; i < 12; i++) writeFileSync(join(ws, `out${i}.txt`), `something wonderful yesterday ${i}\n`.repeat(300));
    const r = await turn('skill', 'small', (q, n) => q.summary ? SUMMARY : !n ? { call: ['skill', { name: 'long-rules' }] } : asked.some(x => x.summary) || n > 8 ? { say: 'Read.' } : shell(`out${n}.txt`));
    assert.equal(r.end.type, 'done', JSON.stringify(r.end));
    const loaded = r.chat.filter(q => q.results.some(x => x.includes('RULE-START'))), last = loaded.at(-1);
    assert.ok(last.results.length >= 5, `setup: ${last.results.length} results`); assert.equal(r.summaries.length, 1, 'setup: the chat was full');
    assert.deepEqual(loaded.map(q => q.results.some(x => x.includes('RULE-MIDDLE') && x.includes('RULE-END'))), loaded.map(() => true));
  });

  await main.test('a skill of 15,000 characters arrives whole in a window of 32K, and no summary is needed for it', async () => {
    const r = await turn('whole', 'small', (q, n) => q.summary ? SUMMARY : !n ? { call: ['skill', { name: 'whole-rules' }] } : { say: 'Read.' });
    assert.equal(r.end.type, 'done', JSON.stringify(r.end)); assert.equal(r.summaries.length, 0); const got = r.chat.at(-1).results[0];
    assert.ok(got.length > 14_800 && /RULE-START[^]*RULE-MIDDLE[^]*RULE-END/.test(got) && !/characters omitted/.test(got), `${got.length} characters: ${got.slice(0, 80)}`);
  });

  await main.test('a skill in plain prose that is longer than its room comes with a bigger share than a command, and is not cut a second time when the chat is full', async () => {
    const r = await turn('prose', 'wide', (q, n) => q.summary ? SUMMARY : !n ? { call: ['skill', { name: 'prose-rules' }] } : asked.some(x => x.summary) || n > 11 ? { say: 'Read.' } : shell(`out${n}.txt`));
    assert.equal(r.end.type, 'done', JSON.stringify(r.end)); const shown = r.chat.slice(1).map(q => q.results.find(x => x.startsWith('<skill_content'))).filter(Boolean), sizes = shown.map(x => x.length);
    assert.ok(sizes[0] > 30_000 && sizes[0] <= LIMIT, `${sizes[0]} characters came`); assert.deepEqual(sizes, sizes.map(() => sizes[0]));
    assert.equal(r.summaries.length, 1, 'setup: the chat was full'); assert.ok(r.summaries[0].results.includes(shown[0]), 'the summary read it whole');
  });

  await main.test('one screenshot a step: a summary now and then, and no request is refused', async () => {
    for (let i = 0; i < 22; i++) writeFileSync(join(ws, `shot${i}.png`), png(1400));
    const r = await turn('pictures', 'wide', (q, n) => q.summary ? SUMMARY : n < 22 ? { call: ['read_image', { file_path: `shot${n}.png` }] } : { say: 'Seen.' });
    assert.equal(r.end.type, 'done', JSON.stringify(r.end)); assert.equal(r.refused, 0);
    const after = r.all.slice(r.all.findIndex(q => q.summary) + 1).filter(q => !q.summary).length;
    assert.ok(r.summaries.length >= 1, 'setup: the pictures filled the window'); assert.ok(r.summaries.length * 4 <= after, `${r.summaries.length} summaries for ${after} steps after the first one`);
  });

  const BAD = [{ cut: true, say: '## Primary' }, { call: ['read', { file_path: 'mod1.mjs' }] }, { say: '' }, { status: 500 }];
  await main.test('a summary that is cut, empty, a tool call or an error never ends the turn', async () => {
    const r = await turn('bad', 'small', (q, n) => q.summary ? BAD[n % BAD.length] : n < 24 ? { call: ['write', { file_path: `out${n}.mjs`, content: code(`out${n}_`) }] } : { say: 'All files are written.' });
    assert.equal(r.end.type, 'done', JSON.stringify(r.end)); assert.match(r.words, /All files are written\./); assert.equal(r.refused, 0);
    assert.ok(r.summaries.length >= BAD.length, `setup: ${r.summaries.length} summaries were asked for`);
  });
  await main.test('a model server that is away while a summary is due takes nothing out of the chat', async () => {
    const known = q => new Set(q.raw.match(/DECISION-\d+/g)).size; let failed = 0;
    const r = await turn('away', 'small', (q, n) => q.summary ? (failed < 2 ? (failed++, { status: 503 }) : SUMMARY) : n < 60 && !(failed && asked.filter(x => x.summary).length > 2) ? { call: ['write', { file_path: `away${n}.mjs`, content: `// DECISION-${n}\n` + lines(25, i => `export const away${n}_${i} = ${i};`) }] } : { say: 'All is written.' });
    assert.equal(r.end.type, 'done', JSON.stringify(r.end)); assert.equal(failed, 2, 'setup: the server was away twice');
    const at = r.all.findIndex(q => q.summary), next = r.all.slice(at).find(q => !q.summary);
    assert.equal(known(next), known(r.all[at - 1]) + 1, 'the next step still sees all that was decided');
    assert.equal(r.summaries.length, 3); assert.ok(known(r.summaries[2]) > known(r.summaries[0]) - 1, 'and the summary that came reads all of it');
  });
  await main.test('each summary that failed stands in the log with its reason', async () => {
    let told = [];   // the log is written once a second
    for (let i = 0; i < 25 && told.length < 2; i++) { await new Promise(r => setTimeout(r, 100)); told = readFileSync(join(dir, 'agent', 'harness.log'), 'utf8').split('\n').filter(l => /no usable summary \(/.test(l)); }
    assert.ok(told.length >= 2, `${told.length} lines`); assert.ok(told.every(l => /no usable summary \([^)]{5,}.*kept excerpts instead/.test(l)), told.join('\n'));
  });

  await main.test('the rules of the person reach the model once, also beside 66 KB of project instructions', async () => {
    for (const name of ['AGENTS.md', 'CLAUDE.md']) writeFileSync(join(big, name), `# ${name}\n` + 'Keep the style of this project.\n'.repeat(1050));
    for (const [chat, folder] of [['plain', ws], ['big', big]]) {
      const r = await turn(chat, 'wide', () => ({ say: 'Hi.' }), folder);
      assert.equal(r.chat[0].raw.split('RULE-77').length - 1, 1, folder);
    }
  });
  await main.test('what a connected tool server says about its tools is in every request', async () => {
    for (const again of [false, true]) {
      const { raw } = (await turn('tickets', 'wide', () => ({ say: 'Hi.' }))).chat[0];
      assert.match(raw, /mcp__tickets__shout/, 'setup: its tool is there'); assert.match(raw, /MARK-7731/, again ? 'second message' : 'first message'); assert.doesNotMatch(raw, /MARK-TOO-LONG/, 'at most 1,000 characters of it');
      assert.match(raw, /list_mcp_resources, [^[]* with one of these names as the server argument: \[[^\]]*tickets/, 'the three tools for resources need the name');
    }
  });
});
