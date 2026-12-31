// Steps that a model made for nothing: an edit of a text it had seen with a command was refused, a skipped question read as an error,
// a read_batch that was a little too big gave nothing at all. The Harness is real, the model is played.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { played, shell, skip } from './helpers/played-model.mjs';
import * as recovery from '../server/agent/plugins/strata-edit-recovery.mjs';
import * as questions from '../server/agent/plugins/strata-questions.mjs';

const live = { skip, timeout: 90_000 };
const states = r => r.cards.map(c => `${c.name} ${c.state}`);
const cat = f => [shell, { command: shell === 'pwsh' ? `Get-Content ${f}` : `cat ${f}`, description: 'Show the file' }];

test('an edit of a text that a command has shown goes through without a read, and the next edit too', live, async t => {
  const m = await played(t), file = join(m.ws, 'a.js'); writeFileSync(file, 'const one = 1;\r\nconst two = 2;\r\nconst six = 6;\r\n');
  const r = await m.turn([{ calls: [cat('a.js')] }, { calls: [['edit', { file_path: 'a.js', old_string: 'const one = 1;\nconst two = 2;', new_string: 'const one = 11;\nconst two = 22;' }]] },
    { calls: [['edit', { file_path: 'a.js', old_string: 'const six = 6;', new_string: 'const six = 66;' }]] }]);
  assert.deepEqual(states(r), [`${shell} done`, 'edit done', 'edit done']);
  assert.equal(readFileSync(file, 'utf8'), 'const one = 11;\r\nconst two = 22;\r\nconst six = 66;\r\n');
  assert.equal(r.sent.length, 4, 'no request for nothing');
  assert.doesNotMatch(r.results[1], /had changed/, 'a file that was never read has not changed since a read');
});

test('a text that is not there, stands there twice or is almost nothing proves nothing', live, async t => {
  const m = await played(t), file = join(m.ws, 'a.js'), text = 'let a = 0;\n}\n\n\n  \nlet b = 0;\nlet a = 0;\n'; writeFileSync(file, text);
  for (const [i, old_string] of ['let c = 0;', 'let a = 0;', '}', '}\n', '\n\n  \n'].entries()) {
    const r = await m.turn([{ calls: [['edit', { file_path: 'a.js', old_string, new_string: 'x' }]] }], { chatId: 'chat' + i });
    assert.deepEqual(states(r), ['edit error'], JSON.stringify(old_string)); assert.equal(readFileSync(file, 'utf8'), text);
  }
  const all = await m.turn([{ calls: [['edit', { file_path: 'a.js', old_string: 'let a = 0;', new_string: 'let a = 5;', replace_all: true }]] }], { chatId: 'all' });
  assert.deepEqual(states(all), ['edit done']); assert.equal(readFileSync(file, 'utf8').split('let a = 5;').length, 3);
});

test('a file that changed since it was read: the edit goes through and the model reads that the file had changed', live, async t => {
  const m = await played(t), file = join(m.ws, 'a.txt'); writeFileSync(file, 'alpha line\nbeta line\n');
  const r = await m.turn([{ calls: [['read', { file_path: 'a.txt' }]] }, () => { writeFileSync(file, 'alpha line\nbeta line\nadded by somebody\n'); return { calls: [['edit', { file_path: 'a.txt', old_string: 'beta line', new_string: 'gamma line' }]] }; },
    { calls: [['edit', { file_path: 'a.txt', old_string: 'alpha line', new_string: 'delta line' }]] }]);
  assert.deepEqual(states(r), ['read done', 'edit done', 'edit done']);
  assert.equal(readFileSync(file, 'utf8'), 'delta line\ngamma line\nadded by somebody\n', 'the other change stays');
  assert.match(r.results[1], /The file had changed since you last read it\. Only this text was replaced\./); assert.doesNotMatch(r.results[2], /had changed/, 'said once');
});

test('write over a file that was not read stays refused', live, async t => {
  const m = await played(t), file = join(m.ws, 'a.txt'); writeFileSync(file, 'precious\n');
  const r = await m.turn([{ calls: [cat('a.txt')] }, { calls: [['write', { file_path: 'a.txt', content: 'precious\nand more\n' }]] }]);
  assert.deepEqual(states(r), [`${shell} done`, 'write error']); assert.equal(readFileSync(file, 'utf8'), 'precious\n');
  // The app takes an argument that a tool does not know out of the call; the rule itself holds for edit alone too.
  let intent; recovery.apply({ on: (name, f) => { if (name === 'fs/edit-intent') intent = f; }, fs: { stat: async () => ({ version: 'v1' }), processPath: at => at } });
  const ask = name => intent(file, { name, arguments: { file_path: 'a.txt', old_string: 'precious' } }, async () => { throw Object.assign(Error('not read'), { code: 'FS_NOT_OBSERVED' }); });
  assert.deepEqual(await ask('edit'), { version: 'v1' }); await assert.rejects(ask('write'), /not read/, 'an old_string beside a write proves nothing');
});

test('after an edit that missed, one whose text stands in the file needs no read', live, async t => {
  const m = await played(t), file = join(m.ws, 'a.txt'); writeFileSync(file, 'first words\nsecond words\n');
  const r = await m.turn([{ calls: [['read', { file_path: 'a.txt' }]] }, { calls: [['edit', { file_path: 'a.txt', old_string: 'third words', new_string: 'x' }]] }, { calls: [['edit', { file_path: 'a.txt', old_string: 'second words', new_string: 'new words' }]] }]);
  assert.deepEqual(states(r), ['read done', 'edit error', 'edit done']); assert.equal(readFileSync(file, 'utf8'), 'first words\nnew words\n');
});

// Linux and macOS: some password programs give .env as a named pipe. Who reads one waits for ever, and the Harness with all its chats waits too.
test('an edit or a write of a named pipe is refused at once, also when a file became one after it was read', { skip: skip || (process.platform === 'win32' && 'no named pipes in folders'), timeout: 90_000 }, async t => {
  const m = await played(t), file = join(m.ws, 'a.txt'), pipe = at => { rmSync(at, { force: true }); execFileSync('mkfifo', [at]); }; pipe(join(m.ws, '.env')); writeFileSync(file, 'PORT=80\nHOST=here\n');
  const edit = file_path => ({ calls: [['edit', { file_path, old_string: 'PORT=80', new_string: 'PORT=81' }]] });
  const r = await m.turn([edit('.env'), { calls: [['read', { file_path: 'a.txt' }]] }, () => { pipe(file); return edit('a.txt'); }, { calls: [['write', { file_path: 'a.txt', content: 'PORT=81\n' }]] }]);
  assert.deepEqual(states(r), ['edit error', 'read done', 'edit error', 'write error']);
  const manual = await m.turn([edit('.env')], { mode: 'manual', answer: 'approve', chatId: 'manual' }); assert.equal(manual.asked, 0); assert.deepEqual(states(manual), ['edit error']);
});

test('Manual: such an edit asks as before; one that cannot run asks nobody', live, async t => {
  const m = await played(t), file = join(m.ws, 'a.txt'); writeFileSync(join(m.ws, 'twice.txt'), 'one word\none word\n'); writeFileSync(file, 'one word\n');
  const two = await m.turn([{ calls: [['edit', { file_path: 'twice.txt', old_string: 'one word', new_string: 'x' }]] }], { mode: 'manual', answer: 'approve', chatId: 'two' });
  assert.equal(two.asked, 0, 'two places without replace_all'); assert.deepEqual(states(two), ['edit error']);
  const edit = (old_string, new_string) => ({ calls: [['edit', { file_path: 'a.txt', old_string, new_string }]] });
  const no = await m.turn([edit('one word', 'two words')], { mode: 'manual', answer: 'deny', chatId: 'no' });
  assert.equal(no.asked, 1); assert.equal(readFileSync(file, 'utf8'), 'one word\n');
  const blind = await m.turn([edit('three words', 'x')], { mode: 'manual', answer: 'approve', chatId: 'blind' });
  assert.equal(blind.asked, 0); assert.deepEqual(states(blind), ['edit error']);
  const yes = await m.turn([edit('one word', 'two words')], { mode: 'manual', answer: 'approve', chatId: 'yes' });
  assert.equal(yes.asked, 1); assert.equal(readFileSync(file, 'utf8'), 'two words\n');
});

test('a skipped question: the model reads that the person skipped it, and no error', live, async t => {
  const m = await played(t), ask = { calls: [['ask_user_question', { questions: ['q1', 'q2'].map(id => ({ id, question: 'Which colour?', options: [{ label: 'Red' }, { label: 'Blue' }] })) }]] };
  const r = await m.turn([ask], { onFrame: f => { if (f.type === 'agent-question') void m.bridge.answerQuestion({ chatId: 'chat', callId: f.callId, skip: true }); } });
  assert.deepEqual(states(r), ['ask_user_question done']);
  assert.equal(r.results[0].split('The person skipped this question. Decide yourself what is safe, or leave it out and say so.').length, 3, 'for each question');
  assert.doesNotMatch(r.results[0], /error|answerer/i);
});

test('a question that nobody can answer says so, and does not say that it was skipped', async () => {
  for (const [phase, wants] of [[undefined, /^Nobody can answer questions here now\. Choose/], ['active', /^Nobody can answer during these steps/]]) {
    let run; const agent = { session: { header: {} } };
    questions.apply({ on: (name, f) => { if (name === 'tools/execute') run ??= f; }, agents: { get: () => agent }, get: () => ({ get: () => (phase ? { phase } : null) }), tools: { get: () => null } });
    const out = await run({ name: 'ask_user_question', agent, arguments: { questions: [{ id: 'q' }] }, signal: new AbortController().signal }, async () => { throw Error('no user-questions answerer'); });
    assert.equal(out.isError, false); assert.match(out.value.answers[0].custom, wants); assert.doesNotMatch(out.value.answers[0].custom, /skipped/);
    await assert.rejects(run({ name: 'ask_user_question', agent, arguments: {}, signal: new AbortController().signal }, async () => { throw Error('another fault'); }), /another fault/);
  }
});

test('a question waits a limited time only in a goal', async () => {
  for (const [phase, wants] of [[undefined, 'Red'], ['active', /^Nobody answered in time, so the goal goes on/]]) {
    let run; const agent = { session: { header: {} } };
    questions.apply({ on: (name, f) => { if (name === 'tools/execute') run ??= f; }, agents: { get: () => agent }, get: () => ({ get: () => (phase ? { phase } : null) }), tools: { get: () => null } }, { goalWaitMs: 20 });
    const exec = { name: 'ask_user_question', agent, arguments: { questions: [{ id: 'q' }] }, signal: new AbortController().signal };
    const out = await run(exec, () => new Promise((done, fail) => { const late = setTimeout(() => done({ isError: false, value: { answers: [{ id: 'q', custom: 'Red' }] } }), 400); exec.signal.addEventListener('abort', () => { clearTimeout(late); fail(exec.signal.reason); }); }));
    if (phase) assert.match(out.value.answers[0].custom, wants); else assert.equal(out.value.answers[0].custom, wants);
  }
});

test('the call of another tool looks up no owner and no goal', async () => {
  let run; const looked = [], agent = { session: { header: { origin: 'subagent', parentSession: 'p' } } };
  questions.apply({ on: (name, f) => { if (name === 'tools/execute') run ??= f; }, agents: { get: id => { looked.push(id); } }, get: name => { looked.push(name); }, tools: { get: () => null } });
  assert.equal(await run({ name: 'read', agent, arguments: {} }, async () => 'as before'), 'as before'); assert.deepEqual(looked, []);
});

test('a read_batch that is too big gives what fits, and its last line says what is missing', live, async t => {
  const m = await played(t); writeFileSync(join(m.ws, 'long.txt'), Array.from({ length: 300 }, (_, i) => `row ${i + 1};`).join('\n')); writeFileSync(join(m.ws, 'short.txt'), 'only line\n');
  const batch = async (ranges, more) => { const r = await m.turn([{ calls: [['read_batch', { ranges, ...more }]] }], { chatId: 'b' + Math.random() }); return { state: states(r)[0], text: r.results[0], card: r.cards[0].result }; }, last = r => r.text.trim().split('\n').at(-1);
  const big = await batch([{ file_path: 'long.txt', offset: 1, limit: 250 }, { file_path: 'short.txt', limit: 500 }]);
  assert.equal(big.state, 'read_batch done'); assert.match(big.text, /row 100;/); assert.doesNotMatch(big.text, /row 101;/); assert.match(big.text, /only line/);
  assert.match(big.text.trim().split('\n').at(-1), /^Not in this result .*: long\.txt from line 101\. Use read with offset and limit for the rest\.$/);
  const five = await batch([1, 11, 21, 31, 41].map(offset => ({ file_path: 'long.txt', offset, limit: 2 })));
  assert.match(five.text, /row 32;/); assert.doesNotMatch(five.text, /row 41;/); assert.match(five.text, /long\.txt from line 41\. Use read/);
  const one = await batch([{ file_path: 'long.txt', offset: '5', limit: '3' }]);
  assert.equal(one.state, 'read_batch done'); assert.match(one.text, /row 7;/); assert.doesNotMatch(one.text, /row 8;|Not in this result/); assert.equal(JSON.parse(one.text).length, 1);
  const fits = await batch([{ file_path: 'long.txt', limit: 3 }, { file_path: 'short.txt', limit: 3 }]);
  assert.equal(JSON.parse(fits.text).length, 2, 'a call that fits is as before');
  assert.match(five.card, /^\[1\] /, 'the card shows the rows, not the raw text');
  // Usual code: 100 lines are more than the 3,000 characters that a row holds.
  writeFileSync(join(m.ws, 'code.txt'), Array.from({ length: 300 }, (_, i) => `row ${i + 1}; ${'x'.repeat(60)}`).join('\n'));
  const code = await batch([{ file_path: 'code.txt', offset: 11, limit: 250 }, { file_path: 'none.txt', limit: 250 }]), row = JSON.parse(code.text.trim().split('\n')[0])[0];
  assert.ok(row.nextOffset > 11 && row.nextOffset < 100); assert.doesNotMatch(row.text, new RegExp(`row ${row.nextOffset};`));
  assert.match(last(code), new RegExp(`: code\\.txt from line ${row.nextOffset}\\. Use read`), 'the first line that is missing, and nothing about a file that says itself that it is not there');
  // The longest line that read gives still fits into a row, so the first line that is missing is always known.
  writeFileSync(join(m.ws, 'wide.txt'), Array.from({ length: 120 }, () => 'x'.repeat(5000)).join('\n'));
  const wide = await batch([{ file_path: 'wide.txt', offset: 7, limit: 101 }, { file_path: 'short.txt' }]); assert.equal(JSON.parse(wide.text.trim().split('\n')[0])[0].nextOffset, 8); assert.match(last(wide), /: wide\.txt from line 8\. Use read/);
  const odd = await batch([{ file_path: 'long.txt', start_line: 200, end_line: 240 }, { offset: 3 }, ...[1, 2, 3, 4].map(offset => ({ file_path: offset === 2 ? 'none.txt' : 'long.txt', offset, limit: 1 }))]);
  assert.match(last(odd), /: what start_line and end_line of long\.txt asked for \(a range has only offset and limit\); a range that could not be read: \{"offset":3\}; long\.txt from line 4\. Use read/);
  assert.equal(odd.state, 'read_batch error', 'the card says that one file was not read'); assert.match(odd.card, /\[3\] Error: cannot read/);
  for (const none of [[], [{ offset: 1, limit: 5 }]]) assert.equal((await batch(none)).state, 'read_batch error', 'without a usable range');
});
