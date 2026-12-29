// The sentences that the model reads: one order at a time, true for this chat, and nothing that only a person could do.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { played, shell, skip } from './helpers/played-model.mjs';
import { cutNotice, cutNudge } from '../server/agent/reply-cut.mjs';
import { isViewStep } from '../server/agent/plan.mjs';
import { HELPER_WORDS } from '../server/agent/preset.mjs';
import { createAgentTaskRunner } from '../server/agent/task-run.mjs';
import { inOurWords } from '../server/agent/plugins/strata-context.mjs';
import { PLAN_ONLY, planDecision } from '../server/agent/plugins/strata-gate.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

const text = t => ({ type: 'text', text: t }), user = (kind, ...parts) => ({ role: 'user', source: { kind }, content: parts.map(p => (typeof p === 'string' ? text(p) : p)) });
const read = message => message.content.map(b => b.text ?? '').join('');   // as the Harness joins them
const textOf = m => (typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join(''));
const ours = (...messages) => inOurWords({ messages }).messages;

test('two parts of a message never run into each other, and a part that ends with a space keeps its place', () => {
  const [task, sent, settled, picture] = ours(user('x', 'Find every place that calls the function open', 'Your parent agent id is "a".'), user('agent-message', 'Agent a sent a message: ', 'go on'),
    user('subagent-settled', 'It finished.', 'Its closing message:', '', 'The file has 3 lines.'), user('user', 'Look', { type: 'image' }, 'here'));
  assert.equal(read(task), 'Find every place that calls the function open\n\nYour parent agent id is "a".');
  assert.equal(read(sent), 'Agent a sent a message: go on');
  assert.equal(read(settled), 'It finished.\n\nIts closing message:\n\nThe file has 3 lines.');
  assert.equal(read(picture), 'Lookhere', 'the picture stands between them');
  const plain = { messages: [user('user', 'Hello'), { role: 'assistant', content: [text('a'), text('b')] }, { role: 'tool', content: [text('one'), text('two')] }] };
  assert.equal(inOurWords(plain), plain, 'nothing to say otherwise');
});

test('the clock does not ask for a zone that it names, and the mode a chat begins with is no change by the person', () => {
  const clock = user('time-context', 'Time sampled while preparing turn 1, step 1: 2026-12-25T15:21:58+01:00[Europe/Budapest]\nBrowser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times.\nElapsed: unavailable.');
  const policy = user('user-approval', 'The approval policy changed from "ask" to "never" (changed by the user).'), answer = { role: 'assistant', content: [text('ok')] };
  const said = ours(policy, user('user', 'Hello'), clock, answer, policy);
  assert.deepEqual(said.map(read), ['Hello', 'Time sampled while preparing turn 1, step 1: 2026-12-25T15:21:58+01:00[Europe/Budapest]\nElapsed: unavailable.', 'ok', read(policy)]);
  assert.equal(ours(user('compact-checkpoint', 'Summary'), policy).length, 2, 'a change behind a summary is one');
});

test('a refusal says that nothing ran and what the model can do itself', () => {
  const failed = t => read(ours({ role: 'tool', isError: true, content: [text(t)] })[0]);
  assert.equal(failed('Error: tool "write" requires approval, but no approval channel is available'), 'Error: Nobody is here to allow this, so nothing ran. Do not do it in another way: that needs the same yes. Do the rest of the task, and say in your answer what was not done.');
  const box = failed('Error: sandbox mode "workspace-write" is requested but no sandbox backend is usable on this host; refusing to run the command unconfined. Install bubblewrap (Linux) — otherwise switch the consumer to danger-full-access. Runner failure: x');
  assert.match(box, /^Error: Commands cannot run here.*Nothing ran\. Work with the file tools/); assert.doesNotMatch(box, /danger-full-access|Install/);
  for (const [said, want] of [['Error: ReplaceFileW EIO (Win32 32): C:\\w\\held.js', /^Error: Nothing was changed, because another program holds this file open\..*: C:\\w\\held\.js$/], ["Error: EBUSY: resource busy or locked, open 'C:\\w\\held.js'", /another program holds this file open\..* 'C:\\w\\held\.js'$/], ['Error: ReplaceFileW EACCES (Win32 5): C:\\w\\ro.js', /write-protected/],
    ["Error: EINVAL: invalid argument, mkdir 'C:\\w\\docs\new\\.table.md.1.a-b.tmpdir'", /^Error: Nothing was written, because Windows does not allow such a name: .* doubled back slash\.$/], ['Error: spawn ENAMETOOLONG', /^Error: Nothing was run, because the command is too long.* with write/], ['Error: approval for tool "write" was cancelled', /^Error: The person said yes, but .* had changed .*so nothing ran\. Read it again/]]) assert.match(failed(said), want);
  const output = { role: 'tool', content: [text('sandbox mode "x" is requested but no sandbox backend is usable')] };
  assert.equal(ours(output)[0], output, 'the text of a file or a command stays as it is');
  assert.ok(planDecision({ name: 'mcp__shop__buy' }).reason.endsWith(PLAN_ONLY)); assert.match(planDecision({ name: 'mcp__shop__buy' }).reason, /did not run/);
});

test('a write that was cut is made again in parts, without a look at a disk that it did not touch', () => {
  const nudge = (name, target = '/w/a.html') => cutNudge({ calls: [{ name, target, bytes: 50_000 }] });
  assert.match(nudge('write'), /did not run and nothing was changed by it\. Write it again in smaller parts of about 150 lines: the first part with write, then add each further part at the end with edit\./);
  assert.match(nudge('write'), /If an earlier call already wrote a part of this file, read its end/); assert.match(nudge('edit'), /several smaller edits/);
  assert.match(nudge('pwsh', ''), /while you were writing a command in one tool call.*into a file with write/); assert.match(cutNotice({ calls: [{ name: 'bash', bytes: 90 }] }).text, /while writing a command \(0\.1 KB\)/);
  for (const name of ['write', 'edit', 'bash']) assert.doesNotMatch(nudge(name), /First look|list the folder|appends/, name);
});

test('a window in the code is nothing to look at on the screen', () => {
  for (const step of ['Check the sliding window in rate-limit.js', 'Check the window function in the SQL query', 'Verify the window size of 60 seconds', 'Verify the time window of the login limit', 'Check window.location in app.js', 'Open src/window.js and fix the handler', 'Check the 60-second window of the limiter', 'Verify the context window of the model', 'Check the tests on Windows', 'Verify the window size of 800 requests']) assert.equal(isViewStep(step), false, step);
  for (const step of ['Check that the app window shows the list', 'Open the page in a new window', 'Look at the page in the browser', 'Launch the app and check it on screen',
    'Check that the game window opens', 'Launch main.py and confirm the window appears', 'Open the main window and check the layout', 'Verify that the main window shows the toolbar', 'Run the game and check its window.', 'Check that the settings window can be closed',
    'Verify that the window size is 800x600', 'Check the window size: 1280 × 720', 'Check that this window opens', 'Confirm the same window is used again']) assert.equal(isViewStep(step), true, step);
});

test('the real Harness: a helper reads its task alone, a goal goes on with what is missing, and a task by itself hears that nobody is there', { skip, timeout: 120_000 }, async t => {
  const r = await played(t), started = b => b.messages.some(m => m.role === 'tool'), TASK = 'Find every place that calls the function open';
  const step = b => (!b.messages.some(m => /Use a helper/.test(textOf(m))) ? { text: 'It is called in a.txt.' } : started(b) ? { text: 'I wait.' } : { calls: [['subagent', { description: 'Look', prompt: TASK }]] });
  await r.turn(Array(9).fill(step), { message: 'Use a helper.' });
  const task = r.requests.flatMap(b => b.messages).find(m => m.role === 'user' && textOf(m).startsWith(TASK));
  assert.match(textOf(task), /function open\n\nYour parent agent id is/);
  assert.ok(!r.requests.some(b => /Browser time zone|The approval policy changed|model-visible message: unavailable/.test(JSON.stringify(b.messages))));

  const done = b => { const [, id, revision] = /goal_id (\S+?), revision (\d+)/.exec(b.messages.map(textOf).join('\n')); return { calls: [['update_goal', { goal_id: id, revision: Number(revision), action: 'complete' }]] }; };
  const goal = await r.turn([{ calls: [['write', { file_path: 'b.txt', content: 'b\n' }]] }, done, { text: 'It is there.' }], { chatId: 'goal', line: 'Make b.txt with the letter b.' });
  const round = textOf(goal.sent[0].messages.find(m => /^<goal_round>/.test(textOf(m))));
  assert.match(round, /Objective: "Make b\.txt with the letter b\."/); assert.match(round, /Go on with the next part that is still missing.*When every part is done and was checked after its last change, call update_goal/); assert.match(round, /revision 1\. No get_goal call is needed\./);
  assert.doesNotMatch(round, /inspect them instead|read the current goal/);

  const alone = await r.turn([{ calls: [['write', { file_path: 'c.txt', content: 'c\n' }]] }, { calls: [['ask_user_question', { questions: [{ id: 'q', question: 'Which one?', options: [{ label: 'A' }, { label: 'B' }] }] }]] }, { text: 'c.txt is not written.' }],
    { run: () => createAgentTaskRunner({ agent: r.bridge, choice: () => ({ instanceId: 'i' }), workspace: r.ws })({ id: 'one', prompt: 'Write c.txt.', mode: 'manual' }).then(report => { r.report = report; }) });
  assert.match(alone.results[0], /Nobody is here to allow this, so nothing ran\. Do not do it in another way/); assert.match(alone.results[1], /Nobody can answer questions here now\. Choose the most sensible option/);
  assert.match(r.report.attention, /needed a yes, which nobody could give/);
});

test('the real Harness: a goal that was paused hears after Resume what the person changed, and a round that was cut hears it in the next', { skip, timeout: 90_000 }, async t => {
  const r = await played(t), file = join(r.ws, 'a.txt'), done = b => { const [, id, revision] = [...b.messages.map(textOf).join('\n').matchAll(/goal_id (\S+?), revision (\d+)/g)].at(-1); return { calls: [['update_goal', { goal_id: id, revision: Number(revision), action: 'complete' }]] }; };
  await r.turn([{ calls: [['write', { file_path: 'a.txt', content: 'alpha\n' }]] }, { calls: [['read', { file_path: 'a.txt' }]] }, async () => { await r.bridge.goalControl({ chatId: 'chat', action: 'pause' }); return { text: 'a.txt is written.' }; }], { line: 'Make a.txt with the word alpha.' });
  await new Promise(go => setTimeout(go, 100)); writeFileSync(file, 'broken\n');      // a change within 50 ms of the read counts as the same moment
  const [round] = (await r.turn([done, { text: 'It is there.' }], { line: 'resume' })).sent, texts = round.messages.map(textOf), news = texts.findLastIndex(s => /^Strata working state/.test(s));
  assert.match(texts[news], /External file change on disk .*a\.txt.*L1: broken/); assert.match(texts[news + 1], /^<goal_round>/); assert.equal(readFileSync(file, 'utf8'), 'broken\n');

  const cut = await r.turn([{ calls: [['write', { file_path: 'c.txt', content: 'c\n'.repeat(500) }]], finish: 'length' }, done, { text: 'Fine.' }], { chatId: 'cut', line: 'Make c.txt.' });
  const CUT = /^Your last reply was cut off by the output limit.* while you were writing c\.txt in one tool call, so that call did not run/, second = cut.sent[1].messages.map(textOf);
  assert.ok(second.some(s => CUT.test(s))); assert.doesNotMatch(second.join('\n'), /You stopped after thinking/); assert.equal(cut.sent.at(-1).messages.map(textOf).filter(s => CUT.test(s)).length, 1, 'said once');

  // The tests are green, then the person breaks the program between two rounds: the model hears of it, and the words at the end speak of the assistant only.
  const work = name => [{ calls: [['write', { file_path: name + '.mjs', content: 'export const add = (a, b) => a + b\n' }], ['write', { file_path: name + '.test.mjs', content: "import test from 'node:test'; import assert from 'node:assert/strict'; import { add } from './" + name + ".mjs'\ntest('add', () => assert.equal(add(2, 3), 5))\n" }]] },
    { calls: [[shell, { command: `node --test --test-isolation=none ${name}.test.mjs`, description: 'Run the tests' }]] }];
  const ended = async (chatId, change) => { const x = await r.turn([...work(chatId), async () => { await new Promise(go => setTimeout(go, 200)); change(); return { text: 'The tests pass.' }; }, done, { text: 'It is there.' }], { chatId, line: `Make ${chatId}.mjs with a test.` }); return [/External file change on disk/.test(x.said), x.words]; };
  const [quiet, proved] = await ended('green', () => {}), [heard, open] = await ended('broken', () => writeFileSync(join(r.ws, 'broken.mjs'), 'export const add = (a, b) => a - b\n'));
  assert.equal(quiet, false); assert.match(proved, /“.*” ended without an error\. The assistant changed nothing after it\./); assert.equal(heard, true); assert.match(open, /The assistant says the goal is done\. “.*” ended without an error\. The assistant changed nothing after it\./); assert.doesNotMatch(open, /The goal is complete/);

  let helper = 0; const mine = b => b.messages.some(m => textOf(m).startsWith('Write c.txt for me')) && !b.messages.some(m => /Use a helper/.test(textOf(m)));
  const step = b => (mine(b) ? (++helper === 1 ? { calls: [['write', { file_path: 'c.txt', content: 'c\n'.repeat(500) }]], finish: 'length' } : { text: 'It is too long.' }) : b.messages.some(m => m.role === 'tool') ? { text: 'I wait.' } : { calls: [['subagent', { description: 'Write', prompt: 'Write c.txt for me' }]] });
  const asked = (await r.turn(Array(9).fill(step), { chatId: 'helper', message: 'Use a helper.' })).sent.filter(mine)[1].messages.map(textOf);
  assert.match(asked.at(-1), CUT, 'nobody else tells a helper');
});

test('the real Harness: a small window names only the tools it was sent, and the way to the helpers in one line', { skip, timeout: 90_000 }, async t => {
  const r = await played(t, { context: 32768 }), system = b => textOf(b.messages[0]), names = b => b.tools.map(x => x.function.name);
  const small = await r.turn([{ calls: [['frobnicate', {}]] }, { calls: [['find_tools', { query: 'subagent' }]] }, { text: 'Fine.' }]);
  assert.ok(!names(small.sent[0]).includes('subagent')); assert.ok(!system(small.sent[0]).includes(HELPER_WORDS)); assert.match(system(small.sent[0]), /\n\nHelpers: find_tools\("subagent"\) gives you the tools/);
  const listed = /The tools you can call are: (.*?)\. find_tools finds more\./.exec(small.results[0])[1].split(', ');
  assert.deepEqual(listed, names(small.sent[0]));
  assert.ok(names(small.sent.at(-1)).includes('subagent')); assert.ok(system(small.sent.at(-1)).includes(HELPER_WORDS), 'the tools and their words come together');
  const fork = await r.turn([{ calls: [['find_tools', { query: 'subagent_fork' }]] }, { text: 'Fine.' }], { chatId: 'fork' });
  assert.match(system(fork.sent.at(-1)), /subagent_fork copies only finished messages: put the newest and your findings into prompt\./); assert.ok(names(fork.sent.at(-1)).includes('send_message'));
});

test('the real Harness: after Stop the model reads facts and no order to read its files again; without helpers the prompt does not speak of them', { skip, timeout: 90_000 }, async t => {
  const r = await played(t), file = join(r.ws, 'a.txt'), other = join(r.ws, 'b.txt'); writeFileSync(file, 'one\n'); writeFileSync(other, 'one\n');
  const note = body => body.messages.map(textOf).filter(s => /^Strata working state/.test(s)).at(-1) ?? '';
  await r.turn([{ calls: [[shell, { command: shell === 'pwsh' ? 'Get-Content b.txt' : 'cat b.txt', description: 'Show b.txt' }], ['read', { file_path: 'a.txt' }], ['todo_write', { todos: [{ content: 'Change a.txt', status: 'in_progress' }] }]] }, async () => { await r.bridge.stop('chat'); return { text: 'too late' }; }]);
  writeFileSync(other, 'two\n');   // seen by a command only: the app does not know that it was looked at
  const same = note((await r.turn([{ text: 'Fine.' }], { message: 'Go on.' })).sent[0]);
  assert.match(same, /Open task \{"text":"Change a\.txt","status":"in_progress"\}/); assert.match(same, /Not changed since you last read or wrote them: a\.txt\. What you saw/); assert.doesNotMatch(same, /No file/); assert.match(same, /Last recorded turn \{"status":"aborted"/);
  assert.doesNotMatch(same, /Before changing|Prior user request|Earlier tool outcome/);
  writeFileSync(file, 'two\n');
  const news = note((await r.turn([{ text: 'Fine.' }], { message: 'And now?' })).sent[0]);
  assert.match(news, /External file change on disk .*a\.txt.*L1: two/); assert.doesNotMatch(news, /Not changed since/);

  const url = `http://127.0.0.1:${r.port}/v1`, without = createAgentBridge({ dataDir: join(r.dir, 'other'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: url, modelId: 'm', context: 65536 }], connections: () => [], env: process.env, startTimeoutMs: 90_000,
    tools: () => ({ off: new Set(['helpers']), search: { provider: 'builtin', key: '' }, servers: {} }) });
  t.after(() => without.close());
  const off = await r.turn([{ text: 'Fine.' }], { run: turn => without.runTurn(turn) });
  assert.ok(!textOf(off.sent[0].messages[0]).includes(HELPER_WORDS)); assert.doesNotMatch(textOf(off.sent[0].messages[0]), /Helpers: find_tools/); assert.ok(off.sent[0].tools.some(x => x.function.name === shell));
});
