// What a person may expect of a goal: it knows the talk before it, its words are not taken for commands, a wrong call and a failed check are told to the
// model, and a question that nobody answers does not hold it up. One real Harness for all tests, each with a chat of its own; the model is played.
import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import { played, shell, skip } from './helpers/played-model.mjs';

process.env.STRATA_GOAL_QUESTION_MS = '300';   // ten minutes in the app
const m = skip ? null : await played({ after }, { vision: true });
const live = { skip, timeout: 60_000 };
const PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
const textOf = x => typeof x.content === 'string' ? x.content : (x.content ?? []).map(p => p.text ?? '').join('');
const LOOK = { calls: [['get_goal', {}]] };
/** The model says that its goal is complete. */
const claim = body => {
  const goal = body.messages.filter(x => x.role === 'tool').map(textOf).findLast(x => /"revision"/.test(x));
  return { calls: [['update_goal', { goal_id: /"id"\s*:\s*"([^"]+)"/.exec(goal)[1], revision: Number(/"revision"\s*:\s*(\d+)/.exec(goal)[1]), action: 'complete' }]] };
};
/** The whole of a small goal: it writes a file, looks at the goal and claims it. A claim that comes back is made once more. */
const work = Array(8).fill(body => {
  const done = body.messages.slice(body.messages.findLastIndex(x => x.role === 'user' && /<goal_round>/.test(textOf(x))) + 1).filter(x => x.role === 'tool').map(textOf);
  if (!done.length) return { calls: [['write', { file_path: `${body.messages.length}.txt`, content: 'done' }]] };
  return done.length === 1 ? LOOK : /"phase"\s*:\s*"complete"/.test(done.at(-1)) ? { text: 'Done.' } : claim(body);
});
const goal = async chatId => { const g = await m.bridge.goalState(chatId); return [g?.phase, g?.objective]; };

test('a goal knows the conversation before it and gets the picture that was sent with it', live, async () => {
  const history = [{ role: 'user', content: 'The code word is BLUEFINCH.' }, { role: 'assistant', content: 'Noted.' }];
  const r = await m.turn(work, { chatId: 'talk', line: 'Write down the code word', run: goal => m.bridge.goalCommand({ ...goal, history, images: [{ name: 'a.png', url: PNG }] }) });
  assert.deepEqual(r.sent.map(q => JSON.stringify(q.messages).split('BLUEFINCH').length - 1), r.sent.map(() => 1), 'each request holds it, once');
  assert.match(JSON.stringify(r.sent[0].messages), /data:image\/png/);
  assert.deepEqual(await goal('talk'), ['complete', 'Write down the code word'], 'the goal itself has only its own words');
});

test('a goal whose text begins with complete, clear or pause is a new goal, no command; the word alone is one', live, async () => {
  const hold = () => { void m.bridge.stop('words'); return new Promise(r => { setTimeout(r, 1000, { text: 'too late' }); }); };
  await m.turn([hold], { chatId: 'words', line: 'Translate the manual' });
  const say = async line => (await m.turn(work, { chatId: 'words', line })).words;
  for (const line of ['complete the chapter about roofs', 'clear the old files', 'pause the music when a call comes']) {
    const answer = await say(line); assert.deepEqual(await goal('words'), ['paused', 'Translate the manual'], `${line}: ${answer}`);
  }
  await say('complete'); assert.deepEqual(await goal('words'), ['complete', 'Translate the manual']);
  await say('complete the login page'); assert.deepEqual(await goal('words'), ['complete', 'complete the login page']);
});

test('"/goal edit" on a goal that is complete does not promise a change that nobody will work on', live, async () => {
  await m.turn(work, { chatId: 'over', line: 'Paint the gate' });
  const r = await m.turn([], { chatId: 'over', line: 'edit Paint the gate red' });
  assert.equal(r.words.trim(), 'This goal is over. Start a new one with /goal and what you want done.');
  assert.deepEqual(await goal('over'), ['complete', 'Paint the gate']);
});

test('a goal is not complete right after a failed command; after a good one it is', live, async () => {
  const run = command => ({ calls: [[shell, { command, description: 'Run the tests' }]] });
  const r = await m.turn([run('exit 1'), LOOK, claim, run('echo 12 passed'), claim], { chatId: 'check', line: 'Make every test pass' });
  assert.match(r.results[2], /The goal is not complete: the last command ended with \[exit code: 1\]/);
  assert.deepEqual(await goal('check'), ['complete', 'Make every test pass']); assert.equal(r.left, 0);
});

test('a model that calls a tool which does not exist is told so in a goal too, and goes on', live, async () => {
  let wrong = 0;
  const act = body => {
    const last = body.messages.at(-1);
    if (body.messages.some(x => /Tool error: .*\bexec\b/.test(textOf(x)))) return last.role !== 'tool' ? LOOK : /"phase"\s*:\s*"complete"/.test(textOf(last)) ? { text: 'Done.' } : claim(body);
    if (++wrong > 4) void m.bridge.stop('wrong');
    return { text: 'I run it now.', marks: { strata_rejected_tool_calls: [{ name: 'exec', reason: 'undeclared' }] } };
  };
  await m.turn(Array(8).fill(act), { chatId: 'wrong', line: 'List the files' });
  assert.deepEqual([wrong <= 2, ...await goal('wrong')], [true, 'complete', 'List the files'], wrong + ' wrong calls');
});

test('a question that nobody answers holds a goal up only for a while', live, async () => {
  let end; const ask = { calls: [['ask_user_question', { questions: [{ id: 'q1', question: 'Which colour?', options: [{ label: 'Red' }, { label: 'Blue' }] }] }]] };
  const r = await m.turn([ask, LOOK, claim], { chatId: 'ask', line: 'Paint the door', onFrame: f => { if (f.type === 'agent-question') end = setTimeout(() => void m.bridge.stop('ask'), 5000); } });
  clearTimeout(end);
  assert.deepEqual(await goal('ask'), ['complete', 'Paint the door']); assert.match(r.results[0], /Nobody answered in time, so the goal goes on/);
  assert.ok(end && r.frames.some(f => f.type === 'agent-question-end'), 'the card was there and is gone');
});
