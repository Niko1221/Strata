// What stops long work as a loop, and what must not: equal errors with work between them, equal rows in a draft, a goal that is only read, a command whose output holds a clock,
// and rounds of a goal beside its own background command.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { GoalGuard } from '../server/agent/turn-guard.mjs';
import { ProgressGuard } from '../server/agent/progress-guard.mjs';
import { played, shell, skip } from './helpers/played-model.mjs';

test('one small call that fails in each round does not pause a goal that writes a file or runs a new command in between', () => {
  let n = 0; const card = (g, name, args, state = 'done') => g.card({ id: 'c' + ++n, name, args, state });
  const rounds = work => { const g = new GoalGuard(); for (let i = 1; i <= 12; i++) { if (card(g, 'read', { file_path: 'NOTES.md' }, 'error')) return i; work(g, i); } return null; };
  assert.equal(rounds((g, i) => card(g, 'write', { file_path: `part${i}.txt` })), null);
  assert.equal(rounds((g, i) => card(g, 'edit', { file_path: 'a.txt', new_string: String(i) })), null);
  assert.equal(rounds((g, i) => card(g, 'pwsh', { command: `node step${i}.mjs` })), null);
  // No work in between: the same command again, only reads, or nothing.
  assert.equal(rounds(g => card(g, 'pwsh', { command: 'git status' })), 5);
  assert.equal(rounds((g, i) => card(g, 'read', { file_path: `f${i}.txt` })), 4);
  assert.equal(rounds(() => {}), 4);
});

const PROSE = 'The level is a grid of 32 columns. The border is wall, the middle is floor, and the door sits in the south wall near column nine. Enemies walk on floor tiles only, so the pathfinder needs a plain matrix. '
  + 'I will store numbers, one per tile, because the loader reads comma separated values and splits each line. Zero means floor, one means wall, two is a door and three is water. The renderer batches equal tiles per row, so order does not matter here. '
  + 'First the constants, then the matrix, then the loader function and last the test that counts the walls. Collision uses the same matrix, looked up by dividing the position by sixteen. Saving is out of scope for now, and sound comes later with the menu. ';
const ROW = '1,' + '0,'.repeat(30) + '1\n';
/** Characters of reasoning until the guard stops it, or null. `start`: the check runs every 768 characters, so a draft is tried at several places. */
const thinks = (text, start = 0) => {
  const g = new ProgressGuard(), all = Array.from({ length: start }, (_, i) => String.fromCharCode(97 + (i * 7 + (i >> 3)) % 26)).join('') + text;
  for (let i = 0; i < all.length; i += 4) if (g.observeStream({ type: 'chunk', attemptId: 1, chunk: { type: 'reasoning-delta', text: all.slice(i, i + 4) } })) return i;
  return null;
};
test('a map, a table or a CSV that is drafted in the reasoning is no loop; a sentence, a word or a row again and again is', () => {
  for (const [name, draft] of Object.entries({ map: ROW.repeat(18), table: ('| free'.repeat(8) + ' |\n').repeat(16), csv: 'id,name,amount\n' + '0,test,100.00,EUR,open\n'.repeat(30) }))
    for (let start = 0; start < 768; start += 64) assert.equal(thinks(PROSE + '\nThe rows:\n' + draft + 'Now I write the file.\n' + PROSE, start), null, `${name} at ${start}`);
  for (const again of ['I will look again at the same option and retrace the same checks before deciding what to do. ', 'wait ', ROW]) assert.ok(thinks(again.repeat(Math.ceil(10_000 / again.length))), again);   // the guard looks at the last 8,192 characters
});

/** The step at which the guard stops equal calls, or null after 80. `answer(i)`: the result of each; `ms`: how long each takes. */
function stopsAt(t, name, args, answer, ms = 100) {
  const g = new ProgressGuard();
  for (let i = 1; i <= 80; i++) {
    g.observe({ type: 'tool/call', data: { callId: i, name, arguments: JSON.stringify(typeof args === 'function' ? args(i) : args) } }); t.mock.timers.tick(ms);
    g.observe({ type: 'tool/result', data: { message: { toolCallId: i, content: [{ type: 'text', text: answer(i) }] } } });
    if (g.observe({ type: 'step/end' })) return i;
  }
  return null;
}
test('a model that only reads its goal, or only writes its list, is stopped after 12 rounds', t => {
  t.mock.timers.enable({ apis: ['Date'], now: 1e12 });
  assert.equal(stopsAt(t, 'get_goal', {}, i => `{"id":"goal-1","roundsStarted":${i}}`), 12);
  assert.equal(stopsAt(t, 'todo_write', i => ({ todos: [{ content: 'step ' + i }] }), i => 'Saved ' + i), 12);
});
test('the same quick command, or one file written again, ends at 40 although each result is new; edits, slow commands and a look at a job do not', t => {
  t.mock.timers.enable({ apis: ['Date'], now: 1e12 }); const clock = i => `12:00:${i} still the same`;
  assert.equal(stopsAt(t, 'pwsh', { command: 'node status.mjs' }, clock), 40);
  assert.equal(stopsAt(t, 'write', i => ({ file_path: 'a.txt', content: 'version ' + i }), i => 'Wrote ' + i), 40);
  assert.equal(stopsAt(t, 'edit', i => ({ file_path: 'a.txt', old_string: String(i), new_string: String(i + 1) }), i => 'Edited ' + i), null);
  assert.equal(stopsAt(t, 'pwsh', { command: 'npm test' }, clock, 11_000), null);
  assert.equal(stopsAt(t, 'job_output', { job_id: 'j' }, clock), null);
});

test('a goal waits for its own background command: no empty rounds, and then it is completed', { skip, timeout: 90_000 }, async t => {
  const r = await played(t), win = shell === 'pwsh', text = body => body.messages.map(m => JSON.stringify(m.content ?? '')).join('\n').replaceAll('\\', '');
  // Before the end of the command the model only says that it waits; afterwards it reads the goal and completes it.
  const play = body => {
    const all = text(body), done = /background job [^\n]*(?:finished|completed)/i.test(all), goal = /"id":\s*"(goal-[^"]+)"/.exec(all.slice(all.lastIndexOf('"goal-') - 10))?.[1];
    if (!done) return { text: 'The build runs. I wait for its notice.' };
    if (/"phase":\s*"complete"/.test(all)) return { text: 'The build is good.' };
    return goal ? { calls: [['update_goal', { goal_id: goal, revision: Number(/.*"revision":\s*(\d+)/s.exec(all)[1]), action: 'complete' }]] } : { calls: [['get_goal', {}]] };
  };
  const { frames } = await r.turn([{ calls: [[shell, { description: 'Build', command: win ? 'Start-Sleep -Seconds 2; Set-Content built.txt ok' : 'sleep 2; echo ok > built.txt', run_in_background: true }]] }, ...Array(20).fill(play)], { line: 'Build it' });
  assert.ok(existsSync(join(r.ws, 'built.txt')));
  const empty = r.requests.filter(q => /I wait for its notice/.test(text(q))).length; assert.ok(r.requests.length <= 7, r.requests.length + ' requests, ' + empty + ' behind a waiting round');
  assert.equal(frames.filter(f => f.type === 'goal').at(-1).goal.phase, 'complete');
});
