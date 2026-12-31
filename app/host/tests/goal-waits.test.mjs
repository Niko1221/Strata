// Goals of the engine that take many steps or wait: the step limit, a command in the background, summaries. Real host, real Harness, scripted model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { READ, finish, lab, skip, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 };
let host = null; const goal = async (...a) => (await (host ??= lab().then(L => L.start()))).run(...a);
test.after(async () => { if (host) await (await host).close(); });
const command = (line, more = {}) => [process.platform === 'win32' ? 'pwsh' : 'bash', { command: line, description: 'work', ...more }];

test('budget: forty steps without progress park the goal at exactly forty requests', opt, async () => {
  const { row, asked } = await goal('budget', 'budget: read for ever\ncheck: node t.mjs 1', k => ['glob', { pattern: `x${k}*` }]);
  assert.deepEqual([row.state, row.end, row.steps], ['parked', 'steps-used', 40]); assert.equal(asked.length, 40);
});

test('job: the app waits for a background command of the goal, and its file belongs to the goal', opt, async () => {
  const { row, asked } = await goal('job', 'job: a.txt holds 1\ncheck: node t.mjs 1', [command(process.platform === 'win32' ? 'Start-Sleep 4; Set-Content a.txt 1' : 'sleep 4; echo 1 > a.txt', { run_in_background: true }), 'The build runs. I am told when it ends.', finish()]);
  assert.equal(row.state, 'reached'); assert.match(asked[2].last, /background command has ended/);
});

test('cut: goal and check stand in every request, also after summaries', opt, async () => {
  // What the model wrote itself: file contents that it only read go out first, without a summary.
  const long = i => Array.from({ length: 110 }, (_, k) => `${i}-${k} some ordinary words of a file that the model writes here ${(i * 7919 + k * 104729) % 99991}`).join('\n'); let n = 0;
  const { L, row, asked } = await goal('cut', 'cut: keep BLUE words.\ncheck: node t.mjs 1', () => (n < 24 ? write(`f${n}.txt`, long(n++)) : n++ === 24 ? READ : n === 26 ? write('a.txt', 1) : finish()));
  assert.equal(row.state, 'reached'); assert.ok(L.model.requests.some(r => r.summary), 'there was a summary');
  assert.ok(asked.every(x => /BLUE words/.test(x.rec.raw) && /t\.mjs 1/.test(x.rec.raw)));
});
