// A goal is not done while the last check is red. The shell of the staged Harness (app/desktop/scripts/harness-shell-command.mjs) ends such a command
// with 0 when more follows it or when Select-Object -First cut it off, and says it in a line. The goal gate has to read exactly these lines.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { failedCheck } from '../server/agent/plugins/strata-gate.mjs';
import { Proof as GoalProof } from './helpers/goal-rounds.mjs';

const log = (text, name = 'pwsh') => [{ type: 'tool/call', data: { callId: 'c', name } }, { type: 'tool/result', data: { message: { toolCallId: 'c', content: [{ type: 'text', text }] } } }];
const RED = '[a program in this command ended with exit code 1]', CUT = '[a program in this command was stopped before its end; its exit code is not known]';

test('a red or a cut check is no proof', () => {
  assert.equal(failedCheck(log(`out\n${RED}`)), RED.slice(1, -1));
  assert.equal(failedCheck(log(`row 0\n${CUT}`)), CUT.slice(1, -1));
  assert.equal(failedCheck(log('out\n[exit code: 7]')), 'exit code: 7');
});
test('the gate and the proof of a goal know the same bad ends', () => {
  for (const end of [RED, CUT, '[exit code: 7]', '[exit code: -1]', '[killed by signal: SIGKILL]', '[timed out after 100ms]', '[stopped: the job was stopped]']) {
    const events = log('out\n' + end), proof = new GoalProof(); events[0].data.arguments = { command: 'npm test' };
    for (const e of events) proof.observe(e);
    assert.equal(failedCheck(events), end.slice(1, -1)); assert.equal(proof.checked, false, end);
  }
});
test('a good check, the same words inside an output, a later good command and a write after it: as before', () => {
  for (const text of ['fine', `${RED}\nfine`, `see ${CUT}`, 'out\n[exit code: 0] ok']) assert.equal(failedCheck(log(text)), null, text);
  assert.equal(failedCheck([...log(`out\n${RED}`), ...log('fine').map(e => ({ ...e, data: { ...e.data, callId: 'd', message: e.data.message && { ...e.data.message, toolCallId: 'd' } } }))]), null);
});
test('what a finished goal says about its test: a red or a cut one is no proof', () => {
  const proof = (text, command = 'npm test') => { const p = new GoalProof(); p.observe({ type: 'tool/call', data: { callId: 'c', name: 'pwsh', arguments: { command } } }); p.observe(log(text)[1]); return p.checked; };
  assert.equal(proof('12 passed'), true); assert.equal(proof(`${RED}\n12 passed`), true);
  for (const text of [RED, CUT, '[exit code: 1]', '[timed out after 100ms]']) assert.equal(proof('out\n' + text), false, text);
});
test('a red check and then a run in a form that hides its end: the claim is refused once more, not for ever', () => {
  let n = 0; const did = (name, args, text, isError = false) => { const callId = 'x' + ++n; return [{ type: 'tool/call', data: { callId, name, arguments: args } }, { type: 'tool/result', data: { message: { toolCallId: callId, isError, content: [{ type: 'text', text }] } } }]; };
  const red = did('bash', { command: 'npm test' }, '1 failed\n[exit code: 1]'), hidden = did('bash', { command: 'npm test | tail -3' }, 'ok'), claim = did('update_goal', { action: 'complete' }, 'Error: The goal is not complete: the last command ended with [exit code: 1].', true);
  for (const log of [[red], [red, claim, claim], [red, hidden], [red, claim, hidden], [red, hidden, claim, red], [red, hidden, claim, red, hidden]]) assert.equal(failedCheck(log.flat()), 'exit code: 1');
  for (const log of [[red, hidden, claim], [red, hidden, claim, hidden], [red, claim, hidden, claim]]) assert.equal(failedCheck(log.flat()), null);
  // A call that never ran, or was stopped, is no good end either.
  for (const text of ['Error: Nothing was run. bash has no argument timeout_ms.', 'Error: the user rejected tool "bash"', 'Error: tool call aborted']) { const no = did('bash', { command: 'npm test' }, text, true); assert.equal(failedCheck([red, no].flat()), 'exit code: 1', text); assert.equal(failedCheck([red, claim, no].flat()), 'exit code: 1', text); assert.equal(failedCheck([red, no, claim].flat()), null, 'not for ever: ' + text); }
  // The same with a run in the background.
  const later = [...did('bash', { command: 'npm test | tail -3', run_in_background: true }, 'started background job j'), { type: 'user/message', data: { source: { kind: 'tool-jobs' }, content: [{ type: 'text', text: 'background job j (bash: x) finished [status: completed, exit code: 0]. Read its output with job_output.' }] } }];
  assert.equal(failedCheck([red, later].flat()), 'exit code: 1'); for (const log of [[red, later, claim], [red, claim, later, claim]]) assert.equal(failedCheck(log.flat()), null);
  const p = new GoalProof(); for (const e of [...red, ...claim, ...hidden]) p.observe(e); assert.match(p.closing, /How “npm test \| tail -3” ended is not known/);
});
test('a step of a plan is not accepted after a cut check', () => {
  const bridge = readFileSync(new URL('../server/agent/agent-bridge.mjs', import.meta.url), 'utf8'), found = /const bad = \/(.+)\/\.exec\(text\)\?\.\[0\];/.exec(bridge);
  assert.ok(found, 'the expression of the bridge'); const bad = text => new RegExp(found[1]).exec(text)?.[0] ?? null;
  for (const line of [CUT, '[exit code: 7]', '[exit code: -1]', '[timed out after 100ms]']) assert.equal(bad('out\n' + line), line);
  for (const text of ['out', '[exit code: 0]', CUT + '\nfine', 'out\n' + RED]) assert.equal(bad(text), null, text);
});
test('the shell patch writes the two lines that the gate reads', () => {
  const patch = readFileSync(new URL('../../desktop/scripts/harness-shell-command.mjs', import.meta.url), 'utf8');
  assert.ok(patch.includes(CUT), 'the line about a cut program'); assert.match(patch, /\[a program in this command ended with exit code \$c\]/);
});
