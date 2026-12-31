/**
 * The bridge and the real Harness process at the moments when one of them begins or ends. One Harness for all tests, in this order:
 *  - an archive that waited for the Harness is applied while it starts: approvals work after it;
 *  - a chat whose folder changed gets a new session: the command of the old one ends with it;
 *  - the Harness process dies: its goal is said to be paused, its client is closed and does not ask the dead address again and again.
 */
import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openBridge, skip, startScriptedWorker, until, wait, words } from './helpers/goals-rig.mjs';

const O = { skip, timeout: 60_000 }, lines = [], dir = mkdtempSync(join(tmpdir(), 'harness-connection-')), worker = await startScriptedWorker({ chunkDelayMs: 2 });
// A waiting archive takes a moment, so that the first word of the event stream comes while the Harness still starts.
const r = openBridge(worker, dir, { log: line => lines.push(line), lifecycle: () => ({ block: () => null, connected: () => wait(500) }) }), { bridge } = r;
after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); } catch { /* best effort */ } });
const send = async (chatId, message, more = {}) => { const out = []; await bridge.runTurn({ chatId, message, workspacePath: r.ws, mode: 'bypass', onFrame: f => { out.push(f); more.onFrame?.(f); }, ...more.options }); return out.at(-1); };

test('an archive is applied while the Harness starts: Approve works in the first message', O, async () => {
  let answer = null; const file = join(r.ws, 'approved.txt');
  const last = await send('a', 'SCRIPT:tool approved.txt yes', { options: { mode: 'manual' }, onFrame: f => {
    if (answer || f.type !== 'agent-tool' || f.tool.state !== 'proposed') return;
    answer = bridge.approve({ chatId: 'a', callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' }).catch(e => { void bridge.stop('a'); return e; });
  } });
  assert.ok(answer, 'it asked'); assert.ok(!(await answer instanceof Error), (await answer).message); assert.equal(last.type, 'done', last.message); assert.ok(existsSync(file));
});

test('the folder of a chat changes while its command runs: the command of the old folder ends', O, async () => {
  const win = process.platform === 'win32', other = join(dir, 'other'), late = join(r.ws, 'late.txt'); mkdirSync(other);
  await send('b', `SCRIPT:call ${win ? 'pwsh' : 'bash'} ` + JSON.stringify({ command: win ? "Start-Sleep -Seconds 3; Set-Content -Path late.txt -Value x" : 'sleep 3; echo x > late.txt', description: 'Build', run_in_background: true }));
  const old = bridge.sessionOf('b'), over = wait(win ? 10_000 : 4200);   // PowerShell takes seconds to start
  assert.equal((await send('b', 'SCRIPT:echo hello', { options: { workspacePath: other } })).type, 'done'); assert.notEqual(bridge.sessionOf('b'), old);
  await over; assert.equal(existsSync(late), false, 'the given-up session worked on');
});

test('the Harness process dies in the middle of a goal: the chat and the goal bar say that it is paused, and its client is closed', O, async t => {
  const goal = r.say('c', '/goal SCRIPT:firstslow write the notes'); await until(() => words(goal.out).includes('w3 '), 'the goal writes');
  const { hp, gw } = bridge._debug().rt; t.after(() => gw.close()); process.kill(hp.pid, 'SIGKILL'); await until(() => !bridge._debug().rt, 'the exit', 10_000);
  await goal.done; assert.match(words(goal.out), /The goal is paused\. Type \/goal resume to go on\.[^]*stopped unexpectedly/);
  await until(() => r.events.goal.at(-1)?.phase === 'paused', 'the bar', 5000);
  await wait(700); const n = lines.filter(l => /event stream/.test(l)).length;   // it tries again twice a second
  await wait(1500); assert.equal(lines.filter(l => /event stream/.test(l)).length, n, lines.at(-1)); assert.equal(gw.closed, true);
});
