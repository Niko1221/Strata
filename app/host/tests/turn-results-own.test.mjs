/**
 * What is NOT a result of the turn, with the real Harness and a scripted model: what the person does after a command ended or while one waits for his yes.
 * With two commands or two chats: turn-results-chats.test.mjs.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { skip, wait, until, shell, onGo, call, made, node, rig } from './helpers/turn-results-rig.mjs';

test('after Stop: a command that ended by itself is told in the next answer, what the person did after its end is not', { skip, timeout: 200_000 }, async t => {
  const r = await rig(t); r.put('mine.txt', 'one\n'); r.put('gone.txt', 'g\n');
  await r.send('a', call(onGo('job.txt')));
  await r.slow('a', () => true);
  // Another chat answers in the same folder while the command ends: the look waits for the end of that answer.
  await r.slow('b', () => existsSync(join(r.ws, 'job.txt')) && r.idleJobs('a') === 0, () => r.go());
  assert.equal(r.chat('a').leftFiles.tracker.outputs.size, 1);
  await wait(2300); r.put('mine.txt', 'by the person\n'); r.put('own.txt'); r.drop('gone.txt');
  assert.deepEqual(made(await r.send('a', 'SCRIPT:echo hello')), ['created job.txt']); assert.equal(r.wakes.length, 0);
  assert.deepEqual(made(await r.send('a', 'SCRIPT:echo again')), []);
  // A command whose end nobody heard (the chat got a new session): what it made until now is told.
  // It writes when the reply that started it is over, however fast this PC is: what it made before that is a result of that reply.
  const onSign = (sign, file) => onGo('never.txt', `const s=setInterval(()=>{if(fs.existsSync('../${sign}')){clearInterval(s);fs.writeFileSync('${file}','ok')}},100);`, 'no');
  await r.send('a', call(onSign('over-1', 'unheard.txt'))); r.go('over-1'); await until(() => existsSync(join(r.ws, 'unheard.txt')) && r.idleJobs('a') === 1);
  await wait(300); r.chat('a').running = null;
  assert.deepEqual(made(await r.send('a', 'SCRIPT:echo there')), ['created unheard.txt']);
  // The Harness ends, and its commands with it: what he does after that is not listed.
  await r.send('a', call(onSign('over-2', 'early.txt'))); r.go('over-2'); await until(() => existsSync(join(r.ws, 'early.txt')));
  const { hp } = r.chat('a').leftFiles; await hp.stop(); await until(() => !hp.running); await wait(2300); r.put('later.txt'); r.put('mine.txt', 'again\n');
  assert.deepEqual(made(await r.send('a', 'SCRIPT:echo back')), ['created early.txt']);
});

test('what the person does while a command waits for his yes is no work of the assistant', { skip, timeout: 200_000 }, async t => {
  const r = await rig(t); r.put('mine.txt', 'one\n'); r.put('gone.txt', 'g\n');
  const asked = new Set(), write = name => [shell, { command: node(`require('fs').writeFileSync('${name}','x')`), description: name }]; let second = null;
  const yes = f => r.bridge.approve({ chatId: 'a', callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' });
  const frames = await r.send('a', `SCRIPT:multi ${JSON.stringify({ calls: [write('one.txt'), write('two.txt')], say: 'ok' })}`, f => {
    if (f.type !== 'agent-tool' || f.tool.state !== 'proposed' || asked.has(f.tool.id)) return;
    asked.add(f.tool.id);
    if (asked.size === 1) void yes(f);
    else second = (async () => { await until(() => existsSync(join(r.ws, 'one.txt'))); await wait(2500); r.put('mine.txt', 'by the person\n'); r.drop('gone.txt'); await wait(2500); await yes(f); })();
  }, { mode: 'manual' });
  await second; assert.equal(asked.size, 2);
  assert.deepEqual(made(frames), ['created one.txt', 'created two.txt']);
});
