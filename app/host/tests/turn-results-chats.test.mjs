/** Whose file is it, with the real Harness: two background commands, and two chats in one folder. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { skip, wait, until, onGo, call, made, node, rig } from './helpers/turn-results-rig.mjs';

test('a server that goes on while a second command ends: only the files of the second one, nothing twice', { skip, timeout: 200_000 }, async t => {
  const r = await rig(t); r.put('mine.txt', 'one\n'); r.put('old.txt', 'old\n');
  await r.send('a', call(onGo('server.txt', '', 'end')));
  await wait(2300); r.put('mine.txt', 'by the person, before the second command\n'); await wait(2300);
  assert.deepEqual(made(await r.send('a', call(onGo('job.txt', '', 'go', "fs.unlinkSync('old.txt');")))), []);
  assert.deepEqual(made(await r.slow('a', () => r.running('a') === 1, () => r.go())), ['created job.txt', 'deleted old.txt']);
  r.go('end'); await until(() => r.idleJobs('a') === 0); await wait(2300); r.put('own.txt');
  // Its file is changed by the next answer: listed once. mine.txt was saved while the server worked: nobody can tell (known limit).
  const last = await r.send('a', call({ command: node("require('fs').writeFileSync('server.txt','more')"), description: 'Change' }));
  assert.deepEqual(made(last), ['changed mine.txt', 'changed server.txt']);
});

test('two chats in one folder, or in a folder inside it: a command that ends lists no work of the other chat', { skip, timeout: 200_000 }, async t => {
  const r = await rig(t), sub = join(r.ws, 'sub'), code = "const fs=require('fs');fs.writeFileSync('b.txt','x');fs.unlinkSync('shared.md')";
  mkdirSync(sub); for (const name of ['shared.md', 'sub/shared.md']) r.put(name);
  await r.send('a', call(onGo('job.txt')));
  assert.deepEqual(made(await r.send('b', call({ command: node(code), description: 'B' }))), ['created b.txt', 'deleted shared.md']);
  assert.deepEqual(made(await r.send('c', call({ command: node(code), description: 'C' }), undefined, { folder: sub })), ['created b.txt', 'deleted shared.md']);
  assert.deepEqual(made(await r.slow('a', () => r.running('a') === 0, () => r.go())), ['created job.txt']);
  // B writes while A answers, then a command of A ends.
  await r.send('a', call(onGo('job2.txt', '', 'go2')));
  const answer = await r.slow('a', () => r.running('a') === 0, async () => { await r.send('b', `SCRIPT:call write ${JSON.stringify({ file_path: join(r.ws, 'b2.txt'), content: 'by B' })}`); r.go('go2'); });
  assert.deepEqual(made(answer), ['created job2.txt']);
});
