/**
 * What a turn reports as its own, with the real Harness and a scripted model:
 *  - a file the person saved while no tool worked is not a result of the turn;
 *  - a file that a background command wrote after its turn is a result of the turn in which it ends;
 *  - an old file that a command deleted is named, once;
 *  - rules of the person that are too long for the model: said once, not in every chat.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { skip, wait, until, shell, onGo, made, node, rig } from './helpers/turn-results-rig.mjs';
import { played } from './helpers/played-model.mjs';

test("the person's own save while the model writes is no result of the turn; the command's file is", { skip, timeout: 120_000 }, async t => {
  const r = await rig(t, {}, { chunkDelayMs: 600 });
  writeFileSync(join(r.ws, 'notes.txt'), 'mine\n'); await wait(2500);
  const command = node("require('fs').writeFileSync('made.txt','x')"); let saved = null;
  const frames = await r.send('a', `SCRIPT:call ${shell} ${JSON.stringify({ command, description: 'Make it' })}`, f => {
    if (f.type === 'agent-tool' && f.tool.state === 'done') saved ??= wait(400).then(() => writeFileSync(join(r.ws, 'notes.txt'), 'mine, saved by hand\n'));
  });
  assert.equal(frames.at(-1).type, 'done'); await saved;
  assert.deepEqual([...new Set(frames.filter(f => f.type === 'deliverable').map(f => f.path))], ['made.txt']);
  // A list of steps is no work on files: a new file that he makes then is not the assistant's.
  let own = null; const steps = await r.send('a', `SCRIPT:multi ${JSON.stringify({ calls: [['write', { file_path: 'steps.md', content: 'a' }], ['todo_write', { todos: [{ content: 'x', status: 'pending' }] }]], say: 'ok' })}`, f => { if (f.type === 'agent-tool' && f.tool.name === 'todo_write' && f.tool.state === 'done') own ??= r.put('own.txt') ?? true; });
  assert.ok(own); assert.deepEqual(made(steps), ['created steps.md']);
  // One file under two spellings is one file in the line above the group.
  const twice = await r.send('a', `SCRIPT:multi ${JSON.stringify({ calls: [['write', { file_path: join(r.ws, 'one.md'), content: 'a' }], ['write', { file_path: 'one.md', content: 'b' }]], say: 'ok' })}`);
  assert.deepEqual(twice.filter(f => f.type === 'activity-group').at(-1).counts, { edit: 1 });
});

test('a file that the person deletes while the card waits for his yes is not named as deleted by the command', { skip, timeout: 120_000 }, async t => {
  const m = await played(t), files = ['mine.txt', 'other.txt'].map(f => join(m.ws, f)); for (const f of files) writeFileSync(f, 'x\n'); await wait(2500);
  let cards = 0, yes = null; const r = await m.turn([{ calls: [['write', { file_path: 'new.txt', content: 'x' }]] }, { calls: [[shell, { command: shell === 'pwsh' ? 'Remove-Item other.txt' : 'rm other.txt', description: 'Delete it' }]] }], { mode: 'manual', onFrame: f => {
    if (f.type !== 'agent-tool' || f.tool.state !== 'proposed') return;
    const second = ++cards === 2; if (second) rmSync(files[0]);
    yes = wait(second ? 2500 : 0).then(() => m.bridge.approve({ chatId: 'chat', callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: 'approve' }));
  } });
  await yes; assert.equal(cards, 2); assert.ok(!existsSync(files[1])); assert.deepEqual(made(r.frames), ['created new.txt', 'deleted other.txt']);
});

test('the folder is searched after each command; one that is too big for the first look only once, at the end of the turn', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t), make = name => [shell, { command: node(`require('fs').writeFileSync('${name}','x')`), description: 'Make it' }];
  const run = async names => {
    const frames = await r.send('a', `SCRIPT:multi ${JSON.stringify({ calls: names.map(make), say: 'ok' })}`);
    assert.deepEqual(made(frames), names.map(n => 'created ' + n));
    const last = frames.findLastIndex(f => f.type === 'agent-tool' && f.tool.state === 'done');
    return frames.slice(0, last).filter(f => f.type === 'deliverable').length;
  };
  assert.ok(await run(['a.txt', 'b.txt']) >= 1, 'a file is shown before the last command ends');
  mkdirSync(join(r.ws, 'many')); for (let i = 0; i < 4001; i++) writeFileSync(join(r.ws, 'many', i + '.txt'), '');
  await wait(2500);   // what is that new counts as made in the turn
  assert.equal(await run(['c.txt', 'd.txt']), 0, 'no search between the commands');
});

test('a file that a background command writes after its turn is listed by the turn that follows', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t);
  const command = node("setTimeout(()=>require('fs').writeFileSync('late.txt','ok'),4000)");
  const first = await r.send('a', `SCRIPT:call ${shell} ${JSON.stringify({ command, description: 'Build', run_in_background: true })}`);
  assert.equal(existsSync(join(r.ws, 'late.txt')), false); assert.equal(first.filter(f => f.type === 'deliverable').length, 0);
  await until(() => r.wakes.length); await until(() => !r.bridge.isRunning('a'));
  const frames = []; await r.bridge.attach({ chatId: 'a', requestId: r.wakes[0], onFrame: f => frames.push(f) });
  assert.deepEqual(frames.flatMap(f => f.type === 'resync' ? (f.deliverables ?? []).map(d => d.path) : f.type === 'deliverable' ? [f.path] : []), ['late.txt']);
});

test('a background command that ends while the assistant answers the next message: its file is listed there, the person\'s is not', { skip, timeout: 200_000 }, async t => {
  const r = await rig(t);
  writeFileSync(join(r.ws, 'old.txt'), 'old\n');
  await r.send('a', `SCRIPT:call ${shell} ${JSON.stringify(onGo('mid.txt'))}`);
  // The answer lasts until the end of the command has arrived, then Stop ends it: a slow PC changes nothing.
  let ended = null;
  const second = await r.send('a', 'SCRIPT:slow 4000', f => {
    if (f.type !== 'delta' || ended) return;
    writeFileSync(join(r.dir, 'go'), '');
    if (!r.bridge._debug().chats.get('a').turn.jobs.size) ended = r.bridge.stop('a');
  });
  assert.deepEqual(made(second), ['created mid.txt']); assert.equal(r.wakes.length, 0);
  const third = await r.send('a', `SCRIPT:call ${shell} ${JSON.stringify({ command: node("require('fs').unlinkSync('old.txt')"), description: 'Delete' })}`);
  assert.deepEqual(made(third), ['deleted old.txt']);
});

test('a background command that works through a whole other turn: all its files are listed at its end, those of the other turn are not', { skip, timeout: 200_000 }, async t => {
  // The first file too waits for a sign: on a quick PC it would be there before the first turn ends, and be its result.
  const r = await rig(t), command = onGo('late.txt', "const s=setInterval(()=>{if(fs.existsSync('../first')){clearInterval(s);fs.writeFileSync('early.txt','ok')}},100);");
  await r.send('a', `SCRIPT:call ${shell} ${JSON.stringify(command)}`);
  writeFileSync(join(r.dir, 'first'), ''); await until(() => existsSync(join(r.ws, 'early.txt')));
  const second = await r.send('a', `SCRIPT:call write ${JSON.stringify({ file_path: join(r.ws, 'other.md'), content: 'x\n' })}`);
  assert.deepEqual(second.filter(f => f.type === 'deliverable').map(f => f.path), ['other.md']);
  writeFileSync(join(r.dir, 'go'), '');
  await until(() => r.wakes.length); await until(() => !r.bridge.isRunning('a'));
  const frames = []; await r.bridge.attach({ chatId: 'a', requestId: r.wakes[0], onFrame: f => frames.push(f) });
  assert.deepEqual(frames.flatMap(f => f.type === 'resync' ? (f.deliverables ?? []).map(d => d.path) : []).sort(), ['early.txt', 'late.txt']);
});

test('rules that are too long for the model are named once, and again after they were changed', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t), home = join(r.dir, 'data', 'agent', 'home'), rules = n => writeFileSync(join(home, 'person-rules.md'), 'Keep it simple and short.\n'.repeat(n));
  const told = frames => frames.filter(f => f.noteReason === 'rules-cut');
  mkdirSync(home, { recursive: true }); rules(100);
  assert.equal(told(await r.send('a', 'SCRIPT:echo one')).length, 0, 'short rules are read whole');
  rules(1500);
  const [note, ...more] = told(await r.send('a', 'SCRIPT:echo two'));
  assert.match(note?.text, /^Your own rules are too long for this model\. It reads the first 16,\d{3} of 38,999 characters/); assert.equal(more.length, 0);
  assert.equal(told(await r.send('a', 'SCRIPT:echo three')).length, 0); assert.equal(told(await r.send('b', 'SCRIPT:echo four')).length, 0);
  rules(1600);
  assert.equal(told(await r.send('b', 'SCRIPT:echo five')).length, 1);
});

test('an AGENTS.md of the project that is cut for a small window is named once, and one that is left out too', { skip, timeout: 120_000 }, async t => {
  const r = await rig(t, {}, {}, 24576), told = frames => frames.filter(f => f.noteReason === 'rules-cut'), file = n => writeFileSync(join(r.ws, 'AGENTS.md'), 'Keep it simple and short.\n'.repeat(n));
  file(100); assert.equal(told(await r.send('a', 'SCRIPT:echo one')).length, 0, 'a short one is read whole');
  file(1500); const [note, ...more] = told(await r.send('b', 'SCRIPT:echo two'));
  assert.match(note?.text, /^The rules in AGENTS\.md are too long for this model\. It reads the first 11,\d{3} of 39,000 characters/); assert.equal(more.length, 0);
  for (const chat of ['b', 'c']) assert.equal(told(await r.send(chat, 'SCRIPT:echo three')).length, 0, chat);
  file(300); writeFileSync(join(r.ws, 'AGENTS.local.md'), 'Write short words.\n'.repeat(400)); const [left] = told(await r.send('d', 'SCRIPT:echo four'));
  assert.match(left?.text, /^The rules in AGENTS\.md are too long .* the first 0 of 7,800 characters/, 'the first file is left out for the second');
  const repo = join(r.ws, 'repo'), sub = join(repo, 'packages', 'shop'); for (const d of [sub, join(repo, '.git')]) mkdirSync(d, { recursive: true });
  writeFileSync(join(repo, 'AGENTS.md'), 'Keep it simple and short.\n'.repeat(301)); writeFileSync(join(sub, 'AGENTS.md'), 'Write short words.\n'.repeat(400));
  assert.match(told(await r.send('e', 'SCRIPT:echo five', undefined, { folder: sub }))[0]?.text, /^The rules in AGENTS\.md .* 0 of 7,826 characters/, 'the file at the top of the repository is left out for the one in the folder of the chat');
});

test('an AGENTS.md that becomes too long while the chat goes on, or lies in a folder that is met during the work, is named once, on a line of its own', { skip, timeout: 120_000 }, async t => {
  const m = await played(t, { context: 24576 }), told = r => r.frames.filter(f => f.noteReason === 'rules-cut'), write = (n, ...at) => writeFileSync(join(m.ws, ...at, 'AGENTS.md'), 'Keep it simple and short.\n'.repeat(n));
  write(100); assert.equal(told(await m.turn([{ text: 'One.' }])).length, 0);
  write(1500); assert.match(told(await m.turn([{ text: 'Two.' }])).map(f => f.text).join('|'), /^The rules in AGENTS\.md are too long [^|]*$/);
  write(1501); assert.equal(told(await m.turn([{ text: 'Three.' }])).length, 0, 'a line more is no news');
  mkdirSync(join(m.ws, 'sub')); write(1500, 'sub'); writeFileSync(join(m.ws, 'sub', 'x.txt'), 'hello\n');
  const r = await m.turn([{ text: 'I look at it.', calls: [['read', { file_path: 'sub/x.txt' }]] }, { text: 'It says hello.' }]);
  assert.match(r.words, /^I look at it\.\n\nThe rules in sub[\\/]AGENTS\.md are too long [^\n]*\n\n+It says hello\.$/);
});
