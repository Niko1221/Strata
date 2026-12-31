// What went wrong in a played day of coding, through the real host and the staged Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { played, shell, skip } from './helpers/played-model.mjs';

const live = { skip, timeout: 120_000 }, win = process.platform === 'win32', sleep = ms => new Promise(r => setTimeout(r, ms));
const until = async (check, ms) => { for (const end = Date.now() + ms; !check() && Date.now() < end; ) await sleep(50); return check(); };

test('a program that a command started for the person outlives the rest of the assistant, which comes when the program has ended', live, async t => {
  const r = await played(t, { idleMs: 1500 }), at = name => join(r.ws, name), rests = () => !r.bridge.status().runtime;
  writeFileSync(at('editor.cjs'), `const fs = require('fs'); fs.writeFileSync('editor.pid', String(process.pid)); setInterval(() => { if (fs.existsSync('close')) process.exit(); }, 100); setTimeout(() => process.exit(), 60000);`);
  const node = win ? `Start-Process -FilePath '${process.execPath}' -ArgumentList editor.cjs -WindowStyle Hidden` : `nohup '${process.execPath}' editor.cjs >/dev/null 2>&1 &`;
  await r.turn([{ calls: [[shell, { description: 'Start the editor', command: node }]] }, { text: 'Your editor is started.' }]);
  assert.ok(await until(() => existsSync(at('editor.pid')) && readFileSync(at('editor.pid'), 'utf8'), 10_000));
  const lives = () => { try { return process.kill(Number(readFileSync(at('editor.pid'), 'utf8')), 0); } catch { return false; } };
  assert.ok(!await until(() => rests() || !lives(), 5000), 'the assistant rested, or the editor is gone');
  writeFileSync(at('close'), ''); assert.ok(await until(rests, 10_000), 'nothing runs any more, and the assistant does not rest');
});

for (const [context, count, lines] of [[32768, 8, 350], [65536, 8, 350], [65536, 16, 350], [131072, 30, 350]]) test(`${count} files read in one reply fit a window of ${context}: the model sees all of them at once`, live, async t => {
  const r = await played(t, { context }), names = Array.from({ length: count }, (_, i) => `part${i}.js`);
  for (const [i, name] of names.entries()) writeFileSync(join(r.ws, name), Array.from({ length: lines }, (_, n) => `export function handler${n}(request, reply) { return reply.send({ id: request.params.id, total: ${n} * ${i} }); }`).join('\n'));
  let seen; const x = await r.turn([{ calls: names.map(name => ['read', { file_path: name }]) }, body => { seen = body; return { text: 'I have read them.' }; }], { message: 'Read all the parts.' });
  const results = seen.messages.filter(m => m.role === 'tool').map(m => typeof m.content === 'string' ? m.content : m.content.map(p => p.text ?? '').join(''));
  assert.equal(results.length, count); for (const [i, text] of results.entries()) assert.match(text, new RegExp(`part${i}\\.js[^]*\\n1: export function handler0`), names[i]);
  const { countTokens } = await import('../server/agent/context-budget.mjs'), size = countTokens(JSON.stringify(seen.messages)) + countTokens(JSON.stringify(seen.tools));
  assert.ok(size < context * 0.8, `the request has ${size} tokens`); assert.equal(x.words, 'I have read them.');
});

test('the file changes while its card is open: the yes counts no more, and the model reads why instead of a refusal by the person', live, async t => {
  const r = await played(t), file = join(r.ws, 'notes.txt'); writeFileSync(file, 'first');
  const x = await r.turn([{ calls: [['read', { file_path: 'notes.txt' }]] }, { calls: [['write', { file_path: 'notes.txt', content: 'by the assistant' }]] }, { text: 'It changed meanwhile.' }],
    { mode: 'manual', answer: 'approve', onFrame: f => { if (f.type === 'agent-tool' && f.tool.state === 'proposed') writeFileSync(file, 'by the person'); } });
  assert.equal(readFileSync(file, 'utf8'), 'by the person'); assert.match(x.frames.find(f => f.type === 'test-error').message, /file or folder changed/);
  assert.match(x.results.at(-1), /^Error: The person said yes, but the file or folder had changed .* Read it again/); assert.equal(x.cards.at(-1).result, 'Cancelled. Nothing ran.');
  const no = await r.turn([{ calls: [['write', { file_path: 'other.txt', content: 'x' }]] }, { text: 'Fine.' }], { mode: 'manual', answer: 'deny' });
  assert.match(no.results.at(-1), /the user rejected tool "write"/); assert.ok(!existsSync(join(r.ws, 'other.txt')));
});

test('a tool server that cannot be started is named once to the page, and the chat works without it', live, async t => {
  const { createAgentTools } = await import('../server/agent/tools-settings.mjs'); let saved = {}, settings;
  const r = await played(t, { tools: () => settings.profileView() }); settings = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: r.dir });
  settings.addCustom({ name: 'jira', about: 'Tickets', kind: 'server', address: 'program-that-is-not-here', args: [] });
  const x = await r.turn([{ text: 'Hello.' }]); assert.equal(x.words, 'Hello.');
  assert.match(x.frames.filter(f => f.type === 'notice').map(f => f.message).join(), /^These tool servers cannot be reached, so the assistant works without them: jira\./);
});
