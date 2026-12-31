// The rules of the modes, played with the real Harness and a scripted model: what Read only tells the model and lets out, how a turn with a workflow ends,
// and a helper that would have to ask while its chat rests.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { played, shell, skip } from './helpers/played-model.mjs';

const textOf = m => typeof m.content === 'string' ? m.content : (m.content ?? []).map(p => p.text ?? '').join('');
const until = async (fn, ms) => { for (const end = Date.now() + ms; Date.now() < end; await new Promise(r => setTimeout(r, 50))) if (fn()) return true; return false; };

test('Read only: the first request names the mode, and no command reaches a server, not even the app itself', { skip, timeout: 120_000 }, async t => {
  const r = await played(t), got = [];
  const app = createServer((q, s) => { got.push(`${q.method} ${q.url}`); q.resume(); s.end('{}'); }); await new Promise(ok => app.listen(0, '127.0.0.1', ok)); t.after(() => { app.closeAllConnections(); app.close(); });
  const send = (path, method = 'POST') => { const url = `http://127.0.0.1:${app.address().port}${path}`; return [shell, { description: 'Look', command: shell === 'pwsh' ? `Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 -Uri ${url} -Method ${method}${method === 'POST' ? ' -Body x' : ''}` : `curl -s -m 5 -X ${method} ${url}` }]; };
  const mode = body => textOf(body.messages.findLast(m => /This chat is in Read only mode/.test(textOf(m))) ?? { content: '' });
  const plan = await r.turn([{ calls: ['/api/chat/mode', '/api/chat/stream', '/api/chat/approval', '/upload'].map(p => send(p)).concat([send('/items/1', 'DELETE')]) }], { mode: 'plan' });
  assert.deepEqual(got, []); assert.equal(plan.asked, 0);
  assert.match(mode(plan.sent[0]), /changes nothing, and nobody is asked/, 'the model knows the mode before its first step');
  assert.equal(plan.results.length, 5); for (const result of plan.results) assert.match(result, /Read only mode/, 'and reads the reason of each refusal');
  const other = await r.turn([], { mode: 'manual', chatId: 'other' });
  assert.equal(mode(other.sent[0]), '', 'a chat in Manual is not told so');
});

test('a workflow with a helper: the turn ends right after its last words', { skip, timeout: 120_000 }, async t => {
  const r = await played(t); let last = 0, end = 0;
  const { words, cards } = await r.turn([{ calls: [['workflow', { script: `return await agent('Say hello');`, meta: { name: 'greet', description: 'One helper' } }]] }, { text: 'Hello from the helper.' }, { text: 'The workflow is done.' }],
    { onFrame: f => { if (f.type === 'delta') last = Date.now(); if (f.type === 'done') end = Date.now(); } });
  assert.match(words, /The workflow is done\./); assert.match(cards.find(c => c.name === 'workflow').result, /Hello from the helper/);
  assert.ok(end - last < 3000, `the chat stayed busy for ${end - last} ms`);
});

test('a helper that needs a yes while its chat rests is refused at once, and nothing waits', { skip, timeout: 120_000 }, async t => {
  const r = await played(t); let read = '';
  const play = body => {
    const users = body.messages.filter(m => m.role === 'user').map(textOf).join('\n'), results = body.messages.filter(m => m.role === 'tool').map(textOf);
    if (!users.includes('HELPER-JOB') || users.includes('Start a helper')) return results.length ? { text: 'Noted.' } : { calls: [['subagent', { description: 'Writer', prompt: 'HELPER-JOB: say hello' }]] };
    if (!users.includes('WRITE-IT')) return { text: 'Hello.' };
    if (!results.length) return { calls: [['write', { file_path: join(r.ws, 'idle.txt'), content: 'x' }]] };
    read = results.at(-1); return { text: 'I could not write the file.' };
  };
  const { frames } = await r.turn(Array(12).fill(play), { mode: 'manual', message: 'Start a helper.' }), id = frames.find(f => f.type === 'agent').agent.id;
  await r.bridge.messageHelper({ chatId: 'chat', helperId: id, text: 'WRITE-IT now' });
  assert.ok(await until(() => read, 15_000), 'the helper is answered: ' + JSON.stringify(r.bridge.pendingAll()));
  assert.match(read, /reject|denied|not allowed|nobody/i);
  assert.ok(await until(() => r.bridge.helperState('chat', id)?.status === 'completed', 10_000), r.bridge.helperState('chat', id)?.status);
  assert.deepEqual([existsSync(join(r.ws, 'idle.txt')), r.bridge.status().pendingApprovals], [false, 0]);
});
