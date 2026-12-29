/** The whole way of one end: a command in the background of the real Harness, the real host process, the event stream, the cards of two real windows. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { skip, until } from './helpers/goals-rig.mjs';
import { openWindow, realHost } from './helpers/goals-page.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

test('a command in the background fails after its reply: both windows show it, and the host tells it to a page that asks', { skip, timeout: 110_000 }, async t => {
  const server = createServer(async (req, res) => {
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') return res.end(JSON.stringify({ object: 'list', data: [{ id: 'own', object: 'model' }] }));
    const { messages = [], tools } = JSON.parse(raw), first = tools?.length && !messages.some(m => m.role === 'tool');
    const win = process.platform === 'win32', command = (win ? '& ' : '') + `'${process.execPath}' -e "setTimeout(()=>process.exit(7),4000)"` + (win ? "; 'after'" : '');
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (delta, finish_reason = null) => res.write('data: ' + JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 0, model: 'own', choices: [{ index: 0, delta, finish_reason }] }) + '\n\n');
    send(first ? { role: 'assistant', content: '', tool_calls: [{ index: 0, id: 'c1', type: 'function', function: { name: win ? 'pwsh' : 'bash', arguments: JSON.stringify({ command, description: 'build', run_in_background: true }) } }] } : { role: 'assistant', content: 'Fine.' });
    send({}, first ? 'tool_calls' : 'stop'); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r)); t.after(() => { server.closeAllConnections(); server.close(); });
  const h = await realHost(t), saved = await h.api('/api/model-providers', { kind: 'custom', name: 'Own', baseUrl: `http://127.0.0.1:${server.address().port}/v1`, protocol: 'openai-chat', apiKey: 'k', models: [{ id: 'own', name: 'own', contextMax: 65536, reasoning: false, vision: false }] });
  const a = await openWindow('a', h.base); a.S.selectRemoteModel({ connectionId: (saved.connections ?? [saved.connection]).at(-1).id, modelId: 'own' });
  const id = a.S.newSession().id, card = w => w.chat(id)?.messages.flatMap(m => m.tools ?? [])[0]; a.S.setChatPreferences(id, { mode: 'bypass' });
  await a.S.sendMessage('build it', { target: id }); await a.S.flushSessions();
  const b = await openWindow('b', h.base); b.S.selectSession(id); await until(() => card(b), 'the second window has the chat');
  assert.deepEqual([a, b].map(w => !!card(w).background), [true, true], 'it runs');
  const told = []; for (const w of [a, b]) w.source.addEventListener('agent-card', e => told.push(JSON.parse(e.data)));   // not only by the question at the end of the next reply
  for (const w of [a, b]) await until(() => card(w).exit === 7, 'the end');
  assert.deepEqual(told.map(x => [x.chatId, x.exit]), [[id, 7], [id, 7]]);
  assert.deepEqual([card(a).verb, card(b).verb], ['The command failed', 'The command failed']);
  const { jobs, lost } = await h.api('/api/agent/pending?chatId=' + id);
  assert.deepEqual(Object.values(jobs).map(j => j.exit), [7]); assert.equal(lost.unsure, true);
});
