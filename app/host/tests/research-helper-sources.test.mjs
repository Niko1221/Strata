/** A research answer: a page that a helper opened for it counts as opened, one that it could not open or opened for an earlier answer does not. The model is scripted, a local proxy plays the web. */
import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { ChildProjector } from '../server/agent/children.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;
const text = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' ');
const listen = s => new Promise(ok => s.listen(0, '127.0.0.1', () => ok(`http://127.0.0.1:${s.address().port}`)));
const PAGES = ['http://a.example/one', 'http://b.example/two', 'http://c.example/gone'];

/**
 * The assistant hands the reading to a helper, the helper fetches PAGES one after the other, then the answer is written.
 * A topic with ASK goes to the same helper as a message: with "ASK one" it fetches the second page again, with "ASK none" it opens nothing.
 */
function reply(messages) {
  const after = words => { const at = messages.findLastIndex(m => m.role === 'user' && words.test(text(m))); return { said: text(messages[at]), results: messages.slice(at + 1).filter(m => m.role === 'tool').length }; };
  if (!messages.some(m => m.role === 'user' && /Research task:/.test(text(m)))) {
    const { said, results } = after(/READER|ASK/), ask = /ASK (one|none)/.exec(said)?.[1];
    const todo = ask === 'one' ? [PAGES[1]] : ask ? [] : PAGES;
    return results < todo.length ? ['web_fetch', { url: todo[results] }] : 'I read the pages.';
  }
  const { said, results } = after(/Research task:|You have not opened enough|Now write the final answer/);
  if (/Now write/.test(said)) return `## Summary\nReal fact [1].\n## Sources\n${PAGES.map((u, i) => `${i + 1}. Page ${i + 1} - ${u}`).join('\n')}`;
  if (results || !/Research task:/.test(said)) return 'Notes.';
  const ask = /ASK (?:one|none)/.exec(said)?.[0];
  if (!ask) return ['subagent', { description: 'Reader', prompt: 'READER read the pages' }];
  return ['send_message', { agent_id: /started subagent ([0-9a-f-]{36})/i.exec(messages.map(text).join('\n'))?.[1], message: ask }];
}

/** A bridge with the scripted model and the web. `research(line)` runs one /research turn and says what it opened, asked and answered. */
async function rig(t) {
  let prompts = [], opened = [], n = 0, scene = '';
  const model = http.createServer(async (q, r) => {
    let raw = ''; for await (const c of q) raw += c;
    if (q.method === 'GET') { r.setHeader('content-type', 'application/json'); return r.end('{"object":"list","data":[{"id":"m","object":"model"}]}'); }
    if (!q.url.endsWith('/chat/completions')) { r.statusCode = 404; return r.end('{}'); }
    const body = JSON.parse(raw), id = `c${++n}`; let out = body.tools?.length ? reply(body.messages) : 'Title';
    if (scene === 'www' && typeof out === 'string') out = out.replace('//a.example/one', '//www.a.example/one?utm_source=news');
    prompts.push(text(body.messages.findLast(m => m.role === 'user')));
    if (scene === 'no credit' && body.tools?.length) { r.writeHead(402, { 'content-type': 'application/json' }); return r.end('{"error":{"message":"This request requires more credits.","code":402}}'); }
    r.writeHead(200, { 'content-type': 'text/event-stream' });
    const send = (choices, more = {}) => r.write(`data: ${JSON.stringify({ id, object: 'chat.completion.chunk', created: 0, model: 'm', choices, ...more })}\n\n`);
    if (typeof out === 'string') send([{ index: 0, delta: { role: 'assistant', content: out } }]);
    else send([{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: `t${n}`, type: 'function', function: { name: out[0], arguments: JSON.stringify(out[1]) } }] } }]);
    send([{ index: 0, delta: {}, finish_reason: typeof out === 'string' ? 'stop' : 'tool_calls' }]);
    send([], { usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110 } });
    r.end('data: [DONE]\n\n');
  });
  const web = http.createServer((q, r) => {
    opened.push(q.url);
    r.writeHead(q.url.endsWith('/gone') ? 404 : 200, { 'content-type': 'text/html; charset=utf-8' });
    if (scene === 'empty' && /b\.example/.test(q.url)) return r.end('');
    if (scene === 'script' && /b\.example/.test(q.url)) return r.end('<title>App</title><div id=root></div><script src=/app.js></script>');
    r.end(`<html><body><h1>Page</h1><p>${'A real fact with enough words to read. '.repeat(20)}</p></body></html>`);
  });
  const baseUrl = `${await listen(model)}/v1`, proxy = await listen(web);
  const before = process.env.HTTP_PROXY; process.env.HTTP_PROXY = proxy;   // the gateway takes its proxy from the process
  const dir = mkdtempSync(join(tmpdir(), 'strata-research-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl, modelId: 'm', context: 32768, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 180_000, searchMock: 'limited' });
  t.after(async () => {
    await bridge.close();
    for (const s of [model, web]) { s.closeAllConnections(); await new Promise(ok => s.close(ok)); }
    if (before === undefined) delete process.env.HTTP_PROXY; else process.env.HTTP_PROXY = before;
    try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* the Harness sandbox leaves access entries */ }
  });
  return async (line, now = '') => {
    const out = []; prompts = []; opened = []; scene = now;
    await bridge.researchCommand({ chatId: 'c', workspacePath: ws, mode: 'bypass', line, onFrame: f => out.push(f) });
    return { opened, sources: out.find(f => f.type === 'research')?.sources.map(s => s.opened !== false), words: out.filter(f => f.type === 'delta').map(f => f.text).join(''), asked: prompts, end: out.at(-1),
      sentBack: prompts.some(p => p.includes('You have not opened enough pages')) };
  };
}

test('/research: the pages a helper opened for this answer are sources that were opened, a missing page and those it opened for an earlier answer are not', { skip }, async t => {
  const research = await rig(t);
  const first = await research('heat pumps');
  assert.deepEqual(first.opened, PAGES, 'the helper asked for each page once');
  assert.deepEqual(first.sources, [true, true, false]);
  assert.doesNotMatch(first.words, /did not open any page/);
  assert.match(first.words, /Listed above but not opened by me: http:\/\/c\.example\/gone$/);
  assert.ok(!first.sentBack, 'no needless second round');
  // The same helper is asked again in a later turn.
  const none = await research('ASK none');
  assert.deepEqual(none.opened, []);
  assert.deepEqual(none.sources, [false, false, false]);
  assert.ok(none.sentBack, 'sent back once, because no page was opened');
  assert.match(none.words, /I did not open any page for this answer, so nothing in it is confirmed\.$/);
  const one = await research('ASK one');
  assert.deepEqual(one.sources, [false, true, false], 'the page the same helper opened now counts');
  assert.match(one.words, /Listed above but not opened by me: http:\/\/a\.example\/one, http:\/\/c\.example\/gone$/);
});

test('/research: a page is the same with and without www. and a tracking addition, and an empty page or one that needs its scripts is no source that was read', { skip }, async t => {
  const research = await rig(t), www = await research('heat pumps', 'www');
  assert.match(www.words, /Listed above but not opened by me: http:\/\/c\.example\/gone$/);
  for (const scene of ['empty', 'script']) {
    const { sources, sentBack } = await research('heat pumps', scene);
    assert.deepEqual(sources, [true, false, false], scene);
    assert.ok(sentBack, 'one page with words is not enough');
  }
});

test('/research: when the model server refuses, no next phase asks it again and nothing is said about sources', { skip }, async t => {
  const refused = await (await rig(t))('heat pumps', 'no credit');
  assert.equal(refused.asked.length, 1);
  assert.equal(refused.words, ''); assert.match(refused.end.message, /no credit left/);
});

test('a helper keeps the answer of a page it opened, and no other result', () => {
  const cp = new ChildProjector({ id: 'h' });
  const run = (callId, name, answer) => {
    cp.consume({ type: 'event', event: { type: 'tool/call', seq: 1, time: 1, data: { callId, name, arguments: '{"url":"http://a.example/"}' } } });
    cp.consume({ type: 'event', event: { type: 'tool/result', seq: 2, time: 2, data: { message: { toolCallId: callId, content: [{ type: 'text', text: answer }] } } } });
    return cp.tools.get(callId).card.result;
  };
  assert.equal(run('1', 'web_fetch', 'Fetched http://a.example/ (HTTP 200)'), 'Fetched http://a.example/ (HTTP 200)');
  assert.equal(run('2', 'mcp__browser__browser_navigate', 'Page: chrome-error://chromewebdata/'), 'Page: chrome-error://chromewebdata/', 'a page that failed in the browser is known as failed');
  assert.equal(run('3', 'read', 'a long file'), undefined);
});
