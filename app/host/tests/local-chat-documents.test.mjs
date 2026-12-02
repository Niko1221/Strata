import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createMemoryDocumentStore } from '../server/memory-documents.mjs';
import { withLocalChatDocuments } from '../server/local-chat-documents.mjs';
import { createLlmProxy } from '../server/agent/llm-shape.mjs';

function profile(t) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-docs-chat-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return { dir, store: createMemoryDocumentStore({dataDir: dir}) };
}

test('local prompts reflect document edits and deletion; pictures and the saved conversation survive', t => {
  const { dir, store } = profile(t);
  const picture = { type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } };
  const messages = [{ role: 'system', content: 'Original' }, { role: 'user', content: [picture] }];
  const render = base => withLocalChatDocuments(dir, base, messages);
  const base = 'http://127.0.0.1:9999/v1';
  assert.equal(render(base), messages);
  const soul = store.put('SOUL.md', { content: '丁寧に', revision: null });
  let memory = store.put('MEMORY.md', { content: '📕'.repeat(4000) + 'truncated', revision: null });
  const active = render(base);
  assert.equal(active[0].content, '丁寧に');
  assert.ok(active[1].content[0].text.endsWith(JSON.stringify('📕'.repeat(4000))));
  assert.deepEqual(active[1].content[1], picture);
  assert.equal(render('http://192.0.2.1:9999/v1'), messages);
  assert.equal(render('https://example.com/v1'), messages);
  assert.deepEqual(messages[1].content, [picture]);
  memory = store.put('MEMORY.md', { content: 'edited', revision: memory.revision });
  assert.match(render(base)[1].content[0].text, /edited/);
  const blank = store.put('SOUL.md', { revision: soul.revision, content: '' });
  assert.equal(withLocalChatDocuments(dir, base, messages, { defaultPersona: 'App default' })[0].content, 'App default');
  store.remove('SOUL.md', { revision: blank.revision });
  assert.equal(render(base)[0].content, 'Original');
  store.remove('MEMORY.md', { revision: memory.revision });
  assert.equal(render(base), messages);
});

test('the local Agent forwarder sends profile context to the native model only', async t => {
  const { dir, store } = profile(t);
  store.put('SOUL.md', { content: 'Local persona', revision: null });
  store.put('MEMORY.md', { content: 'Private note', revision: null });
  const captured = [];
  const worker = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    captured.push(JSON.parse(Buffer.concat(chunks)));
    res.end('{}');
  });
  async function listen(server) {
    await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
    t.after(() => new Promise(resolve => server.close(resolve)));
    return 'http://127.0.0.1:' + server.address().port;
  }
  const target = await listen(worker) + '/v1';
  const forward = createLlmProxy({
    targetOf: () => target, samplingNow: () => null,
    applyChatDocuments: (base, messages, options) => withLocalChatDocuments(dir, base, messages, options),
  });
  const front = await listen(createServer((req, res) => forward(req, res, req.url.slice(1), '/v1/chat/completions')));
  const messages = [{role:'system', content:'Harness instructions'}, {role:'user', content:'Hello'}];
  for (const key of ['strata-local~s0', 'external~s0']) {
    const r = await fetch(front + '/' + key, { method:'POST', body: JSON.stringify({messages}) });
    assert.equal(r.status, 200);
    await r.text();
  }
  assert.match(captured[0].messages[0].content, /Harness instructions[\s\S]*Local persona/);
  assert.match(captured[0].messages[1].content, /Private note[\s\S]*Hello/);
  assert.deepEqual(captured[1].messages, messages);
});
