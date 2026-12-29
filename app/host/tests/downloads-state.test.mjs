import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { resolve } from 'node:path';

const code = await build({
  entryPoints: [resolve(import.meta.dirname, '../src/lib/files.ts')], bundle: true, write: false, platform: 'node', format: 'esm',
});
const { refreshDownloads, downloadAction, downloadDiagnostics, downloadIssue } = await import('data:text/javascript;base64,' + Buffer.from(code.outputFiles[0].text).toString('base64'));
const item = (id, state = 'running', percent = 45) => ({ id, state, percent, title: 'Model ' + id, files: [] });
const list = (...items) => Response.json({ items, active: items.length, worker: true });

test('simultaneous consumers share one request and unchanged snapshots retain identity', async t => {
  const request = t.mock.method(globalThis, 'fetch', async () => list(item('a'), item('b')));
  const first = refreshDownloads();
  assert.equal(first, refreshDownloads());
  const initial = await first;
  assert.equal(request.mock.callCount(), 1);
  assert.equal(await refreshDownloads(), initial);
  request.mock.mockImplementation(async () => list(item('a'), item('b', 'running', 46)));
  const changed = await refreshDownloads();
  assert.equal(changed.items[0], initial.items[0]);
  assert.notEqual(changed.items[1], initial.items[1]);
});

test('a late poll cannot revert a pause and double clicks do not send a second command', async t => {
  const previous = Promise.withResolvers();
  let requests = 0, posts = 0;
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    if (opts.method === 'POST') {
      posts++;
      assert.equal(url, '/api/native/downloads/a/pause');
      return Response.json({});
    }
    requests++;
    if (requests === 2) return previous.promise;
    return list(item('a', requests === 1 ? 'running' : 'paused'));
  });
  await refreshDownloads();
  const slow = refreshDownloads();
  await Promise.all([downloadAction('pause', 'a'), downloadAction('pause', 'a')]);
  previous.resolve(list(item('a')));
  const latest = await slow;
  assert.equal(requests, 3);
  assert.equal(posts, 1);
  assert.equal(latest.items[0].state, 'paused');
  assert.equal(latest.commands.size, 0);
});

test('action errors remain local through other actions, stale lists disable commands, and recovery clears obsolete errors', async t => {
  let failing = false, posts = 0, resumed = false;
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    if (opts.method === 'POST') {
      posts++;
      if (url.endsWith('a/pause')) return Response.json({ error: 'Pause refused.' }, { status: 409 });
      return Response.json({});
    }
    if (failing) throw new Error('Offline.');
    return list(item('a', resumed ? 'paused' : 'running'), item('b'));
  });
  await refreshDownloads();
  await downloadAction('pause', 'a');
  await downloadAction('pause', 'b');
  const current = await refreshDownloads();
  assert.equal(current.commands.get('a').error, 'Pause refused.');
  assert.equal(current.commands.has('b'), false);
  failing = true;
  const stale = await refreshDownloads();
  assert.equal(stale.status, 'error');
  assert.equal(stale.items, current.items);
  await downloadAction('pause', 'b');
  assert.equal(posts, 2);
  failing = false;
  resumed = true;
  const restored = await refreshDownloads();
  assert.equal(restored.status, 'ready');
  assert.equal(restored.commands.size, 0);
});

test('source changes apply only to an eligible paused or failed job and refresh file metadata', async t => {
  const posts = [];
  let source = 'auto', state = 'running';
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    if (opts.method === 'POST') {
      posts.push([url, JSON.parse(opts.body)]);
      source = 'modelscope';
      return Response.json({});
    }
    return list({...item('a/b', state),source,sources:['auto','modelscope'],files:[{source}]});
  });
  await refreshDownloads();
  await downloadAction('source','a/b','modelscope');
  assert.equal(posts.length,0);
  state = 'paused';
  await refreshDownloads();
  await downloadAction('source','a/b','huggingface');
  await downloadAction('source','a/b','https://invalid');
  await Promise.all([downloadAction('source','a/b','modelscope'),downloadAction('source','a/b','modelscope')]);
  assert.deepEqual(posts,[['/api/native/downloads/a%2Fb/source',{source:'modelscope'}]]);
  const next = await refreshDownloads();
  assert.equal(next.items[0].files[0].source,source);
});

test('shared diagnostics omit paths, job titles, URLs and provider secrets', () => {
  const failed = {...item('private','failed'),source:'https://private',error:'HTTP 404 https://private/token',
    files:[{name:'private', to:'/private/models',source:'modelscope', done_bytes:123}]};
  const text = downloadDiagnostics(failed);
  assert.doesNotMatch(text,/private|token/);
  assert.match(text,/404/);
  assert.match(text,/ModelScope/);
  assert.match(downloadIssue(failed.error),/proxy/);
  assert.match(downloadIssue('HTTP 429'),/Wait/);
  assert.match(downloadIssue('403'),/access/);
});
