// workspace_search: many changed files, a search in one folder, Stop during the first index, an index file that is no database. Big projects: workspace-index-big.test.mjs.
import './helpers/isolate-profile.mjs';
import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';

function rig(t) {
  const dir = mkdtempSync(join(tmpdir(), 'index-work-')), ws = join(dir, 'ws'), open = [];
  mkdirSync(ws); t.after(() => { for (const m of open) m.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  return { ws, put: (name, text) => { mkdirSync(dirname(join(ws, name)), { recursive: true }); writeFileSync(join(ws, name), text); },
    manager: () => { const m = createWorkspaceIndexManager({ dataDir: join(dir, 'data') }); open.push(m); return m; },
    db: () => { const d = join(dir, 'data/memory/workspaces'); return join(d, readdirSync(d).find(n => n.endsWith('.db'))); } };
}

test('after a branch switch the changed files are read about as fast as the first time', t => {
  const r = rig(t), write = word => { for (let f = 0; f < 100; f++) r.put(`src/f${f}.js`, Array.from({ length: 1560 }, (_, i) => (i % 39 ? '' : `${word}(${i});`)).join('\n')); };
  const timed = () => { const m = r.manager(), from = performance.now(), stats = m.syncWorkspace(r.ws), ms = performance.now() - from; m.close(); return { ...stats, ms }; };
  write('before'); const first = timed(); assert.ok(first.totalChunks >= 4000, String(first.totalChunks));
  write('afterwards'); const again = timed(); assert.equal(again.updatedFiles, 100);
  // Reading a changed file also takes its old rows out. When each of them is looked for in the whole table, this takes many times as long.
  assert.ok(again.ms < first.ms * 4 + 1000, `first ${Math.round(first.ms)} ms, then ${Math.round(again.ms)} ms`);
});

test('a search limited to one folder finds the file with the exact word, and "_" is no wildcard', t => {
  const r = rig(t), m = r.manager(), find = (query, pathFilter) => m.searchWorkspace({ workspacePath: r.ws, query, pathFilter }).results.map(x => x.file);
  for (let i = 0; i < 100; i++) r.put(`lib/m${i}.js`, 'retry();\nretry();\nretry();\n');
  for (let i = 0; i < 90; i++) r.put(`tools/deep/other${i}.js`, `reply(${i});\n`);
  r.put('tools/deep/target.js', Array.from({ length: 40 }, (_, i) => `const ${'abcdefghijklmnopqrstuvwxyz'[i % 26]}${(i * 7919).toString(36)}Zone = compute${(i * 104729).toString(36)}(${i});`).join('\n') + '\nif (failed) retry();\n');
  for (let i = 0; i < 30; i++) r.put(`lib/names${i}.js`, 'function parseOrder() {}\n');
  r.put('zz/names.js', 'function parseOrder() {}\n');
  r.put('my_mod/a.js', 'function alpha() {}\n'); r.put('myXmod/b.js', 'function alpha() {}\n');
  assert.equal(find('retry', 'tools/deep')[0], 'tools/deep/target.js');
  assert.deepEqual(find('parseOrder', 'zz/'), ['zz/names.js']);
  assert.deepEqual(find('alpha', 'my_mod'), ['my_mod/a.js']);
});

test('an index file that is no database is built again by the next search', t => {
  const r = rig(t), find = () => { const m = r.manager(); try { return m.searchWorkspace({ workspacePath: r.ws, query: 'alpha' }).results[0]?.file; } finally { m.close(); } };
  r.put('a.js', 'function alpha() {}\n'); assert.equal(find(), 'a.js');
  writeFileSync(r.db(), Buffer.alloc(8192, 7));
  assert.equal(find(), 'a.js'); assert.equal(find(), 'a.js');
});

test('a first index that was stopped goes on where it was', t => {
  const r = rig(t), m = r.manager(); for (let i = 0; i < 60; i++) r.put(`f${i}.js`, `function alpha${i}() {}\n`);
  mock.timers.enable({ apis: ['Date'], now: Date.now() }); t.after(() => mock.timers.reset());
  let steps = 0;   // each step costs 300 ms of a clock that only this test moves
  assert.throws(() => m.syncWorkspace(r.ws, { cancelled: () => { mock.timers.tick(300); return ++steps > 40; } }), /cancelled/);
  const { updatedFiles, indexedFiles } = m.syncWorkspace(r.ws);
  assert.equal(indexedFiles, 60); assert.ok(updatedFiles > 0 && updatedFiles < 40, `${updatedFiles} of 60 files were left`);
});

test('Stop reaches the host: the tool server lets go of a search that the Harness cancels', { timeout: 30_000 }, async t => {
  const server = http.createServer(); server.listen(0, '127.0.0.1'); await once(server, 'listening');
  const child = spawn(process.execPath, [join(import.meta.dirname, '../server/agent/strata-memory-mcp.mjs')], { stdio: ['pipe', 'ignore', 'ignore'], windowsHide: true, env: { ...process.env, STRATA_MEMORY_API: `http://127.0.0.1:${server.address().port}`, STRATA_MEMORY_TOKEN: 'x' } });
  t.after(() => { child.kill(); server.closeAllConnections(); server.close(); });
  const say = message => child.stdin.write(JSON.stringify({ jsonrpc: '2.0', ...message }) + '\n');
  const closed = new Set(), ask = async id => { say({ id, method: 'tools/call', params: { name: 'workspace_search', arguments: { query: 'x' } } }); const [, res] = await once(server, 'request'); res.on('close', () => closed.add(id)); return res; };
  await ask(1); const second = await ask(2);
  say({ method: 'notifications/cancelled', params: { requestId: 2 } });
  await Promise.race([once(second, 'close'), new Promise(done => setTimeout(done, 3000))]);
  assert.deepEqual([...closed], [2], 'only the cancelled one');
});
