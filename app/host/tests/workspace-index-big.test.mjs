// workspace_search in big projects: a damaged index is built again, a long first search answers from what is read, other folders do not wait.
import './helpers/isolate-profile.mjs';
import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import fs, { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';
import * as search from '../server/project-search.mjs';

function rig(t) {
  const dir = mkdtempSync(join(tmpdir(), 'index-big-')), ws = join(dir, 'ws'), data = join(dir, 'data'), open = [];
  mkdirSync(ws);
  t.after(async () => { for (const m of open) await m.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  return { dir, ws, data,
    put: (f, text) => { mkdirSync(dirname(join(dir, f)), { recursive: true }); writeFileSync(join(dir, f), text); },
    manager: () => { const m = createWorkspaceIndexManager({ dataDir: data }); open.push(m); return m; },
    worker: options => { const m = search.projectSearch(data, options); open.push(m); return m; },
    db: () => { const d = join(data, 'memory/workspaces'); return join(d, readdirSync(d).find(n => n.endsWith('.db'))); } };
}

test('an index that is damaged inside the file is built again by the search that meets the damage', t => {
  const r = rig(t), find = () => { const m = r.manager(); try { return m.searchWorkspace({ workspacePath: r.ws, query: 'alpha7' }).results[0]?.file; } finally { m.close(); } };
  for (let i = 0; i < 150; i++) r.put(`ws/f${i}.js`, `function alpha${i}() {\n  return ${i};\n}\n` + `// words ${i} more\n`.repeat(20));
  assert.equal(find(), 'f7.js');
  const good = readFileSync(r.db());
  for (const from of [4096 * 2, Math.floor(good.length / 8192) * 4096]) {
    const bad = Buffer.from(good); bad.fill(7, from, from + 4096 * 8); writeFileSync(r.db(), bad);
    assert.equal(find(), 'f7.js', 'damage from byte ' + from); assert.equal(find(), 'f7.js');
  }
  // Only the word index is damaged: the search must not go on without it for ever.
  let db = new DatabaseSync(r.db()); db.enableDefensive?.(false);   /* on by default since Node 24.14: it refuses this write */ db.exec('UPDATE chunks_fts_data SET block = zeroblob(9) WHERE id > 10'); db.close();
  assert.equal(find(), 'f7.js');
  db = new DatabaseSync(r.db()); db.exec("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')"); db.close();
  // One page copied over another: SQLite reads it without an error, but the rows are those of another table.
  const sound = readFileSync(r.db());
  db = new DatabaseSync(r.db()); const root = name => (db.prepare('SELECT rootpage FROM sqlite_master WHERE name = ?').get(name).rootpage - 1) * 4096;
  const to = root('chunks'), others = ['symbols', 'chunks_fts_docsize'].map(n => [n, root(n)]); db.close();
  for (const [name, from] of others) {
    const bad = Buffer.from(sound); sound.copy(bad, to, from, from + 4096); writeFileSync(r.db(), bad);
    assert.equal(find(), 'f7.js', 'a page of ' + name); assert.equal(find(), 'f7.js');
  }
});

test('a damaged index that another program holds: the model reads what to do, and it heals when the file is free', { skip: process.platform !== 'win32' }, t => {
  const r = rig(t), find = () => { const m = r.manager(); try { return m.searchWorkspace({ workspacePath: r.ws, query: 'alpha7' }).results[0]?.file; } catch (e) { return e.message; } finally { m.close(); } };
  for (let i = 0; i < 150; i++) r.put(`ws/f${i}.js`, `function alpha${i}() {}\n` + `// words ${i} more\n`.repeat(20));
  assert.equal(find(), 'f7.js');
  const good = readFileSync(r.db()), holder = new DatabaseSync(r.db(), { readOnly: true }); holder.prepare('SELECT count(*) FROM files').get();
  try {
    for (const from of [0, 8192]) { const bad = Buffer.from(good); bad.fill(7, from, from + 4096 * 5); writeFileSync(r.db(), bad); assert.match(find(), /^The search index of this folder is damaged and could not be built again\. Use grep and glob here\.$/); }
  } finally { holder.close(); }
  assert.equal(find(), 'f7.js');
});

test('the way back to 0.2.1 stays open: its index file is never used, only cleared away, and clearing takes both', t => {
  const r = rig(t), folder = join(r.data, 'memory/workspaces'), find = () => { const m = r.manager(); try { return m.searchWorkspace({ workspacePath: r.ws, query: 'alpha' }).results[0]?.file; } finally { m.close(); } };
  r.put('ws/a.js', 'function alpha() {}\n'); assert.equal(find(), 'a.js');
  const [mine] = readdirSync(folder), old = join(folder, /^(ws_[0-9a-f]{16})_v\d+\.db$/.exec(mine)?.[1] + '.db');   // 0.2.1 calls it ws_<16 signs>.db
  // The first table of 0.2.1 that differs. With the new layout under this name its search says "no such column: chunk_id".
  const before = () => { const db = new DatabaseSync(old); db.exec('CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, rel_path, scope, body)'); db.prepare('SELECT chunk_id FROM chunks_fts').all(); db.close(); };
  before(); assert.equal(find(), 'a.js'); assert.deepEqual(readdirSync(folder), [mine], 'no waste is left'); before();
  const m = r.manager(); m.searchWorkspace({ workspacePath: r.ws, query: 'alpha' }); before();
  assert.equal(m.removeWorkspace(r.ws), true); assert.deepEqual(readdirSync(folder), []);
  before(); const open = new DatabaseSync(old); try { open.prepare('SELECT count(*) FROM chunks_fts').get(); assert.equal(find(), 'a.js', '0.2.1 is open: Windows does not let its file go'); } finally { open.close(); }
});

test('what is not in the index is named, folders first, with the way to it', t => {
  const r = rig(t), said = () => { const m = r.manager(); try { return search.searchText(m.searchWorkspace({ workspacePath: r.ws, query: 'alpha' })); } finally { m.close(); } };
  r.put('ws/a.js', 'function alpha() {}\n'); assert.doesNotMatch(said(), /Not in the index/);
  for (let i = 0; i < 4; i++) r.put(`ws/lib/big${i}.json`, 'x'.repeat(530_000));
  assert.match(said(), /^Found 1 .* Not in the index: lib\/big0\.json, lib\/big1\.json, lib\/big2\.json and more \(too big, unreadable, or too many files\)\. Use grep there\.\n/);
  const deep = Array.from({ length: 33 }, () => 'd').join('/'); r.put(`ws/${deep}/far.js`, 'function far() {}\n');
  assert.match(said(), new RegExp(`Not in the index: ${deep}, lib/big0\\.json, `));
});

test('a folder and a file that cannot be read are named, and a folder with more files than the index takes', t => {
  const r = rig(t), real = { readFileSync, readdirSync, statSync: fs.statSync }, fails = (name, part) => { fs[name] = (path, ...more) => { if (String(path).endsWith(part)) throw new Error('EACCES'); return real[name](path, ...more); }; syncBuiltinESMExports(); };
  const back = () => { Object.assign(fs, real); syncBuiltinESMExports(); }; t.after(back);
  const left = () => { const m = r.manager(); try { const { stats, results } = m.searchWorkspace({ workspacePath: r.ws, query: 'alpha' }); assert.equal(results[0].file, 'a.js'); return stats.left; } finally { m.close(); back(); } };
  r.put('ws/a.js', 'function alpha() {}\n'); r.put('ws/shut/b.js', 'function beta() {}\n'); r.put('ws/c.js', 'function gamma() {}\n');
  fails('readFileSync', 'c.js'); assert.deepEqual(left(), ['c.js']);
  fails('readdirSync', 'shut'); assert.deepEqual(left(), ['shut']);
  // 20,001 files that only the list of the folder knows: the last one is over the limit, reading the others fails.
  const many = Array.from({ length: 20_001 }, (_, i) => ({ name: `n${i}.js`, isDirectory: () => false, isFile: () => true }));
  fs.readdirSync = (path, ...more) => (String(path).endsWith('shut') ? many : real.readdirSync(path, ...more)); fs.statSync = (path, ...more) => (/n\d+\.js$/.test(path) ? { size: 9, mtimeMs: 1 } : real.statSync(path, ...more)); syncBuiltinESMExports();
  assert.deepEqual(left(), ['shut', 'shut/n0.js', 'shut/n1.js', 'shut/n2.js']);
});

test('a file that cannot be read is named once by each search of a long walk, and no longer when it can be read again', t => {
  const r = rig(t), m = r.manager(), read = fs.readFileSync; let shut = true;
  r.put('ws/a.js', 'function alpha() {}\n'); r.put('ws/locked.js', 'function beta() {}\n'); r.put('ws/.env.example/c.js', 'function gamma() {}\n');
  for (let i = 0; i < 100; i++) r.put(`ws/d${i}/e.js`, `function f${i}() {}\n`);
  fs.readFileSync = (path, ...more) => { if (shut && String(path).endsWith('locked.js')) throw new Error('EBUSY'); return read(path, ...more); }; syncBuiltinESMExports();
  mock.timers.enable({ apis: ['Date'], now: Date.now() }); t.after(() => { mock.timers.reset(); fs.readFileSync = read; syncBuiltinESMExports(); });
  // Each folder costs 10 ms: three searches for one walk through the 101 folders.
  const find = () => { const { stats } = m.searchWorkspace({ workspacePath: r.ws, query: 'alpha', until: Date.now() + 800, cancelled: () => { mock.timers.tick(10); return false; } }); return [stats.unfinished, stats.left]; };
  assert.deepEqual([find(), find()], [[true, ['locked.js']], [true, ['locked.js']]]);
  shut = false; assert.deepEqual(find(), [true, []]);
  let x; for (let i = 0; i < 9 && (x?.[0] ?? true); i++) x = find();
  assert.deepEqual(x, [false, []]); assert.equal(m.searchWorkspace({ workspacePath: r.ws, query: 'alpha' }).stats.indexedFiles, 102, 'all but the folder with a dot');
});

test('when the time is over the search answers from what is read, says so, and the next one goes on', t => {
  const r = rig(t), m = r.manager();
  r.put('ws/z/old.js', 'function firstName() {}\n'); r.put('ws/z/gone.js', 'function firstName() {}\n'); m.searchWorkspace({ workspacePath: r.ws, query: 'firstName' });
  for (let i = 0; i < 300; i++) r.put(`ws/d${i % 3}/f${i}.js`, `function alpha${i}() {}\n`);
  r.put('ws/z/old.js', 'function brandNewName() {}\n'); rmSync(join(r.ws, 'z/gone.js'));
  mock.timers.enable({ apis: ['Date'], now: Date.now() }); t.after(() => mock.timers.reset());
  // Each step costs 10 ms of a clock that only this test moves.
  const find = (query, ms) => m.searchWorkspace({ workspacePath: r.ws, query, until: Date.now() + ms, cancelled: () => { mock.timers.tick(10); return false; } });
  const one = find('brandNewName', 1000);
  assert.equal(one.stats.unfinished, true); assert.equal(one.stats.foundFiles, 301);
  assert.ok(one.stats.indexedFiles > 20 && one.stats.indexedFiles < 200, String(one.stats.indexedFiles));
  assert.equal(one.results[0].file, 'z/old.js', 'a changed file is read before new ones, also when it is found after them'); assert.ok(!one.results.some(x => x.file === 'z/gone.js'));
  assert.match(search.searchText(one), new RegExp(`not complete yet: ${one.stats.indexedFiles} of at least 301 files are read so far, so code can be missing here\\. Search again`));
  const saved = m.searchWorkspace({ workspacePath: r.ws, query: 'alpha', until: 0 });   // no time at all: only what is saved
  assert.deepEqual([saved.stats.unfinished, saved.stats.indexedFiles], [true, one.stats.indexedFiles]); assert.ok(saved.results.length);
  let three; for (let i = 0; i < 6 && (three?.stats.unfinished ?? true); i++) three = find('alpha299', 1000);
  assert.deepEqual([three.stats.unfinished, three.stats.indexedFiles, three.results[0].file], [false, 301, 'd2/f299.js']);
  assert.doesNotMatch(search.searchText(three), /not complete/);
  assert.match(search.searchText({ stats: { ...one.stats }, results: [] }), /^No matching .*code can be missing here/);
});

test('when finding the files takes too long, the next search goes on there, and nothing old is shown', t => {
  const r = rig(t), m = r.manager(), folder = i => 'd' + String(Math.floor(i / 3)).padStart(2, '0');
  for (let i = 0; i < 300; i++) r.put(`ws/${folder(i)}/f${i}.js`, `function alpha${i}() {}\n`);
  mock.timers.enable({ apis: ['Date'], now: Date.now() }); t.after(() => mock.timers.reset());
  // Each folder and each file costs 10 ms, so looking through the 101 folders takes longer than the whole time of a search.
  const find = query => m.searchWorkspace({ workspacePath: r.ws, query, until: Date.now() + 1000, cancelled: () => { mock.timers.tick(10); return false; } });
  let x = find('alpha299'), rounds = 1;
  assert.ok(x.stats.indexedFiles >= 30, 'time is left for reading: ' + x.stats.indexedFiles);
  assert.match(search.searchText(x), /not complete yet/); assert.doesNotMatch(search.searchText(x), /unreadable/);
  while (x.stats.unfinished && rounds < 15) { x = find('alpha299'); rounds++; }
  assert.deepEqual([x.stats.unfinished, x.stats.indexedFiles, x.results[0].file], [false, 300, 'd99/f299.js']);
  // Now everything is read. One file goes at the end of the walk; one changes at its start, after the first search has passed it.
  rmSync(join(r.ws, 'd99/f299.js')); x = find('alpha299');
  assert.deepEqual([x.stats.unfinished, x.stats.indexedFiles], [true, 300], 'what the cut walk has not seen stays');
  assert.ok(!x.results.some(y => y.file === 'd99/f299.js'), 'a deleted file is not shown');
  r.put('ws/d00/f0.js', 'function brandNewName() { return 1; }\n'); x = find('brandNewName');
  assert.deepEqual([x.stats.unfinished, x.stats.indexedFiles, x.results[0].file], [false, 299, 'd00/f0.js']);
});

test('searches of other folders are answered while a big folder is read; calls of the same folder follow each other', { timeout: 60_000 }, async t => {
  const r = rig(t), api = r.worker(), order = [];
  const text = i => Array.from({ length: 3000 }, (_, n) => `const value${i}_${n} = compute(${n}, 'some more words for the index');`).join('\n');
  for (let i = 0; i < 50; i++) r.put(`big/f${i}.js`, text(i));
  for (let i = 0; i < 6; i++) for (let n = 0; n < 60; n++) r.put(`small${i}/a${n}.js`, `function tiny${i}_${n}() {}\n`);
  const find = (folder, query, signal) => api.searchWorkspace({ workspacePath: join(r.dir, folder), query }, signal).finally(() => order.push(folder));
  const big = find('big', 'value7_5'), again = find('big', 'value9_5');
  const small = await Promise.all(Array.from({ length: 6 }, (_, i) => find('small' + i, `tiny${i}_3`)));   // more folders than databases that stay open
  small.forEach((x, i) => assert.match(x.results[0].snippet, new RegExp(`tiny${i}_3`)));
  assert.ok(!order.includes('big'), 'the big folder is still being read: ' + order);
  const removed = api.removeWorkspace(join(r.dir, 'big')).then(() => order.push('removed'));
  assert.equal((await big).stats.indexedFiles, 50); assert.equal((await again).stats.updatedFiles, 0); await removed;
  assert.deepEqual(order.slice(-3), ['big', 'big', 'removed']);
  const stop = new AbortController(), stopped = find('big', 'value7_5', stop.signal); setTimeout(() => stop.abort(), 200);
  await assert.rejects(stopped, /cancelled/);
  const last = find('big', 'value7_5').catch(e => e.message), t0 = Date.now();
  await api.close(); assert.match(await last, /cancelled/); assert.ok(Date.now() - t0 < 3000);
});

test('a search ends when its time is over; many of one big folder do not hold up a small one, and a new one does not hold up the first', { timeout: 60_000 }, async t => {
  const r = rig(t), order = [], text = i => Array.from({ length: 3000 }, (_, n) => `const value${i}_${n} = compute(${n}, 'some more words for the index');`).join('\n');
  for (let i = 0; i < 50; i++) r.put(`big/f${i}.js`, text(i));
  for (let i = 0; i < 15; i++) r.put(`next/f${i}.js`, text(i));
  r.put('small/a.js', 'function tiny() {}\n');
  const find = (api, folder, query) => api.searchWorkspace({ workspacePath: join(r.dir, folder), query }).finally(() => order.push(folder));
  const short = r.worker({ limitMs: 300 }), first = await find(short, 'big', 'value0_5');
  assert.equal(first.stats.unfinished, true); assert.ok(first.stats.indexedFiles < 50);
  await short.close(); const full = r.worker(); assert.equal((await find(full, 'big', 'value0_5')).stats.indexedFiles, 50); await find(full, 'small', 'tiny'); await full.close(); order.length = 0;
  const many = Array.from({ length: 60 }, () => find(short, 'big', 'value0_5 compute some more words'));
  await Promise.any(many.map(async x => { assert.equal((await x).stats.unfinished, true); }));   // from here on all that wait are over their time
  const from = order.length, small = await find(short, 'small', 'tiny'), waited = order.length - 1 - from; await Promise.all(many);
  assert.equal(small.results[0].file, 'a.js'); assert.ok(waited <= 2,   // after 300 ms the small one is over its time too
     `the small folder waited for ${waited} of ${60 - from} searches that were over their time`);
  await short.removeWorkspace(join(r.dir, 'big')); await short.close(); order.length = 0;
  const api = r.worker({ limitMs: 1500 }), old = find(api, 'big', 'value0_5');
  await new Promise(done => setTimeout(done, 1400));
  await Promise.all([old, find(api, 'next', 'value0_5')]); assert.deepEqual(order, ['big', 'next'], 'the one whose time is over answers first');
});

test('the tool waits longer than a search may read, and a search without an answer says what to do', { timeout: 30_000 }, async t => {
  const server = http.createServer(req => req.resume()); server.listen(0, '127.0.0.1'); await once(server, 'listening');
  const faster = 'data:text/javascript,' + encodeURIComponent('const wait = AbortSignal.timeout; AbortSignal.timeout = ms => { process.stderr.write(`waits ${ms}\\n`); return wait.call(AbortSignal, ms / 100); };');
  const child = spawn(process.execPath, ['--import', faster, join(import.meta.dirname, '../server/agent/strata-memory-mcp.mjs')], { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true, env: { ...process.env, STRATA_MEMORY_API: `http://127.0.0.1:${server.address().port}`, STRATA_MEMORY_TOKEN: 'x' } });
  t.after(async () => { child.kill(); server.closeAllConnections(); server.close(); });
  let err = ''; child.stderr.on('data', d => { err += d; });
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name: 'workspace_search', arguments: { query: 'x' } } }) + '\n');
  const [line] = await once(createInterface({ input: child.stdout }), 'line'), { result } = JSON.parse(line);
  assert.equal(result.isError, true); assert.match(result.content[0].text, /What it has read is kept, so a second search is faster/);
  const ms = Number(/waits (\d+)/.exec(err)[1]); assert.ok(ms >= search.SEARCH_MS + 15_000 && ms < 60_000, `${ms}: well after the ${search.SEARCH_MS} ms of a search, before the 60 s of the gateway`);
  assert.ok(search.SEARCH_MS <= 25_000);
});
