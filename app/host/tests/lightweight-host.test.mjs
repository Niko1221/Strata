import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { constants as fsConstants, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { EventHub } from '../server/util.mjs';
import { createNativeControl } from '../server/native-control.mjs';
import { NATIVE_FIELDS } from '../server/native-settings.mjs';
import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';
import { createCognitiveMemoryStore, memoryToolResult } from '../server/cognitive-memory.mjs';
import { createChatStore } from '../server/chat-store.mjs';
import { sweepIncomingEngines, sweepPreviews } from '../server/artifacts.mjs';
import { cloneOrCopyFile } from '../server/bundled-engine.mjs';
import { archiveSkillFolder } from '../server/skill-files.mjs';
import { createForkTimeskip } from '../server/timeskip-fork.mjs';
import { clearBrowserCache, findBrowser } from '../server/agent/browser-probe.mjs';
import { sweepTempDirs } from '../server/visual-browser.mjs';
import { finishJob } from './helpers/native-fixture.mjs';

test('EventHub.send short-circuits before JSON serialization when 0 clients are connected', () => {
  const hub = new EventHub();
  let serialized = 0;
  const payload = {
    toJSON() {
      serialized++;
      return { ok: true };
    },
  };

  hub.send('monitor', payload);
  assert.equal(serialized, 0, 'zero-client hub must not serialize payloads');

  const chunks = [];
  const res = Object.assign(new EventEmitter(), {
    writableNeedDrain: false,
    writableLength: 0,
    writeHead() {},
    write(chunk) { chunks.push(String(chunk)); },
    destroy() {},
  });
  hub.add(res);
  assert.equal(hub.size, 1);

  hub.send('monitor', payload);
  assert.equal(serialized, 1, 'connected client receives serialized SSE event');
  assert.ok(chunks.some(c => c.includes('event: monitor')));

  res.emit('close');
  assert.equal(hub.size, 0);
  hub.send('monitor', payload);
  assert.equal(serialized, 1, 'serialization stops again once last client disconnects');
});

test('native-control caches sourceMeta & diskSpace, throttles poll(), clears timer on unload(), tracks hasActiveWork(), and reaps idle MCP client', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-lw-native-'));
  const repo = join(root, 'repo');
  const directory = join(root, 'data');
  const venvBin = process.platform === 'win32' ? '.venv/Scripts' : '.venv/bin';
  const venvPy = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
  for (const rel of ['tools', 'serve', venvBin, 'Strata-data']) mkdirSync(join(repo, rel), { recursive: true });
  mkdirSync(join(root, 'Strata-data'), { recursive: true });
  writeFileSync(join(repo, 'setup.py'), '# setup\n');
  writeFileSync(join(repo, 'tools/strata_mcp.py'), 'fixture');
  writeFileSync(join(repo, venvPy), 'fixture');
  writeFileSync(join(repo, 'serve/server.py'), `${NATIVE_FIELDS.map(f => f.id).join('\n')}\n/v1/responses\n`);

  const catalog = {
    families: [{
      family: 'qwen',
      title: 'Qwen3.8-Flash-Next',
      about: 'Fixture',
      images: true,
      sizes: [{ id: 'iq2_xs', model: 'IQ2_XS', download_gb: 68, ram_needed_gb: 48, about: 'Compact', on_this_pc: 'fits', installed: true }],
    }],
    contexts: [32768],
    recommendation: { family: 'qwen', model: 'IQ2_XS', context: 32768 },
  };
  const installed = {
    models: [{ model: 'iq2_xs', config: 'strata-iq2_xs.json', model_name: 'Qwen iq2_xs', context: 32768, images: 'gpu', ready: true, kv: 'int8' }],
    data_folder: join(root, 'Strata-data'),
    engine: { version: 'v0.1.70' },
  };
  writeFileSync(join(repo, 'strata-iq2_xs.json'), JSON.stringify({ model: 'iq2_xs', gpu: 0, args: ['--max-context', '32768'] }));

  let statfsCalls = 0;
  let mcpSpawns = 0;
  const activeRequests = [];
  let liveState = 'idle';
  let totalReqs = 250;
  const fetchUrls = [];

  const spawnProcess = (command, args) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.exitCode = null;
    child.kill = () => {
      child.exitCode = 0;
      queueMicrotask(() => child.emit('exit', 0));
      return true;
    };
    if (args[0]?.endsWith('strata_mcp.py')) {
      mcpSpawns++;
      child.stdin = {
        write(line) {
          const msg = JSON.parse(line);
          if (!msg.id) return;
          let result;
          if (msg.method === 'initialize') result = { protocolVersion: '2024-11-05' };
          else if (msg.method === 'tools/list') result = { tools: ['strata_models', 'strata_status', 'strata_install'].map(name => ({ name })) };
          else if (msg.params.name === 'strata_models') result = { structuredContent: catalog };
          else if (msg.params.name === 'strata_status') result = { structuredContent: { installed, hardware: { ram_gb: 64, gpus: [{ index: 0, name: 'RTX 4090', vram_gb: 24 }] }, running: [], summary: 'ok' } };
          else result = { structuredContent: { summary: 'ok', install: { running: false, exit_code: 0 } } };
          queueMicrotask(() => child.stdout.emit('data', Buffer.from(`${JSON.stringify({ jsonrpc: '2.0', id: msg.id, result })}\n`)));
        },
      };
    } else if (command === 'git' || args[0] === '-c') {
      queueMicrotask(() => {
        if (command === 'git') child.stdout.emit('data', Buffer.from('v0.1.70\n'));
        child.exitCode = 0;
        child.emit('exit', 0);
      });
    }
    return child;
  };

  const manyRequests = Array.from({ length: 250 }, (_, i) => ({
    time: 1000 + i,
    decode_tok_s: 42,
    prompt_tokens: 10,
    output_tokens: 20,
  }));

  const fetcher = async (url) => {
    fetchUrls.push(url);
    if (url.includes('/metrics')) {
      return Response.json({
        engine: { max_context: 32768 },
        live: { state: liveState },
        totals: { requests: totalReqs },
        requests: url.includes('requests=all') ? manyRequests : manyRequests.slice(-5),
      });
    }
    if (url.endsWith('/mcp')) {
      return Response.json({ tools: 1, servers: [{ name: 'files', status: 'ready', tools: [{ name: 'read_file' }] }] });
    }
    return Response.json({ status: 'ok' });
  };

  const control = createNativeControl({
    directory,
    defaultRepo: repo,
    spawnProcess,
    fetcher,
    requests: () => activeRequests,
    statfsImpl: () => {
      statfsCalls++;
      return { bavail: 100_000, bsize: 4096 };
    },
    mcpIdleMs: 60,
  });

  try {
    await control.refresh(true);
    assert.equal(mcpSpawns, 1);
    assert.equal(control.hasMcpClient(), true);

    // Repeated state() calls reuse cached sourceMeta and 30s diskSpace
    statfsCalls = 0;
    const s1 = control.state();
    const s2 = control.state();
    const s3 = control.state();
    assert.equal(s1.capabilities.responses, true);
    assert.equal(s2.fields.length, s3.fields.length);
    assert.ok(statfsCalls <= 1, `expected statfs to be cached across state() calls, got ${statfsCalls}`);

    // Wait for MCP idle reaper (60ms) to disconnect idle strata_mcp.py process
    await new Promise(r => setTimeout(r, 110));
    assert.equal(control.hasMcpClient(), false, 'idle strata_mcp.py client should be reaped');

    // Reconnects transparently on next refresh(true)
    await control.refresh(true);
    assert.equal(mcpSpawns, 2, 'MCP client reconnects on demand');

    // Load model -> poll timer starts -> metrics requests capped at 200
    fetchUrls.length = 0;
    const loadJob = control.operation('load', { model: 'iq2_xs', gpus: [0] });
    const done = await finishJob(control, loadJob.id);
    assert.equal(done.state, 'done', done.error);
    assert.equal(control.hasPollTimer(), true);
    assert.equal(control.hasLive(), true);
    assert.equal(control.hasActiveWork(), false, 'idle loaded model must not report active work');

    // Wait for initial ensurePoll() tick to settle
    await new Promise(r => setTimeout(r, 40));
    const readyInst = control.state().instances[0];
    assert.equal(readyInst.metrics.requests.length, 200, 'merged metrics.requests capped at 200');
    assert.equal(readyInst.metrics.requests[0].time, 1249, 'newest requests retained');

    // Active work turns true when engine phase is generating or native requests are active
    activeRequests.push({ instanceId: readyInst.id, state: 'generating' });
    assert.equal(control.hasActiveWork(), true);
    activeRequests.length = 0;
    assert.equal(control.hasActiveWork(), false);

    // Unloading last ready instance clears the 2s poll timer
    await control.unload(readyInst.id);
    assert.equal(control.state().instances.length, 0);
    assert.equal(control.hasPollTimer(), false, 'unload() must clear eternal 2s poll timer when 0 instances remain');
  } finally {
    await control.close();
    rmSync(root, { recursive: true, force: true });
  }
});

test('two-phase workspace_search hydrates winning snippets, caps openDbs LRU, and removeWorkspace + forgetWorkspace clean disk', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'strata-lw-ws-'));
  const workspaces = [];
  for (let i = 0; i < 6; i++) {
    const ws = join(dataDir, `proj-${i}`);
    mkdirSync(join(ws, 'src'), { recursive: true });
    writeFileSync(
      join(ws, 'src', 'engine.mjs'),
      `export function computeTelemetryRank${i}(samples) {\n  return samples.filter(Boolean).length + ${i};\n}\n`,
    );
    workspaces.push(ws);
  }

  const indexMgr = createWorkspaceIndexManager({ dataDir, maxOpenDbs: 4 });
  const memStore = createCognitiveMemoryStore({ dataDir });

  try {
    for (let i = 0; i < 6; i++) {
      const res = indexMgr.searchWorkspace({ workspacePath: workspaces[i], query: `computeTelemetryRank${i}`, limit: 4 });
      assert.equal(res.results.length, 1);
      assert.equal(res.results[0].file, 'src/engine.mjs');
      assert.match(res.results[0].header, /File: src\/engine\.mjs/);
      assert.match(res.results[0].snippet, new RegExp(`computeTelemetryRank${i}`));
      assert.ok(res.results[0].endLine >= res.results[0].startLine);
    }

    assert.equal(indexMgr._openCount(), 4, 'openDbs capped at LRU 4 handles');

    memStore.remember({
      title: 'Workspace 5 note',
      content: 'Proj 5 uses custom telemetry rank',
      kind: 'architecture',
      scope: 'workspace',
      workspacePath: workspaces[5],
    });
    assert.equal(memStore.list({ scope: 'workspace', workspacePath: workspaces[5] }).length, 1);

    const wsDbDir = join(dataDir, 'memory', 'workspaces');
    const beforeFiles = readdirSync(wsDbDir).filter(n => n.endsWith('.db'));
    assert.equal(beforeFiles.length, 6);

    assert.equal(indexMgr.removeWorkspace(workspaces[5]), true);
    const forgot = memStore.forgetWorkspace(workspaces[5]);
    assert.equal(forgot.removed, 1);
    assert.equal(memStore.list({ scope: 'workspace', workspacePath: workspaces[5] }).length, 0);

    const afterFiles = readdirSync(wsDbDir).filter(n => n.endsWith('.db'));
    assert.equal(afterFiles.length, 5, 'removed workspace SQLite DB unlinked from disk');
  } finally {
    indexMgr.close();
    memStore.close();
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('chatStore.remove(id) deletes matching conflicts/<id>.rev*.json files without touching other chats', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-lw-chats-'));
  try {
    const store = createChatStore({ dir: root });
    await store.save('chat-alpha', JSON.stringify({ id: 'chat-alpha', title: 'Alpha', messages: ['v1'] }));
    await store.save('chat-alpha', JSON.stringify({ id: 'chat-alpha', title: 'Alpha', messages: ['v2'] }), { baseRev: 0 });
    await store.save('chat-alpha.rev9', JSON.stringify({ id: 'chat-alpha.rev9', title: 'Other', messages: ['v1'] }));
    await store.save('chat-alpha.rev9', JSON.stringify({ id: 'chat-alpha.rev9', title: 'Other', messages: ['v2'] }), { baseRev: 0 });

    const conflictsDir = join(root, 'chats', 'conflicts');
    assert.ok(existsSync(join(conflictsDir, 'chat-alpha.rev1.json')));
    assert.ok(existsSync(join(conflictsDir, 'chat-alpha.rev9.rev1.json')));

    await store.remove('chat-alpha');
    assert.equal(existsSync(join(conflictsDir, 'chat-alpha.rev1.json')), false, 'deleted chat conflict revisions removed');
    assert.equal(existsSync(join(conflictsDir, 'chat-alpha.rev9.rev1.json')), true, 'neighbor chat conflict preserved');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('sweepPreviews, sweepIncomingEngines, cloneOrCopyFile, archiveSkillFolder byte cap, timeskip-fork cleanup, and browser probe cache', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-lw-sweep-'));
  try {
    // 1. sweepPreviews & sweepIncomingEngines
    const previewsDir = join(root, 'previews');
    const oldPreview = join(previewsDir, 'preview-old');
    const freshPreview = join(previewsDir, 'preview-fresh');
    mkdirSync(oldPreview, { recursive: true });
    mkdirSync(freshPreview, { recursive: true });
    writeFileSync(join(oldPreview, 'a.html'), 'old');
    writeFileSync(join(freshPreview, 'b.html'), 'fresh');
    const oldDate = new Date(Date.now() - 30 * 3600_000);
    utimesSync(oldPreview, oldDate, oldDate);

    assert.equal(sweepPreviews(previewsDir, 24 * 3600_000), 1);
    assert.equal(existsSync(oldPreview), false);
    assert.equal(existsSync(freshPreview), true);

    const incomingDir = join(root, 'incoming-engine');
    mkdirSync(incomingDir, { recursive: true });
    const stalePkg = join(incomingDir, 'engine.tar.gz');
    writeFileSync(stalePkg, 'partial');
    utimesSync(stalePkg, oldDate, oldDate);
    assert.equal(sweepIncomingEngines(incomingDir, 6 * 3600_000), 1);
    assert.equal(existsSync(stalePkg), false);

    // 2. cloneOrCopyFile on darwin uses COPYFILE_FICLONE and falls back on ENOTSUP/EXDEV
    const copyCalls = [];
    await cloneOrCopyFile('/src/a', '/dst/a', {
      platform: 'darwin',
      copy: async (s, d, mode) => { copyCalls.push({ s, d, mode }); },
    });
    assert.equal(copyCalls.length, 1);
    assert.equal(copyCalls[0].mode, fsConstants.COPYFILE_FICLONE);

    const fallbackCalls = [];
    await cloneOrCopyFile('/src/b', '/dst/b', {
      platform: 'darwin',
      copy: async (s, d, mode) => {
        fallbackCalls.push(mode);
        if (mode) throw Object.assign(new Error('not supported'), { code: 'ENOTSUP' });
      },
    });
    assert.deepEqual(fallbackCalls, [fsConstants.COPYFILE_FICLONE, undefined]);

    // 3. archiveSkillFolder enforces total byte cap
    const removedSkills = join(root, 'skills-removed');
    for (let i = 0; i < 4; i++) {
      const src = join(root, `skill-${i}`);
      mkdirSync(src, { recursive: true });
      writeFileSync(join(src, 'SKILL.md'), 'x'.repeat(600));
      archiveSkillFolder(src, removedSkills, { maxCount: 40, maxBytes: 1200 });
    }
    const keptSkills = readdirSync(removedSkills);
    assert.equal(keptSkills.length, 2, 'oldest archived skills pruned to stay within maxBytes cap');

    // 4. timeskip-fork sweeps dead-session runs on startup and deletes A/ & B/ on apply()
    const tsDir = join(root, 'timeskip');
    const ws = join(root, 'ws');
    mkdirSync(ws, { recursive: true });
    writeFileSync(join(ws, 'app.txt'), 'v0');

    const orphanDir = join(tsDir, 'orphan1');
    mkdirSync(join(orphanDir, 'A'), { recursive: true });
    writeFileSync(join(orphanDir, 'A', 'app.txt'), 'dead');
    writeFileSync(join(orphanDir, 'run.json'), JSON.stringify({ id: 'orphan1', phase: 'generating', workspace: ws }));

    const completedDir = join(tsDir, 'done1');
    mkdirSync(join(completedDir, 'A'), { recursive: true });
    mkdirSync(join(completedDir, 'B'), { recursive: true });
    writeFileSync(join(completedDir, 'A', 'app.txt'), 'vA');
    writeFileSync(join(completedDir, 'B', 'app.txt'), 'vB');
    writeFileSync(join(completedDir, 'run.json'), JSON.stringify({
      id: 'done1',
      kind: 'fork',
      phase: 'completed',
      workspace: ws,
      prompt: 'improve',
      startedAt: Date.now() / 1000 - 60,
      finishedAt: Date.now() / 1000 - 10,
      a: { state: 'done', root: join(completedDir, 'A') },
      b: { state: 'done', root: join(completedDir, 'B') },
    }));

    const forkTs = createForkTimeskip({ agent: {}, dir: tsDir });
    assert.equal(existsSync(orphanDir), false, 'dead-session orphan run swept on startup');
    assert.equal(forkTs.has('done1'), true, 'completed recent run reloaded on startup');

    const applied = forkTs.apply({ id: 'done1', which: 'b' });
    assert.equal(applied.applied, 'b');
    assert.equal(existsSync(join(completedDir, 'A')), false, 'A/ copy deleted after apply()');
    assert.equal(existsSync(join(completedDir, 'B')), false, 'B/ copy deleted after apply()');
    assert.equal(existsSync(join(completedDir, 'rollback')), true, 'rollback preserved after apply()');
    assert.deepEqual(forkTs.apply({ id: 'done1', restore: true }), { restored: true });

    // 5. findBrowser caches lookup for 60s when cache: true
    clearBrowserCache();
    let whichCount = 0;
    const fakeWhich = () => {
      whichCount++;
      return { status: 0, stdout: '/usr/bin/chromium\n' };
    };
    const b1 = findBrowser({ platform: 'linux', env: {}, exists: () => false, whichImpl: fakeWhich, cache: true });
    const b2 = findBrowser({ platform: 'linux', env: {}, exists: () => false, whichImpl: fakeWhich, cache: true });
    assert.equal(b1.found, true);
    assert.equal(b2.path, '/usr/bin/chromium');
    assert.equal(whichCount, 1, 'which lookup cached across repeated status checks');
    clearBrowserCache();

    // 6. visual-browser sweepTempDirs cleans stale strata-vbrowser-* directories
    const vbTmp = join(root, 'vb-tmp');
    mkdirSync(vbTmp, { recursive: true });
    const staleVb = join(vbTmp, 'strata-vbrowser-stale');
    mkdirSync(staleVb, { recursive: true });
    utimesSync(staleVb, oldDate, oldDate);
    assert.equal(sweepTempDirs({ baseDir: vbTmp, maxAgeMs: 2 * 3600_000 }), 1);
    assert.equal(existsSync(staleVb), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('remember() and memoryToolResult() report truncation correctly on both new and updated memories', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'strata-lw-memtrunc-'));
  const memStore = createCognitiveMemoryStore({ dataDir });
  try {
    const titleFits = memStore.remember({ title: 'A'.repeat(160), content: 'unused test content 1', kind: 'fact' });
    assert.equal(titleFits.memory.title.length, 160, 'title with size equal to the max size limit of 160 chars is stored without truncation');
    assert.deepEqual(titleFits.discarded, undefined, 'title with size equal to the max size limit of 160 chars reports no truncation');
    assert.equal(memoryToolResult(titleFits).text, `Saved memory [${titleFits.memory.id}] (fact, global): ${'A'.repeat(160)}`, 'no warning when title fits');

    const titleOverLimit = memStore.remember({ title: 'B'.repeat(200), content: 'unused test content 2', kind: 'fact' });
    assert.equal(titleOverLimit.memory.title.length, 160, 'title with size over the max size limit of 160 chars is truncated to 160 chars');
    assert.deepEqual(titleOverLimit.discarded, [{ field: 'title', limit: 160, dropped: 40 }], 'title with size over the max size limit of 160 chars reports the limit and the number of chars dropped');
    assert.equal(memoryToolResult(titleOverLimit).text, `Saved memory [${titleOverLimit.memory.id}] (fact, global): ${'B'.repeat(160)}\nMemory title exceeded char limit (160), 40 chars dropped.`, 'warning when title does not fit');

    memStore.remember({ title: 'Short title 1', content: 'unchanged body 1', kind: 'fact' });
    const titleChangeFits  = memStore.remember({ title: 'C'.repeat(160), content: 'unchanged body 1', kind: 'fact' });
    assert.equal(titleChangeFits.memory.title.length, 160, 'updated title with size equal to the max size limit of 160 chars is stored without truncation');
    assert.deepEqual(titleChangeFits.discarded, undefined, 'updated title with size equal to the max size limit of 160 chars reports no truncation');
    assert.equal(memoryToolResult(titleChangeFits).text, `Updated memory [${titleChangeFits.memory.id}] (fact, global): ${'C'.repeat(160)}`, 'no warning when title update fits');

    memStore.remember({ title: 'Short title 2', content: 'unchanged body 2', kind: 'fact' });
    const titleChangeOverLimit  = memStore.remember({ title: 'D'.repeat(200), content: 'unchanged body 2', kind: 'fact' });
    assert.equal(titleChangeOverLimit.memory.title.length, 160, 'updated title with size over the max size limit of 160 chars is truncated to 160 chars');
    assert.deepEqual(titleChangeOverLimit.discarded, [{ field: 'title', limit: 160, dropped: 40 }], 'updated title with size over the max size limit of 160 chars reports the limit and the number of chars dropped');
    assert.equal(memoryToolResult(titleChangeOverLimit).text, `Updated memory [${titleChangeOverLimit.memory.id}] (fact, global): ${'D'.repeat(160)}\nMemory title exceeded char limit (160), 40 chars dropped.`, 'warning when title update does not fit');

    const contentFits = memStore.remember({ title: 'Unused title 1', content: 'A'.repeat(4000), kind: 'fact' });
    assert.equal(contentFits.memory.content.length, 4000, 'content with size equal to the max size limit of 4000 chars is stored without truncation');
    assert.deepEqual(contentFits.discarded, undefined, 'content with size equal to the max size limit of 4000 chars reports no truncation');
    assert.equal(memoryToolResult(contentFits).text, `Saved memory [${contentFits.memory.id}] (fact, global): Unused title 1`, 'no warning when content fits');

    const contentOverLimit = memStore.remember({ title: 'Unused title 2', content: 'B'.repeat(5000), kind: 'fact' });
    assert.equal(contentOverLimit.memory.content.length, 4000, 'content with size over the max size limit of 4000 chars is truncated to 4000 chars');
    assert.deepEqual(contentOverLimit.discarded, [{ field: 'content', limit: 4000, dropped: 1000 }], 'content with size over the max size limit of 4000 chars reports the limit and the number of chars dropped');
    assert.equal(memoryToolResult(contentOverLimit).text, `Saved memory [${contentOverLimit.memory.id}] (fact, global): Unused title 2\nMemory content exceeded char limit (4000), 1000 chars dropped.`, 'warning when content does not fit');

    memStore.remember({ title: 'Unchanged title 1', content: 'Short body 1', kind: 'fact' });
    const contentChangeFits  = memStore.remember({ title: 'Unchanged title 1', content: 'C'.repeat(4000), kind: 'fact' });
    assert.equal(contentChangeFits.memory.content.length, 4000, 'updated content with size equal to the max size limit of 4000 chars is stored without truncation');
    assert.deepEqual(contentChangeFits.discarded, undefined, 'updated content with size equal to the max size limit of 4000 chars reports no truncation');
    assert.equal(memoryToolResult(contentChangeFits).text, `Updated memory [${contentChangeFits.memory.id}] (fact, global): Unchanged title 1`, 'no warning when content update fits');

    memStore.remember({ title: 'Unchanged title 2', content: 'Short body 2', kind: 'fact' });
    const contentChangeOverLimit  = memStore.remember({ title: 'Unchanged title 2', content: 'D'.repeat(5000), kind: 'fact' });
    assert.equal(contentChangeOverLimit.memory.content.length, 4000, 'updated content with size over the max size limit of 4000 chars is truncated to 4000 chars');
    assert.deepEqual(contentChangeOverLimit.discarded, [{ field: 'content', limit: 4000, dropped: 1000 }], 'updated content with size over the max size limit of 4000 chars reports the limit and the number of chars dropped');
    assert.equal(memoryToolResult(contentChangeOverLimit).text, `Updated memory [${contentChangeOverLimit.memory.id}] (fact, global): Unchanged title 2\nMemory content exceeded char limit (4000), 1000 chars dropped.`, 'warning when content update does not fit');
  } finally {
    memStore.close();
    rmSync(dataDir, { recursive: true, force: true });
  }
});

test('remember() refuses to overwrite a different memory when truncation would collide titles or content', () => {
  const dataDir = mkdtempSync(join(tmpdir(), 'strata-lw-memcollide-'));
  const memStore = createCognitiveMemoryStore({ dataDir });
  try {
    const A160 = 'A'.repeat(160);
    memStore.remember({ title: `${A160}X`, content: 'body 1', kind: 'fact' });

    assert.throws(
      () => memStore.remember({ title: `${A160}Y`, content: 'body 2', kind: 'fact' }),
      /only after truncating to 160 characters/,
      'a title that matches an existing one only after truncation errors instead of overwriting'
    );
    const afterTitle = memStore.list({ includeAllWorkspaces: true });
    assert.equal(afterTitle.length, 1, 'the refused save added nothing');
    assert.equal(afterTitle[0].content, 'body 1', 'the original memory is untouched');

    const sameContent = memStore.remember({ title: `${A160}Y`, content: 'body 1', kind: 'fact' });
    assert.equal(sameContent.action, 'updated', 'a truncation collision with identical content is a harmless duplicate and still updates');

    const exactTitle = memStore.remember({ title: A160, content: 'body 3', kind: 'fact' });
    assert.equal(exactTitle.action, 'updated', 're-saving with the exact stored title updates the memory');

    memStore.remember({ title: 'Content one', content: `${'C'.repeat(4000)}tail-one`, kind: 'fact' });
    assert.throws(
      () => memStore.remember({ title: 'Content two', content: `${'C'.repeat(4000)}tail-two`, kind: 'fact' }),
      /in the first 4000 characters only/,
      'content that matches an existing memory only in its truncated prefix errors instead of overwriting'
    );
    const afterContent = memStore.list({ includeAllWorkspaces: true });
    assert.equal(afterContent.length, 2, 'the refused content save added nothing');
    assert.equal(afterContent.find(m => m.title === 'Content one').content, 'C'.repeat(4000), 'the original content is untouched');
  } finally {
    memStore.close();
    rmSync(dataDir, { recursive: true, force: true });
  }
});
