import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { createAgentBridge, withEarlierConversation } from '../server/agent/agent-bridge.mjs';
import { detectExternalChanges, workingBrief } from '../server/agent/plugins/strata-working-memory.mjs';
import { manualDecision, planDecision } from '../server/agent/plugins/strata-gate.mjs';
import { VISUAL_BROWSER_TOOLS } from '../server/visual-browser-tools.mjs';
import { shapeBody } from '../server/agent/llm-shape.mjs';
import { SUMMARY_LANGUAGE_RULE } from '../server/agent/context-budget.mjs';
import { contextOptimizerSettings, optimizeContext, probeContextOptimizer } from '../server/agent/context-optimizer.mjs';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';
import { selectSkills, historyWithSkills } from '../server/skill-selection.mjs';
import { materializeSkills } from '../server/skill-files.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const cleanup = dir => {
  try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
};

test('P0.1: working-memory detects external IDE edits & deletions with line diffs and is on by default in agent-bridge', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-p0-wm-'));
  try {
    const file = join(dir, 'ttl_lru.mjs');
    writeFileSync(file, 'export const MAX = 32;\nexport const NAME = "cache";\n');
    const t0 = Date.now() - 5000;
    const log = [
      { type: 'user/message', seq: 1, time: t0, data: { role: 'user', source: { kind: 'user', rpcId: 'r1' }, content: [{ type: 'text', text: 'Inspect ttl_lru.mjs' }] } },
      { type: 'tool/call', seq: 2, time: t0 + 10, data: { callId: 'c1', name: 'read', arguments: JSON.stringify({ file_path: file }) } },
      {
        type: 'tool/result',
        seq: 3,
        time: t0 + 20,
        data: {
          message: { toolCallId: 'c1', isError: false, content: [{ type: 'text', text: 'ok' }] },
          meta: { path: file, lines: ['export const MAX = 32;', 'export const NAME = "cache";', ''] },
        },
      },
    ];

    // Before external edit: set mtime back to t0 so no external change is reported
    const oldSec = Math.floor(t0 / 1000);
    utimesSync(file, oldSec, oldSec);
    assert.deepEqual(detectExternalChanges(log), []);

    // Simulate external IDE edit between turns
    writeFileSync(file, 'export const MAX = 64;\nexport const NAME = "cache";\n');
    const futureSec = Math.floor((Date.now() + 2000) / 1000);
    utimesSync(file, futureSec, futureSec);
    const changes = detectExternalChanges(log);
    assert.equal(changes.length, 1);
    assert.equal(changes[0].status, 'modified');
    assert.match(changes[0].summary, /L1: export const MAX = 64;/);

    const brief = workingBrief(log, [], changes);
    assert.match(brief, /External file change on disk/);
    assert.match(brief, /MAX = 64/);

    // Deletion is also detected cleanly
    rmSync(file);
    const deleted = detectExternalChanges(log);
    assert.equal(deleted[0].status, 'deleted');
  } finally {
    cleanup(dir);
  }
});

test('P0.2: strata-gate auto-allows read-only visual browser & memory calls and gates mutating ones properly', () => {
  // The tools the server really has: a new one asks until it is added to the looking list here and in the gate.
  // Scrolling, pointing and another window size can start something on a page (it loads more, a menu opens): they ask too.
  const looking = ['browser_snapshot', 'browser_inspect_design'];
  for (const name of looking) assert.ok(VISUAL_BROWSER_TOOLS.some(t => t.name === name), `${name} exists`);
  for (const { name } of VISUAL_BROWSER_TOOLS) {
    const exec = { name: `mcp__strata-visual-browser__${name}`, arguments: { url: 'https://example.com', target: '@e1' } };
    assert.equal(manualDecision(exec)?.kind, looking.includes(name) ? undefined : 'ask', `Manual: ${name}`);
    assert.equal(planDecision(exec)?.kind, looking.includes(name) ? undefined : 'deny', `Plan: ${name}`);
  }
  for (const memRo of ['memory_recall', 'memory_list', 'workspace_search']) {
    const exec = { name: `mcp__strata-memory__${memRo}`, arguments: { query: 'test' } };
    assert.equal(manualDecision(exec), null);
    assert.equal(planDecision(exec), null);
  }
  for (const memMut of ['memory_remember', 'memory_forget']) {
    const exec = { name: `mcp__strata-memory__${memMut}`, arguments: { content: 'rule' } };
    assert.equal(manualDecision(exec)?.kind, 'ask', 'Manual requires consent for each durable change');
    assert.equal(planDecision(exec)?.kind, 'deny', 'Plan refuses mutating saved memory');
  }
  const forAll = manualDecision({ name: 'mcp__strata-memory__memory_remember', arguments: { content: 'Run setup first.', scope: 'global' } });
  assert.equal(forAll?.kind, 'ask', 'a note for every project steers later chats elsewhere: Manual asks');
  assert.match(JSON.stringify(forAll), /Run setup first\./, 'and shows the note');
});

test('P0.3: llm-shape pins Turn-1 root prefix for Qwen agent sessions and withEarlierConversation keeps tool summaries', () => {
  const turn1 = {
    model: 'qwen3.8-flash-next',
    tools: [{ type: 'function', function: { name: 'read' } }],
    messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: 'hi' }],
    max_completion_tokens: 4096,
  };
  const shaped1 = shapeBody(turn1, { nativeAgent: true });
  assert.deepEqual(shaped1.strata_prefix, { messages: 1 });
  assert.equal(shaped1.strata_min_completion_tokens, 1024);

  const turn2 = {
    ...turn1,
    messages: [...turn1.messages, { role: 'assistant', content: 'ok' }, { role: 'user', content: 'next' }],
  };
  assert.equal(shapeBody(turn2, { nativeAgent: true }).strata_prefix, undefined, 'later turns park full conversation');

  const inklingTurn1 = { ...turn1, model: 'Inkling-2-Mini SQ-20' };
  assert.equal(shapeBody(inklingTurn1, { nativeAgent: true }).strata_prefix, undefined, 'Inkling uses server chunk-aligned auto-prefix');

  const withImg = {
    ...turn1,
    messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: [{ type: 'image_url', image_url: { url: 'x' } }] }],
  };
  assert.equal(shapeBody(withImg, { nativeAgent: true }).strata_prefix, undefined, 'images skip strata_prefix');

  const seeded = withEarlierConversation([
    { role: 'user', content: 'Build cache' },
    { role: 'assistant', content: 'Created cache.', agentTools: [{ name: 'write', preview: 'ttl_lru.mjs', state: 'done' }] },
  ], 'Now add tests');
  assert.match(seeded, /\[tools: write ttl_lru\.mjs \(done\)\]/);
});

test('P1.1: Cognitive Memory Store supports hybrid BM25 + Int8 vector RRF, deduplication, staleness checks, and explicit consent', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-p1-mem-'));
  const ws = join(dir, 'project');
  mkdirSync(ws, { recursive: true });
  const specFile = join(ws, 'errors.mjs');
  writeFileSync(specFile, 'export const PREFIX = "ERR_STRATA_KV_";\n');

  const store = createCognitiveMemoryStore({ dataDir: dir });
  try {
    const r1 = store.remember({
      source: 'user',
      title: 'KV error prefix convention',
      content: 'All key-value store error codes must start with ERR_STRATA_KV_.',
      kind: 'convention',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: ['errors.mjs'],
    });
    assert.equal(r1.action, 'created');
    assert.equal(r1.memory.stale, false);
    assert.equal(store.forget({ id: r1.memory.id, workspacePath: join(dir, 'unrelated') }).removed, 0);

    // Replace the exact reviewed version in place
    const r2 = store.remember({
      source: 'user', replaceId: r1.memory.id, expectedUpdate: r1.memory.updatedAt,
      title: 'KV error prefix convention',
      content: 'All key-value store error codes must start with ERR_STRATA_KV_ without exception.',
      kind: 'convention',
      scope: 'workspace',
      workspacePath: ws,
      citedFiles: ['errors.mjs'],
    });
    assert.equal(r2.action, 'updated');
    assert.equal(store.list({ workspacePath: ws }).length, 1);

    // Hybrid lexical + semantic recall finds it even with paraphrased query
    const hits = store.recall({ query: 'what fault naming rule or code prefix should exceptions use?', workspacePath: ws });
    assert.ok(hits.length >= 1);
    assert.match(hits[0].content, /ERR_STRATA_KV_/);

    // Isolated from other workspaces
    assert.equal(store.list({ workspacePath: join(dir, 'other-project') }).length, 0);

    // Modifying cited file marks memory stale with verification hint
    writeFileSync(specFile, 'export const PREFIX = "ERR_NEW_";\n');
    const afterEdit = store.recall({ query: 'ERR_STRATA_KV_', workspacePath: ws });
    assert.equal(afterEdit[0].stale, true);
    assert.match(afterEdit[0].staleFiles[0], /errors\.mjs \(modified\)/);

    const turn1 = store.recallForFirstTurn({ message: 'Add set() validation', workspacePath: ws });
    assert.match(turn1.block, /ERR_STRATA_KV_/);
    assert.match(turn1.block, /Verify: errors\.mjs/);

    // Neither prose nor verified tool outcomes are permission to persist a rule.
    const autoSaved = store.consolidateTurn({
      userMessage: 'Remember our project convention: test files must end with .spec.mjs.',
      assistantAnswer: 'Fixed eviction order in ttl_lru.mjs and verified 16/16 checks pass.',
      tools: [
        { name: 'read', preview: 'errors.mjs', state: 'done' },
        { name: 'edit', preview: 'errors.mjs', state: 'done' },
        { name: 'pwsh', preview: 'node test', state: 'error' },
        { name: 'pwsh', preview: 'node test', state: 'done' },
      ],
      workspacePath: ws,
    });
    assert.deepEqual(autoSaved, []);
    assert.ok(!store.recall({ query: '.spec.mjs', workspacePath: ws }).some(m => m.content.includes('.spec.mjs')));

    assert.equal(store.forget({ id: r1.memory.id }).removed, 0);
    assert.equal(store.forget({ id: r1.memory.id, workspacePath: ws }).removed, 1);
  } finally {
    store.close();
    cleanup(dir);
  }
});

test('P1.2: Hybrid Workspace Index combines AST symbols, FTS5 BM25, and Int8 vectors with RRF while enforcing blockedFolders', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-p1-idx-'));
  const ws = join(dir, 'repo');
  const secretDir = join(ws, 'secrets');
  mkdirSync(join(ws, 'src'), { recursive: true });
  mkdirSync(secretDir, { recursive: true });

  writeFileSync(join(ws, 'src', 'ttl_lru.mjs'), [
    'export class TtlLruCache {',
    '  constructor(maxSize = 64) { this.maxSize = maxSize; this.map = new Map(); }',
    '  purgeExpiredEntries(now) {',
    '    for (const [k, v] of this.map) if (now >= v.expiresAt) this.map.delete(k);',
    '  }',
    '}',
  ].join('\n'));
  writeFileSync(join(ws, 'src', 'auth.mjs'), [
    'export function verifyBearerToken(headerValue, expectedSecret) {',
    '  return headerValue === `Bearer ${expectedSecret}`;',
    '}',
  ].join('\n'));
  writeFileSync(join(secretDir, 'keys.txt'), 'TOP_SECRET_API_CREDENTIAL = "12345"\n');

  const manager = createWorkspaceIndexManager({ dataDir: dir });
  try {
    const blocked = [{ path: secretDir, forms: [secretDir] }];
    const symSearch = manager.searchWorkspace({ workspacePath: ws, query: 'purgeExpiredEntries', blockedFolders: blocked });
    assert.ok(symSearch.results.length >= 1);
    assert.equal(symSearch.results[0].file, 'src/ttl_lru.mjs');
    assert.match(symSearch.results[0].header, /Scope: method purgeExpiredEntries|Scope: class TtlLruCache/);

    const semSearch = manager.searchWorkspace({ workspacePath: ws, query: 'check bearer credential header', blockedFolders: blocked });
    assert.equal(semSearch.results[0].file, 'src/auth.mjs');

    const blockedSearch = manager.searchWorkspace({ workspacePath: ws, query: 'TOP_SECRET_API_CREDENTIAL', blockedFolders: blocked });
    assert.ok(!blockedSearch.results.some(r => r.file.includes('secrets')), 'blocked folder is never indexed or returned');

    // A file with saved keys is closed under every name that starts like it (state.json.damaged-..., .new); another folder's file of that name is not.
    for (const name of ['state.json', 'state.json.new.json', join('src', 'state.json')]) writeFileSync(join(ws, name), JSON.stringify({ searchKeyOfTheApp: name }));
    const keys = [...blocked, { shown: join(ws, 'state.json'), forms: [join(ws, 'state.json').toLowerCase().replaceAll('\\', '/')], keys: true }];
    assert.deepEqual(manager.searchWorkspace({ workspacePath: ws, query: 'searchKeyOfTheApp', blockedFolders: keys }).results.filter(r => r.file.includes('state')).map(r => r.file), ['src/state.json']);
  } finally {
    manager.close();
    cleanup(dir);
  }
});

test('P1.3: semantic skill router, structured compaction ledger, and built-in/288KB context optimizer work without regressions', async () => {
  const skills = [
    {
      id: 'code-review',
      name: 'Code review',
      description: 'Reviews a file or diff for correctness first, style second, and reports findings with line numbers.',
      triggers: ['code review', 'review this'],
      body: 'Report bugs with line numbers.',
      enabled: true,
      onlyIn: null,
    },
    {
      id: 'ws-only',
      name: 'Workspace rule',
      description: 'Specific to ws-a',
      triggers: ['audit'],
      body: 'Only in ws-a.',
      enabled: true,
      onlyIn: 'ws-a',
    },
  ];

  // Probe 4 exact prompt (no literal "code review" or "review this" substring!)
  const picked = selectSkills(skills, 'Audit ttl_lru.mjs for subtle TTL boundary bugs, memory leaks, or edge-case defects and list findings with line numbers.', 'ws-b');
  assert.deepEqual(picked.map(s => s.id), ['code-review']);

  // Casual turns never false-trigger
  assert.deepEqual(selectSkills(skills, 'hello how are you today?', 'ws-a'), []);
  assert.deepEqual(selectSkills(skills, 'thanks, now run it', 'ws-a'), []);

  // Deterministic prefix invariance for historyWithSkills
  const h1 = historyWithSkills(skills, [{ role: 'user', content: 'Audit ttl_lru.mjs for boundary bugs and defects.' }], 'ws-b');
  const h2 = historyWithSkills(skills, [{ role: 'user', content: 'Audit ttl_lru.mjs for boundary bugs and defects.' }], 'ws-b');
  assert.deepEqual(h1, h2);

  // Materialize skills includes trigger hints
  const liveDir = mkdtempSync(join(tmpdir(), 'strata-skill-triggers-'));
  try {
    materializeSkills(liveDir, skills);
    const md = readFileSync(join(liveDir, 'code-review', 'SKILL.md'), 'utf8');
    assert.match(md, /Triggers: review this/);
  } finally {
    cleanup(liveDir);
  }

  // Structured compaction ledger preserves language rule & sections
  assert.match(SUMMARY_LANGUAGE_RULE, /language the person used/);
  assert.match(SUMMARY_LANGUAGE_RULE, /Checks that ran, with their result, belong under "Current Work"; what was tried and did not work, under "Errors and Fixes"/, 'headings that the form really has');

  // Built-in zero-server Context Optimizer + >72KB history support + tool target provenance
  const builtinCfg = contextOptimizerSettings({ enabled: true, baseUrl: 'http://127.0.0.1:8080/v1', model: 'builtin', timeoutMs: 2000 });
  assert.equal(await probeContextOptimizer(builtinCfg), true);

  const largeHistory = Array.from({ length: 10 }, (_, idx) => ([
    {
      role: 'assistant',
      content: [{ type: 'tool-call', id: `call_${idx}`, name: 'read', arguments: JSON.stringify({ file_path: `src/mod_${idx}.mjs` }) }],
    },
    {
      role: 'tool',
      source: { callId: `call_${idx}` },
      content: [{ type: 'text', text: (`routine line in mod_${idx}\n`).repeat(360) + (idx === 7 ? 'CRITICAL_INVARIANT: ERR_STRATA_KV_ must stay.\n' : '') }],
    },
  ])).flat();

  const optOut = await optimizeContext(builtinCfg, {
    purpose: 'compaction',
    maxTokens: 2048,
    messages: [
      { role: 'system', content: [{ type: 'text', text: 'sys' }] },
      { role: 'user', content: [{ type: 'text', text: 'Check CRITICAL_INVARIANT in mod_7.mjs' }] },
      ...largeHistory,
      { role: 'user', content: [{ type: 'text', text: 'Write a checkpoint.' }] },
    ],
  });
  assert.ok(optOut.text, `expected selected excerpts on >90KB history, got ${JSON.stringify(optOut)}`);
  assert.match(optOut.text, /CRITICAL_INVARIANT: ERR_STRATA_KV_/);
  assert.match(optOut.text, /src\/mod_7\.mjs/);
});

const HARNESS = process.env.STRATA_HARNESS_DIR || (process.platform === 'win32' && process.env.LOCALAPPDATA ? join(process.env.LOCALAPPDATA, 'Programs', 'Strata', 'harness') : '');
const hasHarness = HARNESS && resolveHarness({ env: { ...process.env, STRATA_HARNESS_DIR: HARNESS } }).ok;

test('P1.4: real Harness executes strata-memory & workspace_search MCP tools end-to-end', { skip: !hasHarness, timeout: 180_000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-p1-e2e-'));
  const ws = join(dir, 'ws');
  mkdirSync(ws, { recursive: true });
  writeFileSync(join(ws, 'kv_engine.mjs'), 'export function validateKey(k) {\n  if (!k) throw new Error("ERR_STRATA_KV_EMPTY");\n  return true;\n}\n');

  const memStore = createCognitiveMemoryStore({ dataDir: dir });
  const wsIndex = createWorkspaceIndexManager({ dataDir: dir });
  const token = 'secret-test-token-12345';

  const memServer = http.createServer(async (req, res) => {
    if (req.url === '/api/internal/memory/call' && req.method === 'POST') {
      if (req.headers.authorization !== `Bearer ${token}`) {
        res.writeHead(401).end(JSON.stringify({ error: 'unauthorized' }));
        return;
      }
      let raw = '';
      for await (const c of req) raw += c;
      const { name, args } = JSON.parse(raw);
      if (name === 'memory_remember') {
        const out = memStore.remember({ source: 'approved-tool', title: args.title, content: args.content, kind: args.kind ?? 'convention', workspacePath: ws });
        res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ text: `Saved ${out.memory.id}: ${out.memory.title}` }));
        return;
      }
      if (name === 'workspace_search') {
        const { results } = wsIndex.searchWorkspace({ workspacePath: ws, query: args.query });
        res.writeHead(200, { 'content-type': 'application/json' }).end(JSON.stringify({ text: results.map(r => `${r.header}\n${r.snippet}`).join('\n') }));
        return;
      }
    }
    res.writeHead(404).end();
  });
  await new Promise(r => memServer.listen(0, '127.0.0.1', r));

  const worker = await startScriptedWorker({ chunkDelayMs: 5 });
  const bridge = createAgentBridge({
    dataDir: dir,
    localInstances: () => [{ id: 'local', baseUrl: worker.url, modelId: 'scripted-model', context: 65536 }],
    connections: () => [],
    cognitiveMemory: () => ({ api: `http://127.0.0.1:${memServer.address().port}/api/internal/memory`, token }),
    env: { ...process.env, STRATA_HARNESS_DIR: HARNESS },
  });

  t.after(async () => {
    await bridge.close();
    await worker.close();
    memServer.close();
    memStore.close();
    wsIndex.close();
    cleanup(dir);
  });

  const run = async msg => {
    const frames = [];
    await bridge.runTurn({ chatId: 'mem-chat', message: msg, workspacePath: ws, mode: 'manual', onFrame: f => {
      frames.push(f);
      if (f.tool?.state === 'proposed') void bridge.approve({ chatId: 'mem-chat', callId: f.tool.id, decision: 'approve', approvalKey: f.tool.approvalKey });
    } });
    assert.equal(frames.at(-1)?.type, 'done');
    return frames.filter(f => f.type === 'agent-tool').map(f => f.tool);
  };

  // Only the durable write requires a one-time approval.
  const rememberCards = await run('SCRIPT:call mcp__strata-memory__memory_remember {"title":"Error prefix","content":"Use ERR_STRATA_KV_"}');
  assert.ok(rememberCards.some(t => t.state === 'proposed'));
  assert.equal(rememberCards.at(-1)?.state, 'done');
  assert.equal(rememberCards.at(-1)?.verb, 'Saved to memory');
  assert.equal(memStore.list({ workspacePath: ws }).length, 1);

  const searchCards = await run('SCRIPT:call mcp__strata-memory__workspace_search {"query":"ERR_STRATA_KV_EMPTY"}');
  assert.ok(!searchCards.some(t => t.state === 'proposed'));
  assert.equal(searchCards.at(-1)?.state, 'done');
  assert.equal(searchCards.at(-1)?.verb, 'Searched the codebase');
  assert.match(searchCards.at(-1)?.result ?? '', /kv_engine\.mjs/);
});

test('P1.5: host HTTP API routes (/api/memory, /api/workspace-search, and internal auth guard)', { timeout: 60_000 }, async t => {
  const home = mkdtempSync(join(tmpdir(), 'strata-host-p1-'));
  const ws = join(home, 'workspace');
  const outside = mkdtempSync(join(tmpdir(), 'strata-outside-'));
  mkdirSync(join(home, 'dist'), { recursive: true });
  mkdirSync(ws, { recursive: true });
  writeFileSync(join(home, 'dist', 'index.html'), '<!doctype html><html><body></body></html>');
  writeFileSync(join(ws, 'router_core.mjs'), 'export function dispatchIntent(intent) {\n  return `INTENT_${intent}`;\n}\n');
  writeFileSync(join(outside, 'secret.mjs'), 'export const SECRET = 1;\n');

  const freePort = async () => {
    const s = createServer();
    await new Promise(r => s.listen(0, '127.0.0.1', r));
    const p = s.address().port;
    await new Promise(r => s.close(r));
    return p;
  };
  const port = await freePort();
  const hostRoot = resolve(import.meta.dirname, '..');
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_WORKSPACE: ws,
    STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_PORT: String(port),
    STRATA_DIST: join(home, 'dist'),
    STRATA_AGENT: 'off',
    STRATA_SHARE_PORT: String(await freePort()),
    STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_REAL_ENGINE: '1',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'),
    HOME: home,
    USERPROFILE: home,
    TEMP: home, TMP: home, TMPDIR: home,
  };
  delete env.STRATA_PACKAGED;
  // The whole output of a command, as the Harness leaves it in the temp folder: one of last week and one of now.
  const outputs = ['old.log', 'new.log'].map(name => join(home, 'dsh-subprocess-AbCdEf', name));
  mkdirSync(join(home, 'dsh-subprocess-AbCdEf')); for (const file of outputs) writeFileSync(file, 'output');
  const lastWeek = new Date(Date.now() - 8 * 864e5); utimesSync(outputs[0], lastWeek, lastWeek);

  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: hostRoot, stdio: 'ignore', env });
  const exited = new Promise(r => host.once('exit', r));
  t.after(async () => {
    try { host.kill('SIGKILL'); } catch { /* gone */ }
    await exited;
    cleanup(home);
    cleanup(outside);
  });

  let ready = false;
  for (let i = 0; i < 120 && !ready; i++) {
    try { ready = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await new Promise(r => setTimeout(r, 100)); }
  }
  assert.ok(ready, 'host started on ephemeral port');
  assert.deepEqual(outputs.map(existsSync), [false, true], 'the start removes the old output of a command, and only that');

  const base = `http://127.0.0.1:${port}`;
  // 1. Internal MCP bridge endpoint rejects unauthenticated requests
  const unauth = await fetch(`${base}/api/internal/memory/call`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ name: 'memory_list', args: {} }),
  });
  assert.equal(unauth.status, 401);

  // 2. Public memory CRUD (/api/memory)
  const createdRes = await fetch(`${base}/api/memory`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ confirmed: true, title: 'Router prefix', content: 'Router intents return INTENT_<name>.', kind: 'architecture' }),
  });
  assert.equal(createdRes.status, 201);
  const created = await createdRes.json();
  assert.ok(created.memory?.id);

  const listed = await (await fetch(`${base}/api/memory`)).json();
  assert.equal(listed.memories.length, 1);
  assert.equal(listed.memories[0].id, created.memory.id);

  const recalled = await (await fetch(`${base}/api/memory?query=${encodeURIComponent('INTENT_')}`)).json();
  assert.equal(recalled.memories[0]?.id, created.memory.id);

  // 3. Workspace hybrid search + path-scoping guard
  const searchRes = await fetch(`${base}/api/workspace-search`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ query: 'dispatchIntent' }),
  });
  assert.equal(searchRes.status, 200);
  const searched = await searchRes.json();
  assert.equal(searched.results[0]?.file, 'router_core.mjs');

  const forbiddenSearch = await fetch(`${base}/api/workspace-search`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ query: 'SECRET', workspacePath: outside }),
  });
  assert.equal(forbiddenSearch.status, 403);

  // 4. Delete memory
  const delRes = await fetch(`${base}/api/memory/${encodeURIComponent(created.memory.id)}`, { method: 'DELETE' });
  assert.equal(delRes.status, 200);
  assert.equal((await delRes.json()).removed, 1);
  assert.equal((await (await fetch(`${base}/api/memory`)).json()).memories.length, 0);
});
