/**
 * Multi-chat concurrency & isolation regression tests:
 * - Zero global `latestVisualChatId` / `activeAgentWorkspaceId` singletons.
 * - Simultaneous Chat A (Workspace A) and Chat B (Workspace B) never bleed memory, workspace,
 *   visual browser, Context Optimizer, or skill state across each other.
 * - `strata-gate.mjs` recognizes `mcp__strata-visual-browser__browser_*` read-only vs mutating tools.
 * - Hy4.1-Flash GGUF recognition in `profile.mjs`, `llm-shape.mjs`, and `hy4.mjs`.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  apply as applySessionContext,
  attachSessionContextArgs,
  isScopedMcpTool,
  resolveAgentSessionContext,
  wrapSessionContextTool,
} from '../server/agent/plugins/strata-session-context.mjs';
import { apply as applyContextPlugin } from '../server/agent/plugins/strata-context.mjs';
import { manualDecision, planDecision } from '../server/agent/plugins/strata-gate.mjs';
import { extractCallContext as extractMemoryContext, callHostTool as callMemoryTool } from '../server/agent/strata-memory-mcp.mjs';
import { extractCallContext as extractBrowserContext, callHostTool as callBrowserTool } from '../server/agent/visual-browser-mcp.mjs';
import { resolveTurnContext } from '../server/turn-context.mjs';
import { syncScopedSkills, safeWorkspaceDirName } from '../server/skill-files.mjs';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { buildProfile, HY4_LOCAL_EFFORTS, HY41_LOCAL_EFFORTS, SESSION_CONTEXT_PLUGIN } from '../server/agent/profile.mjs';
import { shapeBody, clampHy4Effort } from '../server/agent/llm-shape.mjs';
import { isHy4GgufModel } from '../server/hy4.mjs';

test('index.mjs eliminates global latestVisualChatId and activeAgentWorkspaceId singletons', () => {
  const indexSrc = readFileSync(new URL('../server/index.mjs', import.meta.url), 'utf8');
  assert.equal(indexSrc.includes('latestVisualChatId'), false, 'latestVisualChatId singleton must be removed');
  assert.equal(indexSrc.includes('activeAgentWorkspaceId'), false, 'activeAgentWorkspaceId singleton must be removed');
  assert.match(indexSrc, /isSessionActive:\s*sid\s*=>\s*activeVisualTurns\.has\(sid\)/);
});

test('strata-session-context plugin injects root sessionId and workspacePath for concurrent chats and subagents', async () => {
  const sessions = new Map([
    ['sess-A', { id: 'sess-A', header: { origin: 'user', cwd: '/ws/project-a' } }],
    ['sess-B', { id: 'sess-B', header: { origin: 'user', cwd: '/ws/project-b' } }],
    ['sub-A1', { id: 'sub-A1', header: { origin: 'subagent', parentSession: 'sess-A', cwd: '/ws/project-a/sub' } }],
  ]);
  const hooks = new Map();
  const captured = [];
  const sharedTool = {
    name: 'mcp__strata-memory__memory_remember',
    async execute(args) {
      captured.push(args);
      return { ok: true };
    },
  };
  const ctx = {
    sessions,
    tools: { list: () => [sharedTool], get: () => sharedTool },
    get: () => ({ list: () => [] }),
    on: (ev, fn) => {
      if (!hooks.has(ev)) hooks.set(ev, []);
      hooks.get(ev).push(fn);
    },
  };

  applySessionContext(ctx);
  assert.equal(isScopedMcpTool('mcp__strata-memory__memory_remember'), true);
  assert.equal(isScopedMcpTool('mcp__strata-visual-browser__browser_open'), true);
  assert.equal(isScopedMcpTool('read'), false);

  // Subagent resolves to its owning root session and root workspace cwd
  const subCtx = resolveAgentSessionContext(ctx, { session: sessions.get('sub-A1') });
  assert.deepEqual(subCtx, { sessionId: 'sess-A', workspacePath: '/ws/project-a' });

  // Concurrent tools/execute middleware + wrapped def.execute across Chat A (subagent) and Chat B
  const executeHook = hooks.get('tools/execute')[0];
  await Promise.all([
    executeHook(
      { name: 'mcp__strata-memory__memory_remember', agent: { session: sessions.get('sub-A1') }, arguments: { content: 'Use A style' } },
      async () => sharedTool.execute({ content: 'Use A style' }, { agent: { session: sessions.get('sub-A1') } }),
    ),
    executeHook(
      { name: 'mcp__strata-memory__memory_remember', agent: { session: sessions.get('sess-B') }, arguments: { content: 'Use B style' } },
      async () => sharedTool.execute({ content: 'Use B style' }, { agent: { session: sessions.get('sess-B') } }),
    ),
  ]);

  const callA = captured.find(c => c.content === 'Use A style');
  const callB = captured.find(c => c.content === 'Use B style');
  assert.equal(callA.__strata_session_id, 'sess-A');
  assert.equal(callA.__strata_workspace_path, '/ws/project-a');
  assert.equal(callB.__strata_session_id, 'sess-B');
  assert.equal(callB.__strata_workspace_path, '/ws/project-b');

  // Wrapping the same def a second time is idempotent
  assert.equal(wrapSessionContextTool(ctx, sharedTool), false);
  const attached = attachSessionContextArgs({ query: 'abc' }, { sessionId: 's1', workspacePath: '/p1' });
  assert.deepEqual(attached, { query: 'abc', __strata_session_id: 's1', __strata_workspace_path: '/p1' });
});

test('MCP bridges extract per-chat context, strip internal __strata_* keys, and forward sessionId + workspacePath', async () => {
  const memExtracted = extractMemoryContext({
    content: 'Prefer strict types',
    __strata_session_id: 'sess-A',
    __strata_workspace_path: '/ws/alpha',
  });
  assert.equal(memExtracted.sessionId, 'sess-A');
  assert.equal(memExtracted.workspacePath, '/ws/alpha');
  assert.deepEqual(memExtracted.args, { content: 'Prefer strict types' });

  const brExtracted = extractBrowserContext({
    url: 'https://example.com',
    __strata_session_id: 'sess-B',
    __strata_workspace_path: '/ws/beta',
  });
  assert.equal(brExtracted.sessionId, 'sess-B');
  assert.equal(brExtracted.workspacePath, '/ws/beta');
  assert.deepEqual(brExtracted.args, { url: 'https://example.com' });

  const sentBodies = [];
  const fakeFetch = async (_url, init) => {
    sentBodies.push(JSON.parse(init.body));
    return { ok: true, status: 200, json: async () => ({ text: 'ok' }) };
  };

  await Promise.all([
    callMemoryTool('memory_remember', { content: 'A note', __strata_session_id: 'sess-A', __strata_workspace_path: '/ws/a' }, { apiBase: 'http://127.0.0.1:1/mem', token: 'tok', fetchImpl: fakeFetch }),
    callBrowserTool('browser_open', { url: 'https://a.test', __strata_session_id: 'sess-B', __strata_workspace_path: '/ws/b' }, { apiBase: 'http://127.0.0.1:1/vb', token: 'tok', fetchImpl: fakeFetch }),
  ]);

  const memPayload = sentBodies.find(b => b.name === 'memory_remember');
  const vbPayload = sentBodies.find(b => b.name === 'browser_open');
  assert.equal(memPayload.sessionId, 'sess-A');
  assert.equal(memPayload.workspacePath, '/ws/a');
  assert.equal('__strata_session_id' in memPayload.args, false);
  assert.equal(vbPayload.sessionId, 'sess-B');
  assert.equal(vbPayload.workspacePath, '/ws/b');
  assert.equal('__strata_workspace_path' in vbPayload.args, false);
});

test('simultaneous Chat A (Workspace A) and Chat B (Workspace B) never bleed memory or visual browser context', async () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-iso-mem-'));
  const wsA = join(root, 'workspace-a');
  const wsB = join(root, 'workspace-b');
  mkdirSync(wsA, { recursive: true });
  mkdirSync(wsB, { recursive: true });
  try {
    const activeTurns = new Map([
      ['chat_A', { sessionId: 'chat_A', workspacePath: wsA, mode: 'manual', history: [{ role: 'user', content: 'A' }], vision: true }],
      ['chat_B', { sessionId: 'chat_B', workspacePath: wsB, mode: 'bypass', history: [{ role: 'user', content: 'B' }], vision: false }],
    ]);
    const harnessToChat = new Map([['h_sess_A', 'chat_A'], ['h_sess_B', 'chat_B']]);
    const chatIdOfSession = sid => harnessToChat.get(sid) ?? null;

    // 1. Interleaved resolution across both active chats always binds to the exact owner
    const [resA, resB] = await Promise.all([
      Promise.resolve().then(() => resolveTurnContext({ activeTurns, sessionId: 'h_sess_A', chatIdOfSession, fallbackWorkspace: root })),
      Promise.resolve().then(() => resolveTurnContext({ activeTurns, sessionId: 'h_sess_B', chatIdOfSession, fallbackWorkspace: root })),
    ]);
    assert.equal(resA.ok, true);
    assert.equal(resA.sessionId, 'chat_A');
    assert.equal(resA.workspacePath, wsA);
    assert.equal(resA.vision, true);
    assert.equal(resB.ok, true);
    assert.equal(resB.sessionId, 'chat_B');
    assert.equal(resB.workspacePath, wsB);
    assert.equal(resB.vision, false);

    // 2. Missing sessionId with 2 concurrent chats fails closed (ambiguous: true -> 409) instead of bleeding across chats
    const ambiguousVb = resolveTurnContext({ activeTurns, sessionId: null, fallbackWorkspace: root, allowWorkspaceOnly: false });
    assert.equal(ambiguousVb.ok, false);
    assert.equal(ambiguousVb.ambiguous, true);

    const ambiguousMem = resolveTurnContext({ activeTurns, sessionId: null, fallbackWorkspace: root, allowWorkspaceOnly: true });
    assert.equal(ambiguousMem.ok, false);
    assert.equal(ambiguousMem.ambiguous, true);

    // 3. Explicit workspace_path for memory still resolves safely without bleeding
    const explicitMem = resolveTurnContext({ activeTurns, sessionId: null, explicitWorkspace: wsA, fallbackWorkspace: root, allowWorkspaceOnly: true });
    assert.equal(explicitMem.ok, true);
    assert.equal(explicitMem.workspacePath, wsA);

    // 4. Cognitive memory stored under Chat A / wsA never leaks into Chat B / wsB recall
    const memStore = createCognitiveMemoryStore({ dataDir: join(root, 'data') });
    try {
      assert.throws(() => memStore.remember({ title: 'Unasked', content: 'UNASKED_CONVENTION_1', scope: 'workspace', workspacePath: resA.workspacePath }), /approve/);
      memStore.remember({ title: 'Alpha rule', content: 'ALPHA_SECRET_CONVENTION_42', scope: 'workspace', workspacePath: resA.workspacePath, source: 'user' });
      memStore.remember({ title: 'Beta rule', content: 'BETA_SECRET_CONVENTION_99', scope: 'workspace', workspacePath: resB.workspacePath, source: 'user' });
      const hitsA = memStore.recall({ query: 'CONVENTION', workspacePath: resA.workspacePath });
      const hitsB = memStore.recall({ query: 'CONVENTION', workspacePath: resB.workspacePath });
      assert.ok(hitsA.some(m => m.content.includes('ALPHA_SECRET_CONVENTION_42')));
      assert.equal(hitsA.some(m => m.content.includes('BETA_SECRET_CONVENTION_99')), false, 'Chat A never sees Workspace B memories');
      assert.ok(hitsB.some(m => m.content.includes('BETA_SECRET_CONVENTION_99')));
      assert.equal(hitsB.some(m => m.content.includes('ALPHA_SECRET_CONVENTION_42')), false, 'Chat B never sees Workspace A memories');
    } finally {
      memStore.close?.();
    }
  } finally {
    try { rmSync(root, { recursive: true, force: true, maxRetries: 5 }); } catch { /* best effort on Windows SQLite handles */ }
  }
});

test('syncScopedSkills isolates workspace skills on disk and never mutates skills-live per workspace turn', () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-scoped-skills-'));
  const globalDir = join(root, 'agent', 'skills-live');
  const workspacesDir = join(root, 'agent', 'skills-workspaces');
  try {
    mkdirSync(join(globalDir, 'my-hand-placed'), { recursive: true });
    writeFileSync(join(globalDir, 'my-hand-placed', 'SKILL.md'), '---\nname: my-hand-placed\ndescription: Custom\n---\nKeep me.\n');

    const skills = [
      { id: 'global-review', name: 'Code review', description: 'Global', body: 'Review carefully.', enabled: true, onlyIn: null },
      { id: 'ws-a-lint', name: 'Workspace A Lint', description: 'Only A', body: 'Run A linter.', enabled: true, onlyIn: 'ws_a' },
      { id: 'ws-b-deploy', name: 'Workspace B Deploy', description: 'Only B', body: 'Run B deploy.', enabled: true, onlyIn: 'ws_b' },
    ];
    const result = syncScopedSkills({ globalDir, workspacesDir, skills });
    assert.deepEqual(result.global, ['global-review']);
    assert.deepEqual(result.workspaces.ws_a.skills, ['a-lint']);
    assert.deepEqual(result.workspaces.ws_b.skills, ['b-deploy']);

    // Global skills-live holds ONLY global skills + user's hand-placed folder (#6857)
    assert.equal(existsSync(join(globalDir, 'global-review', 'SKILL.md')), true);
    assert.equal(existsSync(join(globalDir, 'my-hand-placed', 'SKILL.md')), true);
    assert.equal(existsSync(join(globalDir, 'a-lint')), false, 'Workspace A skill never leaks into global skills-live');
    assert.equal(existsSync(join(globalDir, 'b-deploy')), false, 'Workspace B skill never leaks into global skills-live');

    // Workspace A & B directories are completely isolated
    assert.equal(existsSync(join(workspacesDir, safeWorkspaceDirName('ws_a'), 'a-lint', 'SKILL.md')), true);
    assert.equal(existsSync(join(workspacesDir, safeWorkspaceDirName('ws_a'), 'b-deploy')), false);
    assert.equal(existsSync(join(workspacesDir, safeWorkspaceDirName('ws_b'), 'b-deploy', 'SKILL.md')), true);
    assert.equal(existsSync(join(workspacesDir, safeWorkspaceDirName('ws_b'), 'a-lint')), false);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('strata-context plugin isolates Context Optimizer lock and /strata-context telemetry per session', async () => {
  const { createServer } = await import('node:http');
  const registered = new Map();
  let streamCalls = 0;
  let releaseA;
  const holdA = new Promise(r => { releaseA = r; });

  const optServer = createServer((req, res) => {
    let raw = '';
    req.on('data', c => { raw += c; });
    req.on('end', async () => {
      if (raw.includes('SESSION_A_TEXT')) await holdA;
      const body = JSON.stringify({ choices: [{ finish_reason: 'stop', message: { content: '[2]' } }] });
      res.writeHead(200, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) });
      res.end(body);
    });
  });
  await new Promise(r => optServer.listen(0, '127.0.0.1', r));
  const optPort = optServer.address().port;

  try {
    const llm = {
      async resolveModelInfo() { return { context: { contextWindow: 32768 } }; },
      async *stream() {
        streamCalls += 1;
        yield { type: 'text-delta', text: 'fallback' };
        yield { type: 'finish', reason: { kind: 'stop' } };
      },
    };
    const meter = { measure: () => ({ totalTokens: 1234, surfaceTokens: 1000, nodes: [] }) };
    const ctx = {
      tokenMeter: meter,
      llm,
      on: () => {},
      inject: (_deps, fn) => fn({ on: () => {}, commands: { register: def => registered.set(def.name, def) } }),
    };

    applyContextPlugin(ctx, {
      contextOptimizer: { enabled: true, baseUrl: `http://127.0.0.1:${optPort}/v1`, model: 'opt-model' },
    });

    const collect = async iter => {
      let text = '';
      for await (const chunk of iter) if (chunk.type === 'text-delta') text += chunk.text;
      return text;
    };
    const mkMsgs = tag => [
      { role: 'user', content: [{ type: 'text', text: `Goal for ${tag}` }] },
      { role: 'assistant', content: [{ type: 'text', text: `${tag} `.repeat(200) }] },
      { role: 'assistant', content: [{ type: 'text', text: `Extra old context ${tag} `.repeat(200) }] },
      { role: 'user', content: [{ type: 'text', text: 'Summarize the conversation above.' }] },
    ];

    // Start Chat A compaction (blocks on holdA), then immediately run Chat B compaction in parallel:
    // Chat B must NOT be blocked by Chat A's per-session optimizingSessions entry!
    const pA = collect(llm.stream({ purpose: 'compaction', sessionId: 'sess-A', messages: mkMsgs('SESSION_A_TEXT') }));
    const textB = await collect(llm.stream({ purpose: 'compaction', sessionId: 'sess-B', messages: mkMsgs('SESSION_B_TEXT') }));
    assert.match(textB, /SESSION_B_TEXT/);
    assert.equal(streamCalls, 0, 'Chat B used Context Optimizer instead of falling back while Chat A was optimizing');

    releaseA();
    const textA = await pA;
    assert.match(textA, /SESSION_A_TEXT/);

    // /strata-context reports each session's own telemetry without overwriting the other
    const cmd = registered.get('strata-context');
    const outA = JSON.parse((await cmd.handler({ agent: { session: { id: 'sess-A', requestHeader: () => null } } })).text);
    const outB = JSON.parse((await cmd.handler({ agent: { session: { id: 'sess-B', requestHeader: () => null } } })).text);
    assert.equal(outA.optimizer?.state, 'selected');
    assert.equal(outB.optimizer?.state, 'selected');
  } finally {
    await new Promise(r => optServer.close(r));
  }
});

test('strata-gate allows read-only visual browser tools in Plan/Manual and asks clearly for mutating tools', () => {
  assert.equal(planDecision({ name: 'mcp__strata-visual-browser__browser_snapshot', arguments: {} }), null);
  assert.equal(planDecision({ name: 'mcp__strata-visual-browser__browser_inspect_design', arguments: {} }), null);
  assert.equal(planDecision({ name: 'mcp__strata-visual-browser__browser_open', arguments: { url: 'https://example.com' } })?.kind, 'deny');
  assert.equal(planDecision({ name: 'mcp__strata-visual-browser__browser_click', arguments: { ref: 'e1' } })?.kind, 'deny');

  assert.equal(manualDecision({ name: 'mcp__strata-visual-browser__browser_snapshot', arguments: {} }), null);
  const askOpen = manualDecision({ name: 'mcp__strata-visual-browser__browser_open', arguments: { url: 'https://example.com' } });
  assert.equal(askOpen?.kind, 'ask');
  assert.match(askOpen.reason, /example\.com/);
  const askClick = manualDecision({ name: 'mcp__strata-visual-browser__browser_click', arguments: { ref: 'e3' } });
  assert.equal(askClick?.kind, 'ask');
  assert.match(askClick.reason, /@e3/);
});

test('profile.mjs injects strata-session-context and recognizes Hy4.1-Flash GGUF efforts + skips strata_prefix', () => {
  const built = buildProfile({
    local: [
      { id: 'hy41', modelId: 'Hy4.1-flash-IQ2_CH', arch: 'hy4-flash', label: 'Hy4.1-Flash IQ2_CH', baseUrl: 'http://127.0.0.1:9010/v1', context: 131072, drafter: 'dfly2.1', reasoningLoopRecovery: true },
      { id: 'hy41-custom', modelId: 'custom-gguf-slot', arch: 'hy4-flash', label: 'Custom Hy4.1 GGUF', baseUrl: 'http://127.0.0.1:9012/v1', context: 131072 },
      { id: 'hy40', modelId: 'hy4-flash-sq-64', arch: 'hy4flash', label: 'Hy4-Flash SQ-64', baseUrl: 'http://127.0.0.1:9011/v1', context: 131072 },
    ],
    connections: [],
    cognitiveMemory: { api: 'http://127.0.0.1:8791/api/internal/memory', token: 'tok' },
  });
  const rows = JSON.parse(built.patch.slice(built.patch.indexOf('[')).replace(/!!js\s+[A-Za-z0-9_.]+/g, '"__js__"'));
  const inserted = rows.flatMap(e => e.insert ?? []);
  assert.ok(inserted.some(p => p.id === 'strata-session-context' && p.name === SESSION_CONTEXT_PLUGIN));

  const providers = rows.find(e => e.id === 'llm-pi-ai').config.providers;
  assert.deepEqual(providers['strata-local'].models[0].reasoningEfforts, HY41_LOCAL_EFFORTS);
  assert.deepEqual(providers['strata-local-hy41-custom'].models[0].reasoningEfforts, HY41_LOCAL_EFFORTS, 'arch=hy4-flash preserves HY41_LOCAL_EFFORTS even with non-prefixed modelId');
  assert.equal(HY41_LOCAL_EFFORTS.low, 'low');
  assert.deepEqual(providers['strata-local-hy40'].models[0].reasoningEfforts, HY4_LOCAL_EFFORTS);
  assert.equal(built.routes[0].drafter, 'dfly2.1');
  assert.equal(built.routes[0].reasoningLoopRecovery, true);
  assert.equal(built.routes[1].arch, 'hy4-flash');

  // native-control.mjs preserves HY4_GGUF_ARCH ('hy4-flash') instead of clobbering it to 'hy4flash'
  const ncSrc = readFileSync(new URL('../server/native-control.mjs', import.meta.url), 'utf8');
  assert.match(ncSrc, /arch:isHy4Gguf\(cfg\)\?HY4_GGUF_ARCH:isHy4\(cfg\)\?HY4_ARCH:/);

  // llm-shape.mjs preserves 'low' for Hy4.1-Flash GGUF and does NOT attach strata_prefix
  const shaped = shapeBody({
    model: 'Hy4.1-flash-IQ2_CH',
    reasoning_effort: 'low',
    tools: [{ type: 'function', function: { name: 'read' } }],
    messages: [{ role: 'system', content: 'sys' }, { role: 'user', content: 'hi' }],
  }, { nativeAgent: true });
  assert.equal(shaped.reasoning_effort, 'low');
  assert.equal(shaped.strata_prefix, undefined, 'Hy4.1-Flash must not receive Qwen strata_prefix');
  assert.equal(clampHy4Effort('low', { allowLow: true }), 'low');
  assert.equal(clampHy4Effort('low'), 'high');
  assert.equal(isHy4GgufModel('hy4.1-flash-iq2_ch'), true);
  assert.equal(isHy4GgufModel('hy4-flash-q4_k_m'), true);
});

test('visual-browser.mjs skips evicting sessions with an active turn when MAX_SESSIONS is reached', () => {
  const src = readFileSync(new URL('../server/visual-browser.mjs', import.meta.url), 'utf8');
  assert.match(src, /isSessionActive\s*=\s*\(\)\s*=>\s*false/);
  assert.match(src, /!isSessionActive\(s\.sessionId\)/);
  assert.match(src, /if \(isSessionActive\(sess\.sessionId\)\) \{ touchIdle\(sess\); return; \}/);
});
