import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  MCP_EXT_PROTOCOL_VERSION,
  MCP_EXT_TASKS,
  MCP_V2_PROTOCOL,
  formatProgressNotification,
  handleMcpHandshake,
  negotiateMcpConnection,
} from '../server/agent/mcp-protocol.mjs';
import { McpTaskManager, extractMcpTask, isMcpTaskResult } from '../server/agent/mcp-tasks.mjs';
import { TurnProjector } from '../server/agent/events.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const AGENT_DIR = join(HERE, '../server/agent');

test('G-39 (#12470): negotiateMcpConnection selects MCP 2.0 (2026-07-28) via server/discover and falls back to 1.x initialize on -32601', async () => {
  // 1. Modern MCP 2.0 server answering `server/discover`.
  const v2Calls = [];
  const v2 = await negotiateMcpConnection({
    async request(method, params) {
      v2Calls.push(method);
      if (method === 'server/discover') {
        return handleMcpHandshake({ method, params }, {
          serverInfo: { name: 'modern-mcp', version: '2.1.0' },
          capabilities: { tools: { listChanged: true } },
          supportsTasks: true,
        }).result;
      }
      throw new Error(`unexpected ${method}`);
    },
    notify() { v2Calls.push('notify'); },
  });
  assert.deepEqual(v2Calls, ['server/discover'], 'MCP 2.0 completes in a single server/discover handshake');
  assert.equal(v2.era, 'v2');
  assert.equal(v2.protocolVersion, MCP_V2_PROTOCOL);
  assert.equal(v2.supportsTasks, true);
  assert.equal(v2.supportsProgress, true);
  assert.equal(v2.extensions[MCP_EXT_PROTOCOL_VERSION].selected, MCP_V2_PROTOCOL);

  // 2. Legacy MCP 1.x server returning JSON-RPC -32601 for `server/discover`.
  const v1Calls = [];
  const v1 = await negotiateMcpConnection({
    async request(method, params) {
      v1Calls.push(method);
      if (method === 'server/discover') {
        const err = new Error('Method not found: server/discover');
        err.code = -32601;
        throw err;
      }
      if (method === 'initialize') {
        return {
          protocolVersion: params.protocolVersion,
          capabilities: { tools: {} },
          serverInfo: { name: 'legacy-mcp', version: '1.0.0' },
        };
      }
      throw new Error(`unexpected ${method}`);
    },
    notify(method) { v1Calls.push(method); },
  });
  assert.deepEqual(v1Calls, ['server/discover', 'initialize', 'notifications/initialized']);
  assert.equal(v1.era, 'v1');
  assert.equal(v1.protocolVersion, '2025-11-25');
  assert.equal(v1.supportsTasks, false);
});

async function probeStdioServer(script, args, requests) {
  return await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [script, ...args], {
      stdio: ['pipe', 'pipe', 'pipe'],
      windowsHide: true,
    });
    const received = [];
    let buf = '';
    const timer = setTimeout(() => { child.kill(); reject(new Error(`Timeout probing ${script}`)); }, 8000);
    child.stdout.on('data', chunk => {
      buf += chunk.toString('utf8');
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        received.push(JSON.parse(line));
        const expectedIds = requests.filter(r => r.id !== undefined).map(r => r.id);
        const gotIds = new Set(received.filter(r => r.id !== undefined).map(r => r.id));
        if (expectedIds.every(id => gotIds.has(id))) {
          clearTimeout(timer);
          child.stdin.end();
          child.kill();
          resolve(received);
          return;
        }
      }
    });
    child.on('error', err => { clearTimeout(timer); reject(err); });
    for (const r of requests) child.stdin.write(JSON.stringify({ jsonrpc: '2.0', ...r }) + '\n');
  });
}

test('G-39 (#12470): all 4 in-process Strata MCP servers answer both MCP 2.0 server/discover and 1.x initialize and emit notifications/progress', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-mcp-v2-'));
  try {
    const toolsFile = join(dir, 'custom-tools.json');
    writeFileSync(toolsFile, JSON.stringify({
      instructions: { greet: { description: 'Say hello', text: 'Hello from MCP 2.0' } },
      commands: {},
    }));

    // 1. custom-tools-mcp.mjs: test server/discover + initialize + tools/call with progressToken!
    const customMsgs = await probeStdioServer(join(AGENT_DIR, 'custom-tools-mcp.mjs'), ['instructions', toolsFile], [
      { id: 1, method: 'server/discover', params: { protocolVersions: [MCP_V2_PROTOCOL, '2024-11-05'] } },
      { id: 2, method: 'initialize', params: { protocolVersion: '2024-11-05' } },
      { id: 3, method: 'tools/call', params: { name: 'greet', arguments: {}, _meta: { progressToken: 'pt-1' } } },
    ]);
    const discover1 = customMsgs.find(m => m.id === 1);
    const init1 = customMsgs.find(m => m.id === 2);
    const call1 = customMsgs.find(m => m.id === 3);
    const progressNotes = customMsgs.filter(m => m.method === 'notifications/progress' && m.params?.progressToken === 'pt-1');
    assert.equal(discover1.result.protocolVersion, MCP_V2_PROTOCOL);
    assert.equal(init1.result.protocolVersion, '2024-11-05');
    assert.equal(call1.result.content[0].text, 'Hello from MCP 2.0');
    assert.ok(progressNotes.length >= 2, 'tools/call with _meta.progressToken emits start & completion progress notifications');

    // 2. admin-tool-mcp.mjs, strata-memory-mcp.mjs, visual-browser-mcp.mjs dual-era handshakes.
    for (const [script, expectedName] of [
      ['admin-tool-mcp.mjs', 'strata-admin'],
      ['strata-memory-mcp.mjs', 'strata-memory'],
      ['visual-browser-mcp.mjs', 'strata-visual-browser'],
    ]) {
      const msgs = await probeStdioServer(join(AGENT_DIR, script), [], [
        { id: 1, method: 'server/discover', params: { protocolVersions: [MCP_V2_PROTOCOL, '2024-11-05'] } },
        { id: 2, method: 'initialize', params: { protocolVersion: '2025-11-25' } },
      ]);
      const d = msgs.find(m => m.id === 1);
      const i = msgs.find(m => m.id === 2);
      assert.equal(d.result.protocolVersion, MCP_V2_PROTOCOL, `${script} supports 2026-07-28`);
      assert.equal(d.result.serverInfo.name, expectedName);
      assert.equal(i.result.protocolVersion, '2025-11-25', `${script} stays backward-compatible with 1.x`);
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('G-39 (#12470): McpTaskManager handles progress notifications, working->completed lifecycle, input_required, failed, and tasks/cancel', async () => {
  const progressEvents = [];
  const taskEvents = [];
  const heartbeats = [];
  const mgr = new McpTaskManager({
    onProgress: ev => progressEvents.push(ev),
    onTaskUpdate: ev => taskEvents.push(ev),
    onHeartbeat: ev => heartbeats.push(ev),
    defaultPollMs: 15,
    minPollMs: 10,
  });

  // Progress token correlation + notifications/progress + notifications/message.
  const { token, params } = mgr.attachProgressToken('call-1', { name: 'long_build', arguments: {} });
  assert.equal(params._meta.progressToken, token);
  assert.equal(mgr.handleNotification(formatProgressNotification(token, 3, 10, 'Compiling module 3/10')), true);
  assert.equal(mgr.handleNotification({ jsonrpc: '2.0', method: 'notifications/message', params: { logger: 'build', data: 'Linking target' } }), true);
  assert.equal(progressEvents.length, 2);
  assert.equal(progressEvents[0].pct, 30);
  assert.equal(progressEvents[0].callId, 'call-1');
  assert.equal(progressEvents[1].lines.length, 2);
  assert.ok(heartbeats.length >= 2, 'progress & log notifications emit watchdog heartbeats');

  // Task detection & working -> completed lifecycle via tasks/get + tasks/result.
  const taskResp = { task: { taskId: 'tsk-100', status: 'working', statusMessage: 'Queued build', pollInterval: 15 } };
  assert.equal(isMcpTaskResult(taskResp), true);
  let polls = 0;
  const completed = await mgr.trackTask({
    callId: 'call-1',
    task: extractMcpTask(taskResp),
    rpc: {
      async request(method, p) {
        if (method === 'tasks/get') {
          polls++;
          assert.equal(p.taskId, 'tsk-100');
          return polls < 2
            ? { taskId: 'tsk-100', status: 'working', statusMessage: 'Running tests', pollInterval: 15 }
            : { taskId: 'tsk-100', status: 'completed', statusMessage: 'All tests passed' };
        }
        if (method === 'tasks/result') {
          return { content: [{ type: 'text', text: 'BUILD GREEN' }] };
        }
        throw new Error(`unexpected ${method}`);
      },
    },
  });
  assert.equal(completed.content[0].text, 'BUILD GREEN');
  assert.ok(taskEvents.some(e => e.taskId === 'tsk-100' && e.status === 'completed'));

  // `input_required` returns cleanly without hanging.
  const needInput = await mgr.trackTask({
    callId: 'call-2',
    task: extractMcpTask({ _meta: { [MCP_EXT_TASKS]: { taskId: 'tsk-input', status: 'working', pollInterval: 15 } } }),
    rpc: {
      async request(method) {
        if (method === 'tasks/get') return { taskId: 'tsk-input', status: 'input_required', statusMessage: 'Enter target branch' };
        throw new Error(`unexpected ${method}`);
      },
    },
  });
  assert.equal(needInput.inputRequired, true);
  assert.equal(needInput.status, 'input_required');

  // Cancellation sends `tasks/cancel` and stops polling cleanly.
  const cancelCalls = [];
  const trackPromise = mgr.trackTask({
    callId: 'call-3',
    task: extractMcpTask({ task: { taskId: 'tsk-cancel', status: 'working', pollInterval: 25 } }),
    rpc: {
      async request(method, p) {
        if (method === 'tasks/cancel') { cancelCalls.push(p.taskId); return { status: 'cancelled' }; }
        return { taskId: 'tsk-cancel', status: 'working', pollInterval: 25 };
      },
    },
  });
  await new Promise(r => setTimeout(r, 20));
  assert.equal(mgr.activeTasks().some(t => t.taskId === 'tsk-cancel'), true);
  const cancelRes = await mgr.cancelTask('tsk-cancel');
  assert.equal(cancelRes.ok, true);
  const cancelledOutcome = await trackPromise;
  assert.equal(cancelledOutcome.cancelled, true);
  assert.deepEqual(cancelCalls, ['tsk-cancel']);
});

test('G-39 (#12470): TurnProjector projects plugin:strata/mcp-progress and plugin:strata/mcp-task onto live ToolCard frames', () => {
  const projector = new TurnProjector({ sessionId: 'sess-1' });
  const startFrames = projector.consume({
    type: 'event',
    event: { seq: 1, time: Date.now(), type: 'tool/call', data: { callId: 'c1', name: 'mcp__ci__run_suite', arguments: '{}' } },
  });
  assert.equal(startFrames.find(f => f.type === 'agent-tool')?.tool.id, 'c1');

  const progFrames = projector.consume({
    type: 'event',
    event: { seq: 2, time: Date.now(), type: 'plugin:strata/mcp-progress', data: { callId: 'c1', progress: 2, total: 4, message: 'Running batch 2/4' } },
  });
  const progCard = progFrames.find(f => f.type === 'agent-tool')?.tool;
  assert.equal(progCard?.progress?.pct, 50);
  assert.equal(progCard?.progress?.message, 'Running batch 2/4');
  assert.deepEqual(progCard?.progress?.lines, ['Running batch 2/4']);

  const taskFrames = projector.consume({
    type: 'event',
    event: { seq: 3, time: Date.now(), type: 'plugin:strata/mcp-task', data: { callId: 'c1', taskId: 'tsk-42', status: 'working', statusMessage: 'Awaiting GPU worker' } },
  });
  const taskCard = taskFrames.find(f => f.type === 'agent-tool')?.tool;
  assert.equal(taskCard?.mcpTask?.taskId, 'tsk-42');
  assert.equal(taskCard?.mcpTask?.cancellable, true);

  const cancelFrames = projector.consume({
    type: 'event',
    event: { seq: 4, time: Date.now(), type: 'plugin:strata/mcp-task', data: { callId: 'c1', taskId: 'tsk-42', status: 'cancelled', statusMessage: 'Cancelled by user.' } },
  });
  const cancelledCard = cancelFrames.find(f => f.type === 'agent-tool')?.tool;
  assert.equal(cancelledCard?.mcpTask?.status, 'cancelled');
  assert.equal(cancelledCard?.mcpTask?.cancellable, false);
  assert.equal(cancelledCard?.state, 'denied');
});
