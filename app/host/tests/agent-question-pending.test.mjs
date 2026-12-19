// #8995: pendingAll() and pendingFor() include unanswered ask_user_question prompts so the task board shows "Waiting for you".
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';

const sleep = ms => new Promise(r => setTimeout(r, ms));

test('pendingAll and pendingFor include waiting ask_user_question prompts and clear them once answered (#8995)', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-ask-pending-'));
  const ws = join(dir, 'ws');
  mkdirSync(ws, { recursive: true });
  let eventHandlers = null;
  let followHandlers = null;
  const answered = [];

  const startRuntimeImpl = async profile => {
    const gw = {
      closed: false,
      close() { gw.closed = true; },
      async rpc(method) {
        if (method === 'session/create') return { sessionId: 'sess-ask-1' };
        if (method === 'session/projections') return { values: { permissions: { currentValue: 'strata-manual' } } };
        if (method === 'commands/execute') return { result: { kind: 'success', text: 'strata-gate active' } };
        return {};
      },
      async answerEvent(payload) {
        answered.push(payload);
        return {};
      },
      openStream(endpoint, _args, handlers) {
        if (endpoint === '$events') {
          eventHandlers = handlers;
          queueMicrotask(() => handlers.onItem?.({ type: 'ready', clientId: 'c-ask' }));
        }
        if (endpoint === 'session/follow') {
          followHandlers = handlers;
          queueMicrotask(() => handlers.onItem?.({ type: 'snapshot', cursor: 0, records: [] }));
        }
        return { close() {} };
      },
    };
    return { hp: { running: true, pid: 4242, stop: async () => {} }, gw, profile, clientId: 'c-ask' };
  };

  const bridge = createAgentBridge({
    dataDir: dir,
    localInstances: () => [{ id: 'i1', label: 'Local', baseUrl: 'http://127.0.0.1:1', modelId: 'm1', context: 32768 }],
    connections: () => [],
    env: process.env,
    startRuntimeImpl,
  });
  t.after(async () => {
    await bridge.close();
    try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ }
  });

  const frames = [];
  const turnPromise = bridge.runTurn({
    chatId: 'chat-ask-board',
    message: 'ask me something',
    workspacePath: ws,
    mode: 'manual',
    requestId: 'req-ask-board',
    onFrame: f => frames.push(f),
  });

  for (let i = 0; i < 100 && (!eventHandlers || !followHandlers); i++) await sleep(20);
  assert.ok(eventHandlers && followHandlers, 'streams opened');
  followHandlers.onItem({ type: 'event', event: { seq: 1, type: 'user/message', time: Date.now(), data: { source: { rpcId: 'req-ask-board' } } } });
  followHandlers.onItem({ type: 'event', event: { seq: 2, type: 'turn/start', time: Date.now(), data: {} } });

  eventHandlers.onItem({
    type: 'waterfall',
    event: 'user-questions/request',
    eventId: 'ev-ask-1',
    agentId: 'sess-ask-1',
    request: {
      questions: [{ id: 'q1', question: 'Which environment?', options: [{ label: 'Dev' }, { label: 'Prod' }] }],
      wait: { callId: 'call-q1' },
    },
  });

  for (let i = 0; i < 100 && !frames.some(f => f.type === 'agent-question'); i++) await sleep(20);
  assert.ok(frames.some(f => f.type === 'agent-question'), 'question frame emitted');

  const forChat = bridge.pendingFor('chat-ask-board');
  assert.equal(forChat.length, 1);
  assert.equal(forChat[0].callId, 'call-q1');
  assert.equal(forChat[0].tool, 'ask_user_question');
  assert.equal(forChat[0].reason, 'Which environment?');
  assert.equal(forChat[0].kind, 'question');

  const all = bridge.pendingAll();
  assert.equal(all.length, 1);
  assert.equal(all[0].chatId, 'chat-ask-board');
  assert.equal(all[0].pending.length, 1);
  assert.equal(all[0].pending[0].callId, 'call-q1');

  await bridge.answerQuestion({ chatId: 'chat-ask-board', callId: 'call-q1', answers: [{ id: 'q1', selected: ['Dev'] }] });
  assert.equal(answered.length, 1);
  assert.deepEqual(bridge.pendingFor('chat-ask-board'), []);
  assert.deepEqual(bridge.pendingAll(), []);

  followHandlers.onItem({ type: 'event', event: { seq: 3, type: 'turn/end', time: Date.now(), data: { requestId: 'req-ask-board', reason: 'complete' } } });
  await turnPromise;
});
