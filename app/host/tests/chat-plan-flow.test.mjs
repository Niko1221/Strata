/** Regression cases for approving and editing plans, and the per-chat queue. No model or network required. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createChatStore } from '../server/chat-store.mjs';
import { editedSteps, planAsPrompt, PlanStore } from '../server/agent/plan.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const host = resolve(import.meta.dirname, '..');
const fixture = () => ({
  id: 'release-plan', title: 'Release', state: 'proposed', source: 'plan', updatedAt: '2026-04-04T00:00:00.001Z',
  steps: [
    { id: 's1', state: 'pending', text: 'Write', detail: 'In docs only' },
    { id: 's2', state: 'pending', text: 'Write', detail: 'Only in scratch directory' },
  ],
});

async function load(contents) {
  const bundle = await build({
    stdin: { contents, resolveDir: host }, platform: 'node', format: 'esm', bundle: true, write: false,
    alias: { react: join(host, 'tests/helpers/react-stub.mjs') }, logLevel: 'silent',
  });
  return import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].text).toString('base64'));
}

globalThis.window ??= globalThis;
globalThis.navigator ??= { language: 'en' };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
const P = await load("export * from './src/lib/plan'; export * from './src/lib/goal';");

test('a late read cannot replace a newer progress, plan or queue event, even after an empty event', async t => {
  const responses = [];
  t.mock.method(globalThis, 'fetch', () => new Promise(resolve => responses.push(body => resolve(Response.json(body)))));
  const requests = [P.loadQueue('a'), P.loadQueue('b'), P.loadGoal('a'), P.loadPlan('a')];
  const pending = { id: 'q1', text: 'Keep my changes', deliverAt: 'step' };
  P.applyQueueFrame('a', [pending]);
  P.applyQueueFrame('b', []);
  P.applyGoalFrame('a', { objective: 'New goal', phase: 'active' });
  const plan = fixture();
  P.applyPlanFrame('a', plan);
  responses[0]({ queue: [] });
  responses[1]({ queue: [pending] });
  responses[2]({ goal: null });
  responses[3]({ plan: null });
  await Promise.all(requests);
  assert.deepEqual(P.queueOf('a'), [pending]);
  assert.deepEqual(P.queueOf('b'), []);
  assert.equal(P.goalOf('a').objective, 'New goal');
  assert.equal(P.planOf('a').id, plan.id);
  await assert.rejects(P.queueMessage('a', 'x'.repeat(8001)), /8,000/);
});

test('a late queue receipt cannot reinstate a sent message and a stale request is refused', async t => {
  let release;
  t.mock.method(globalThis, 'fetch', (path, init) => {
    assert.equal(path, '/api/chat/queue');
    const body = JSON.parse(init.body);
    if (body.requestId === 'expired') return Response.json({ error: 'The turn changed.' }, { status: 412 });
    assert.equal(body.requestId, 'req');
    return new Promise(resolve => { release = resolve; });
  });
  const sent = P.queueMessage('receipt', 'Follow up', 'req');
  P.applyQueueFrame('receipt', []);
  release(Response.json({ queue: [{ id: 'm', text: 'Follow up', deliverAt: 'step' }] }));
  assert.equal(await sent, true);
  assert.deepEqual(P.queueOf('receipt'), []);
  await assert.rejects(P.queueMessage('receipt', 'Keep this draft', 'expired'), { status: 412 });
});

test('step ID and its execution constraints survive removing a duplicate and adding a step', async t => {
  P.applyPlanFrame('edit', fixture());
  const before = P.planOf('edit');
  let payload;
  t.mock.method(globalThis, 'fetch', (path, init) => {
    assert.equal(path, '/api/plan/edit');
    payload = JSON.parse(init.body);
    const steps = editedSteps(payload.steps, before.steps);
    return Response.json({ plan: { ...before, steps, updatedAt: '2026-04-04T00:00:00.002Z' } });
  });
  const updated = [{ ...before.steps[1], text: 'Write __init__.py' }, { id: 'temp', text: 'Check the file' }];
  await P.planEdit('edit', before, updated);
  const after = P.planOf('edit');
  assert.equal(payload.expectedUpdatedAt, before.updatedAt);
  assert.equal(after.steps[0].id, 's2');
  assert.notEqual(after.steps[1].id, 's2');
  assert.match(planAsPrompt(after), /Write __init__\.py \(Only in scratch directory\)/);
  assert.doesNotMatch(planAsPrompt(after), /In docs only/);
  P.applyPlanFrame('edit', before);
  assert.equal(P.planOf('edit'), after);
  await assert.rejects(P.planEdit('edit', before, updated), /latest plan/);
  assert.equal(P.currentStep({ steps: [{ state: 'done' }, { state: 'failed' }, { state: 'pending' }] }), 2);
});

test('invalid edits are refused before saving, and the host rejects oversized requests independently', async t => {
  t.mock.method(globalThis, 'fetch', () => assert.fail('invalid edit reached the network'));
  for (const invalid of [Array(41).fill({ text: 'Step' }), [{ text: 'X'.repeat(141) }], [{ text: 'Step', detail: 'x'.repeat(221) }]]) {
    await assert.rejects(P.planEdit('limits', fixture(), invalid), /limits/);
    assert.throws(() => editedSteps(invalid), { code: 'plan-steps' });
  }
  const store = new PlanStore();
  const plan = store.create('same-time', fixture());
  const first = plan.updatedAt;
  store.update('same-time', p => { p.state = 'approved'; });
  assert.ok(plan.updatedAt > first, 'even a same-millisecond revision must invalidate the review');
});

test('a goal starts in Ask first only in the reviewed chat, and a failed approval remains recoverable there', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-plan-review-'));
  const fake = installFakeHostFetch(createChatStore({dir}));
  try {
    globalThis.document ??= { addEventListener() {}, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
    globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, addListener() {} });
    globalThis.location ??= { hash: '#/chat' };
    const chats = globalThis.fetch;
    const runs = [];
    globalThis.fetch = async (path, init) => {
      if (path === '/api/plan/approve') return Response.json({ plan: { ...fixture(), state: 'approved' }, prompt: 'Run the plan' });
      if (path === '/api/plan/start-goal' || path === '/api/chat/stream') {
        const body = JSON.parse(init.body);
        runs.push({path, ...body});
        const frame = path === '/api/plan/start-goal' ? { type: 'done' } : { type: 'error', message: 'Unavailable' };
        return new Response(JSON.stringify({ ...frame, requestId: body.requestId }) + '\n');
      }
      return chats(path, init);
    };
    const S = await load("export * from './src/lib/store'; export {applyPlanFrame} from './src/lib/plan';");
    await S.loadChatsFromHost();
    const a = S.newSession().id, b = S.newSession().id;
    const session = id => S.getState().sessions.find(s => s.id === id);
    for (const id of [a, b]) S.setChatPreferences(id, { mode: 'plan' });
    S.applyPlanFrame(a, fixture());
    await S.startPlanGoal('wrong-plan', a);
    await S.startPlanGoal(fixture().id, a);
    assert.equal(runs.length, 1);
    assert.equal(runs[0].sessionId, a);
    assert.equal(runs[0].mode, 'manual');
    assert.equal(runs[0].planRevision, fixture().updatedAt);
    assert.equal(session(b).preferences.mode, 'plan');
    S.applyPlanFrame(b, fixture());
    await S.approvePlan(b, fixture().id);
    assert.equal(runs[1].sessionId, b);
    assert.equal(runs[1].mode, 'manual');
    assert.deepEqual(session(b).messages.at(-1).planRun, { id: fixture().id, state: 'rejected' });
    assert.equal(runs.length, 2, 'no replay on failure');
    await S.flushSessions();
  } finally { fake.restore(); rmSync(dir, { recursive: true, force: true }); }
});

test('words after /goal typed during a reply: the host did them, the page says so in the chat, and nothing waits', async t => {
  const answer = { ok: true, command: 'goal', text: 'Paused. Your files stay as they are.', said: [{ text: 'Paused. Your files stay as they are.', key: 'x' }] }, waits = [{ id: 'm', text: 'other', deliverAt: 'step' }]; let got; P.applyQueueFrame('typed', waits);
  t.mock.method(globalThis, 'fetch', async () => Response.json(answer)); assert.equal(await P.queueMessage('typed', '/goal pause', 'r', x => { got = x; }), true); assert.deepEqual([got.text, P.queueOf('typed')], [answer.text, waits]);
  const S = await load("export * from './src/lib/store';"), { id } = S.newSession(); S.rememberReceipt(id, got); const s = S.getState().sessions.find(x => x.id === id); assert.deepEqual(s.messages.map(m => [m.role, m.content]), [['assistant', answer.text]]); assert.ok(!s.waitingInputs?.length);
});
