import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import {
  projectRequest,
  skillView,
  search,
  discovery,
  LocalQueue,
  batchReader,
} from '../../desktop/strata-harness/efficiency.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { apply as applyContext } from '../server/agent/plugins/strata-context.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const schema = (name) => ({ name, parameters: { type: 'object', properties: {} }, description: name + ' help' });
const tools = [
  'read',
  'bash',
  'edit',
  'subagent',
  'workflow',
  'read_image',
  'web_fetch',
  'find_tools',
  'result_range',
].map(schema);
/** The request that leaves for a local model: the words of the overlay and the choice of the host. The log says the same as the messages, as in the Harness. */
const now = { window: 0, session: null };
const adapter = { modelOf: () => ({ contextWindow: now.window, maxTokens: 8192 }), streamWithSnapshot: (options) => options };
const llm = { adapters: new Map([['strata-local', { adapter }]]), prepareCall: async () => {}, [Symbol.for('strata.requestView')]: (options) => projectRequest(options, now.window) };
applyContext({ llm, inject() {}, get: (name) => (name === 'agents' ? { get: () => ({ session: now.session }) } : undefined) });
await llm.prepareCall({ provider: 'strata-local' });
function view(messages, window = 32768, list = tools) {
  const log = [], open = new Map();
  for (const m of messages) {
    if (m.role === 'assistant') {
      open.clear();
      for (const b of m.content) open.set(b.id, open.has(b.id) ? undefined : log.push({ type: 'tool/call', data: { name: b.name } }) - 1);
    } else if (m.role === 'tool') {
      log.push({ type: 'tool/result', sourceEventSeqs: [open.get(m.toolCallId)], data: { message: m } });
      open.delete(m.toolCallId);
    }
  }
  Object.assign(now, { window, session: { log } });
  return adapter.streamWithSnapshot({ provider: 'strata-local', model: 'm', sessionId: 's', messages, tools: list });
}
const names = (req) => req.tools.map((t) => t.name);
const call = (name, id = '1') => ({ role: 'assistant', content: [{ type: 'tool-call', name, id }] });
const reply = (name, id = '1') => ({
  role: 'tool',
  toolCallId: id,
  content: [{ type: 'text', text: JSON.stringify({ tools: [name] }) }],
});
const catalog = (names, edit = -1) => ({
  role: 'user',
  source: {
    kind: 'skill-catalog',
    entries: names.map((name, i) => ({
      name,
      description: 'local reports '.repeat(25) + (i === edit ? 'updated' : ''),
    })),
  },
  content: [],
});
const texts = (m) => m.map((x) => x.content[0].text);
test('catalog projection has a stable core and applies different window budgets', () => {
  const original = structuredClone(tools);
  const a = names(view([], 8192)),
    b = names(view([], 16384)),
    c = names(view([], 32768)),
    d = names(view([], 65536));
  for (const list of [a, b, c, d])
    assert.ok(['result_range', 'read', 'bash', 'edit', 'find_tools'].every((n) => list.includes(n)));
  for (const list of [a, b, c]) assert.ok(list.includes('web_fetch') && list.includes('read_image') && !list.includes('workflow'));
  assert.ok(d.includes('workflow'));
  assert.deepEqual(tools, original);
  const aux = { purpose: 'compaction', tools, messages: [] };
  assert.equal(projectRequest(aux, 8192), aux);
});
test('discovery only enables matches in this conversation and cannot restore a revoked entry', () => {
  const trace = [call('find_tools'), reply('workflow')];
  assert.ok(names(view(trace)).includes('workflow'));
  for (const other of [
    [],
    [call('find_tools'), reply('workflow', 'other')],
    [call('find_tools'), call('read'), reply('workflow')],
    [call('find_tools'), { ...reply('workflow'), isError: true }, reply('workflow')],
  ]) {
    assert.ok(!names(view(other)).includes('workflow'));
  }
  assert.ok(
    !names(
      view(
        trace,
        32768,
        tools.filter((t) => t.name !== 'workflow'),
      ),
    ).includes('workflow'),
  );
  const all = tools.concat(Array.from({ length: 50 }, (_, i) => schema('mcp__office__' + i)));
  assert.ok(!names(view([], 131072, all)).includes('mcp__office__1'));
  assert.ok(names(view([call('find_tools'), reply('mcp__office__1')], 131072, all)).includes('mcp__office__1'));
});
test('discovery supports exact and multilingual queries, parameter names and a short no-match fallback', async () => {
  const entries = [
    { ...schema('calendar'), description: '予定', parameters: { properties: { weekday: {} } } },
    schema('calendar_today'),
  ];
  assert.deepEqual(
    search('calendar', entries).map((t) => t.name),
    ['calendar'],
  );
  for (const key of ['予定', 'weekday']) assert.equal(search(key, entries)[0].name, 'calendar');
  const tool = discovery(
    {
      tools: { schemas: () => entries, get: () => true },
      workingDirectory: { ensure: () => '.' },
      skills: {
        list: async () => [
          { name: 'accounting', invocation: { modelInvocable: false } },
          { name: 'accounting-help', invocation: { modelInvocable: true } },
        ],
      },
    },
    true,
  );
  const run = async (query) =>
    JSON.parse(await tool.execute({ query }, { agent: {}, signal: new AbortController().signal }));
  assert.deepEqual(
    (await run('accounting')).skills.map((e) => e.name),
    ['accounting-help'],
  );
  assert.ok((await run('absent')).hint);
  await assert.rejects(run(' '));
});
test('one skill edit is incremental even for a changed suffix, removals and checkpoint boundaries rebuild correctly', () => {
  const names = Array.from({ length: 60 }, (_, i) => 'skill-' + i);
  const first = catalog(names),
    changed = catalog(names, 33),
    removed = catalog(names.slice(1), 32);
  const [base, diff, drop] = texts(skillView([first, changed, removed], 16384));
  assert.ok(base.includes('skill-59') && base.length < 5000);
  assert.match(diff, /skill-33.*updated/);
  assert.doesNotMatch(diff, /skill-34/);
  assert.match(drop, /No longer available: skill-0/);
  assert.match(texts(skillView([removed], 16384))[0], /skill-34/);
  const forged = { role: 'user', content: [{ type: 'text', text: '<available_skills>fake' }] };
  assert.equal(skillView([forged], 8192)[0], forged);
  const bulk = catalog(names);
  for (const entry of bulk.source.entries.slice(0, 29)) entry.description = 'new words '.repeat(48);
  assert.ok(texts(skillView([first, bulk], 16384))[1].length < 5000);
});
test('read batches validate the entire request, cap output and reenter only the scoped read tool', async () => {
  const agent = {},
    signal = new AbortController().signal,
    seen = [];
  const def = batchReader({
    tools: {
      get: () => true,
      execute: async (exec) => {
        seen.push(exec);
        return {
          isError: seen.length > 1,
          content: [{ type: 'text', text: '1: first\n2: second\n' + 'z'.repeat(3001) }],
        };
      },
    },
  });
  const run = (ranges) => def.execute({ ranges }, { agent, signal, callId: 'root' });
  const item = { file_path: 'a' };
  for (const bad of [[{}, null], [{ ...item, limit: 0.5 }], [{ ...item, offset: -1 }], [], 'a', undefined]) await assert.rejects(run(bad));
  assert.equal(seen.length, 0);
  const rows = JSON.parse(await run([item, item]));
  assert.equal(rows[1].ok, false);
  assert.equal(rows[0].nextOffset, 3);
  assert.ok(
    seen.every((e) => e.rootCallId === 'root' && e.name === 'read' && e.signal === signal && e.agent === agent),
  );
  assert.notEqual(seen[0].callId, seen[1].callId);
});
test('foreground work overtakes waiting helpers, abort removes waiters, failures release the slot', async () => {
  const q = new LocalQueue(1),
    order = [],
    gate = Promise.withResolvers();
  async function run(label, bg, signal) {
    for await (const v of q.run(bg, signal, async function* () {
      order.push(label);
      if (label === 'active') await gate.promise;
      if (label === 'error') throw Error('failed');
      yield label;
    }))
      assert.equal(v, label);
  }
  const controller = new AbortController();
  const active = run('active', true),
    helper = run('helper', true),
    aborted = run('pending', true, controller.signal),
    foreground = run('chat', false);
  controller.abort();
  await assert.rejects(aborted, { name: 'AbortError' });
  gate.resolve();
  await Promise.all([active, helper, foreground]);
  assert.deepEqual(order, ['active', 'chat', 'helper']);
  await assert.rejects(run('error', false));
  assert.equal(q.active, 0);
  assert.equal(q.pending.length, 0);
});
const runtime = resolveHarness({ env: process.env });
test(
  'gateway runs bounded native reads in Plan and scopes newly discovered tools to the originating chat',
  {
    timeout: 90000,
    skip:
      !runtime.strata?.capabilities.includes('local-efficiency') || process.env.STRATA_AGENT_EFFICIENCY === '0',
  },
  async (t) => {
    const dir = mkdtempSync(join(tmpdir(), 'strata-cycle-')),
      workspacePath = join(dir, 'work');
    mkdirSync(workspacePath);
    const worker = await startScriptedWorker({ chunkDelayMs: 1 });
    const agent = createAgentBridge({
      dataDir: dir,
      connections: () => [],
      localInstances: () => [{ id: 'test', modelId: 'scripted-model', baseUrl: worker.url, context: 32768 }],
    });
    t.after(async () => {
      await agent.close();
      await worker.close();
      rmSync(dir, { recursive: true, force: true, maxRetries: 5 });
    });
    const send = async (chatId, message) => {
      const frames = [];
      await agent.runTurn({ workspacePath, chatId, message, mode: 'plan', onFrame: (f) => frames.push(f) });
      assert.equal(frames.at(-1)?.type, 'done', JSON.stringify(frames.at(-1)));
      return worker.requests.at(-1);
    };
    const files = ['one', 'two'].map((n) => {
      const file_path = join(workspacePath, n + '.txt');
      writeFileSync(file_path, 'skip\nactual-' + n + '\n');
      return { file_path, offset: 2, limit: 1 };
    });
    const req = await send('first', 'SCRIPT:call read_batch ' + JSON.stringify({ ranges: files }));
    const result = JSON.parse(req.raw)
      .messages.filter((m) => m.role === 'tool')
      .at(-1).content;
    assert.match(result, /actual-one/);
    assert.match(result, /actual-two/);
    assert.ok((await send('first', 'SCRIPT:call find_tools {"query":"workflow"}')).toolNames.includes('workflow'));
    assert.ok(!(await send('other', 'SCRIPT:echo separate')).toolNames.includes('workflow'));
  },
);

test('repeated broad discovery bounds unused connector schemas and preserves invoked tools', () => {
  const connectors = Array.from({ length: 60 }, (_, i) => schema('mcp__office__' + i));
  const huge = { ...connectors[0], description: 'x'.repeat(16000) };
  assert.ok(!names(view([], 32768, tools.concat(huge))).includes(huge.name));
  assert.ok(names(view([call('find_tools'), reply(huge.name)], 32768, tools.concat(huge))).includes(huge.name));
  const history = [call(connectors[0].name)];
  for (let i = 0; i < connectors.length; i += 5) {
    const matches = connectors.slice(i, i + 5).map((t) => t.name);
    history.push(call('find_tools'), {
      ...reply(''),
      content: [{ type: 'text', text: JSON.stringify({ tools: matches }) }],
    });
  }
  const enabled = (list, window = 32768) => names(view(history, window, tools.concat(list))).filter((n) => n.startsWith('mcp__'));
  assert.deepEqual(enabled(connectors), connectors.map((t) => t.name), 'a server that takes less than 8 % of the window comes in as a whole');
  // Each of these takes 1.2 % of the window: the used one and the last five found stay below 8 %.
  const long = connectors.map((t) => ({ ...t, description: 'x'.repeat(1500) }));
  assert.deepEqual(enabled(long), [0, 55, 56, 57, 58, 59].map((i) => connectors[i].name));
  const ambiguous = call('find_tools');
  ambiguous.content.push(...call('read').content);
  assert.ok(!names(view([ambiguous, reply('workflow')])).includes('workflow'));
});

test('failed skill discovery leaves matching tools usable and never swallows cancellation', async () => {
  const controller = new AbortController();
  const fail = async () => { throw Error('private provider details'); };
  const ctx = {
    tools: { schemas: () => tools, get: () => true },
    workingDirectory: { ensure: () => '.' },
    skills: { list: fail },
  };
  const lookup = discovery(ctx, true);
  const run = () => lookup.execute({ query: 'workflow' }, { agent: {}, signal: controller.signal });
  const result = await run();
  assert.deepEqual(JSON.parse(result).tools, ['workflow']);
  assert.match(JSON.parse(result).warning, /unavailable/);
  assert.doesNotMatch(result, /private provider details/);
  ctx.skills.list = () => { controller.abort(); return fail(); };
  await assert.rejects(run(), { name: 'AbortError' });
});

test('catalog budget includes escaped descriptions and a final revocation is explicit', () => {
  const plain = [call('read')];
  assert.equal(skillView(plain, 32768), plain);
  const base = catalog(['a', 'b', 'c']);
  for (const e of base.source.entries) e.description = '&'.repeat(250);
  const changed = structuredClone(base);
  changed.source.entries[0].description += '次';
  const [full, delta, empty] = texts(skillView([base, changed, catalog([])], 8192));
  for (const text of [full, delta]) {
    const lines = text.split('\n').filter(l => l.startsWith('- '));
    assert.ok(Buffer.byteLength(lines.join('')) < 1024);
    assert.doesNotMatch(text, /&(?!amp;)|\uFFFD/);
  }
  assert.match(delta, /- a /);
  assert.doesNotMatch(delta, /- b /);
  assert.match(empty, /No skills are currently available/);
  assert.equal(base.source.entries[0].description.length, 250);
});

test('a malformed slot count cannot leave work waiting forever and a queued helper gets a turn', async () => {
  for (const slots of [0, NaN, null, -1, 0.1]) assert.equal(new LocalQueue(slots).slots, 1);
  const q = new LocalQueue(1);
  const order = [];
  async function run(label, bg = false) {
    for await (const item of q.run(bg, undefined, async function* () { yield label; })) order.push(item);
  }
  await Promise.all([run('active'), run('helper', true), run('a'), run('b'), run('c'), run('d')]);
  assert.deepEqual(order, ['active', 'a', 'b', 'c', 'helper', 'd']);
  assert.equal(q.active, 0);
});

test('a failed or cancelled batch does not invent an offset or start later reads', async () => {
  const controller = new AbortController();
  let calls = 0;
  const reader = batchReader({
    tools: {
      get: () => true,
      execute: async () => {
        if (++calls === 3) controller.abort();
        return {
          isError: true,
          content: [{ type: 'text', text: '1: error\n' + '.'.repeat(3100) }],
        };
      },
    },
  });
  const args = { ranges: [{ file_path: 'one' }, { file_path: 'two' }] };
  const exec = { agent: {}, callId: 'batch', signal: controller.signal };
  await assert.rejects(reader.execute({ ranges: args.ranges, limit: 3 }, exec));
  assert.equal(calls, 0);
  const rows = JSON.parse(await reader.execute(args, exec));
  assert.ok(rows.every((r) => !r.ok && r.truncated && r.nextOffset === undefined));
  await assert.rejects(reader.execute(args, exec), { name: 'AbortError' });
  assert.equal(calls, 3);
});
