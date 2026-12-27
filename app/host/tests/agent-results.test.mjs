import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { apply, projectResults } from '../server/agent/plugins/strata-results.mjs';
import { apply as applyContext } from '../server/agent/plugins/strata-context.mjs';
import { actionObservation } from '../server/visual-browser-snapshot.mjs';

const log = Array.from({ length: 200 }, (_, i) => i === 109 ? 'FAIL test-110 expected quantity 24, received 12' :
  'PASS test-' + String(i + 1).padStart(3, '0') + ' parsed the report and checked row count, column count and totals').join('\n');
const refOf = text => /ref="([0-9a-f]{20})"/.exec(text)?.[1];

test('the real gateway projects a test log and reads original evidence only from the owning session', {
  timeout: 60000, skip: !process.env.STRATA_HARNESS_DIR,
}, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-results-'));
  const workspacePath = join(dir, 'ws');
  mkdirSync(workspacePath);
  const target = join(workspacePath, 'report.log');
  writeFileSync(target, log);
  const worker = await startScriptedWorker({ chunkDelayMs: 1 });
  const agent = createAgentBridge({ dataDir: dir, connections: () => [],
    localInstances: () => [{ id: 'm', label: 'Scripted', modelId: 'scripted-model', baseUrl: worker.url, context: 32768 }] });
  t.after(async () => {
    await agent.close(); await worker.close();
    rmSync(dir, { recursive: true, force: true, maxRetries: 4 });
  });
  const run = async (id, name, args) => {
    const start = worker.requests.length;
    const frames = [];
    await agent.runTurn({ chatId: id, message: 'SCRIPT:call ' + name + ' ' + JSON.stringify(args),
      workspacePath, mode: 'manual', onFrame: f => frames.push(f) });
    assert.ok(worker.requests.length > start + 1, JSON.stringify(frames.filter(f => f.type === 'error')));
    return JSON.parse(worker.requests.at(-1).raw).messages.filter(m => m.role === 'tool').at(-1).content;
  };
  const text = await run('first', 'read', { file_path: target });
  assert.match(text.slice(0, 100), /Test log preview/);
  assert.match(text, /FAIL test-110/);
  assert.doesNotMatch(text, /PASS test-089/);
  const ref = refOf(text);
  assert.ok(ref);
  writeFileSync(target, 'changed');
  await agent.closeRuntime();
  const args = { ref, line: 92, count: 1 };
  assert.match(await run('first', 'result_range', args), /89: PASS test-089/);
  assert.match(await run('second', 'result_range', args), /unavailable in this session/);
});

function fixture(name = 'bash', text = log, params = {}) {
  const part = { id: 'tool-call', type: 'tool-call', name, arguments: JSON.stringify(params) };
  const message = Object.freeze({ id: 'message-1', role: 'tool', toolCallId: part.id, content: [{ type: 'text', text }] });
  const sessionId = 'owner';
  const options = { sessionId, tools: [{ name }, { name: 'result_range' }],
    messages: [{ role: 'assistant', content: [part] }, message] };
  const entries = [{ type: 'tool/call', data: { ...part, callId: part.id } }, { type: 'tool/result', data: { message } }];
  return { options, message, entries };
}

function retriever(entries, enabled = true, id = 'owner') {
  let tool;
  apply({ tools: { register: def => { tool = def; }, get: () => enabled } });
  return args => tool.execute(args, { agent: { session: { id, log: entries } }, signal: new AbortController().signal });
}

test('a fork keeps inherited evidence intact while an independent agent receives usable previews', async () => {
  const { options } = fixture('bash', log);
  const adapter = { modelOf: () => ({}), streamWithSnapshot: req => req };
  const provider = 'fixture';
  const llm = {
    adapters: new Map([[provider, { adapter }]]),
    prepareCall: async () => ({ stream: req => adapter.streamWithSnapshot(req) }),
  };
  const events = {};
  applyContext({ llm, on: (name, fn) => { events[name] = fn; }, inject: () => {} });
  const { stream } = await llm.prepareCall({ provider });
  for (const [id, inheritedEventCount] of [['fork', 2], ['owner', 0]]) {
    events['agent/status']({ agent: { session: { id, inheritedEventCount } }, status: 'running' });
  }
  assert.equal(stream({ ...options, sessionId: 'fork' }).messages.at(-1).content[0].text, log);
  assert.ok(refOf(stream(options).messages.at(-1).content[0].text));
});

test('retains the first, middle and last diagnostics including non-zero exit, stderr and timeout', () => {
  const text = 'ERROR setup\n' + log + '\n[stderr]\nUnexpected value\n[timed out after 3500ms]\n[exit code: 1]';
  for (const kind of ['bash', 'pwsh', 'job_output']) {
    const { options, message } = fixture(kind, text);
    const out = projectResults(options).messages.at(-1).content[0].text;
    assert.ok(out.length < text.length / 2);
    for (const evidence of ['ERROR setup', 'FAIL test-110', '[stderr]', 'Unexpected value', '[timed out after 3500ms]', '[exit code: 1]']) assert.ok(out.includes(evidence));
    assert.equal(message.content[0].text, text);
    assert.equal(projectResults(options).messages.at(-1).content[0].text, out);
  }
  const { options } = fixture('bash', 'Compiling source file\n'.repeat(500) + 'fatal: broken manifest');
  assert.match(projectResults(options).messages.at(-1).content[0].text, /Build log preview.*fatal: broken manifest/s);
});

test('preserves a middle npm failure or failed status field even when the tail looks healthy', () => {
  const steps = 'Compiling module with long name\n'.repeat(200);
  const build = fixture('bash', steps + 'npm ERR! missing dependency\n' + steps);
  const view = projectResults(build.options).messages.at(-1).content[0].text;
  assert.match(view, /Build log preview.*npm ERR! missing dependency/s);
  const records = Array.from({ length: 100 }, (_, id) => ({ id, payload: 'a'.repeat(80) }));
  Object.assign(records[50], { ok: false, exitCode: 23, status: 'FAILED_VALIDATION' });
  records[70].statusCode = 503;
  const json = fixture('bash', JSON.stringify(records, null, 2));
  const text = projectResults(json.options).messages.at(-1).content[0].text;
  assert.match(text, /100 records/);
  for (const field of ['"id": 50,', '"ok": false', '"exitCode": 23', 'FAILED_VALIDATION', '"id": 70,', '"statusCode": 503']) assert.ok(text.includes(field));
});

test('grep excerpts preserve each file heading and never wrap a capped native search', () => {
  const text = 'Found 140 matches\n\nfirst.ts\n' + ('Line 123: alpha ' + 'a'.repeat(80) + '\n').repeat(70) +
    '\nsecond.ts\n' + ('Line 456: beta ' + 'b'.repeat(80) + '\n').repeat(70);
  const excerpt = projectResults(fixture('grep', text).options).messages.at(-1).content[0].text;
  assert.match(excerpt, /Search preview.*first\.ts.*Line 123: alpha.*second\.ts.*Line 456: beta/s);
  for (const [tool, footer] of [['grep', 'Full grep result stored at: report'],
    ['glob', 'Showing 100 of 401 paths. Full sorted result stored at: report'],
    ['grep', 'The complete result could not be saved; narrow pattern, path, or include to see more.']]) {
    const { options } = fixture(tool, text + '\n(' + footer + ')');
    assert.equal(projectResults(options), options);
  }
});

test('leaves explicit ranges, unsupported result types and interrupted or incomplete observations intact', () => {
  for (const { options } of [
    fixture('read', log, { file_path: 'file.txt' }), fixture('read', log, { file_path: 'test.log', limit: 500 }),
    fixture('read', log, { file_path: 'test.log', offset: 1 }), fixture('read', log, { file_path: 'test.log', offset: 30 }),
    fixture('web_fetch'), fixture('result_range'), fixture('job_output', 'undetected content '.repeat(2000)),
    fixture('pwsh', log + '\n[output truncated; full output: (unavailable)]'),
    fixture('bash', log + '\n[sandbox: file access denied under plan mode]'),
    fixture('bash', log + '\n[still running after 100ms; moved to background job X]'),
    fixture('bash', log + '\n' + 'x'.repeat(10000)), fixture('bash', 'FAIL many repeated errors in this task\n'.repeat(1000)),
  ]) assert.equal(projectResults(options), options);
  const { options } = fixture();
  for (const extra of [{ tools: [] }, { sessionId: undefined }, { purpose: 'compaction' }]) {
    const opts = { ...options, ...extra };
    assert.equal(projectResults(opts), opts);
  }
});

test('range tool rejects invalid, expired and foreign evidence, including copied messages from a fork', async () => {
  const text = log.replaceAll('\n', '\r\n');
  const { entries, options } = fixture('grep', text);
  const out = projectResults(options).messages.at(-1).content[0].text;
  assert.match(out, /Search preview/);
  const ref = refOf(out);
  const get = retriever(entries);
  const args = { ref, line: 99, count: 2 };
  assert.equal(await get(args), text.split('\n').slice(98, 100).join('\n'));
  for (const invalid of [{ line: 0 }, { line: 9999 }, { count: 101 }, { count: 0 }, { line: 1.5 },
    { count: 100 }, { ref: 'something/../../../unreadable' }]) await assert.rejects(get({ ...args, ...invalid }));
  await assert.rejects(retriever(entries, false)(args), /unavailable/);
  await assert.rejects(retriever(entries, true, 'fork')(args), /unavailable/);
  entries.length = 0;
  await assert.rejects(get(args), /unavailable/);
});

test('range retrieval follows the recorded call, never a later reuse of its ID or an ambiguous legacy match', async () => {
  const { entries, options } = fixture();
  const args = { ref: refOf(projectResults(options).messages.at(-1).content[0].text), line: 42, count: 1 };
  const [call, result] = entries;
  const duplicate = { ...call, seq: 1, data: { ...call.data, name: 'write' } };
  const linked = { ...result, seq: 2, sourceEventSeqs: [0] };
  const get = retriever([{ ...call, seq: 0 }, duplicate, linked]);
  assert.equal(await get(args), log.split('\n')[41]);
  for (const links of [[1], [2], [-1], [null], [], undefined]) {
    linked.sourceEventSeqs = links;
    await assert.rejects(get(args), /unavailable/);
  }
});

function snapshot() {
  return {
    title: 'Settings', url: 'https://example.test/a', excerpt: 'Settings',
    viewport: { width: 900, height: 600, scrollY: 0, docHeight: 1400 },
    elements: Array.from({ length: 28 }, (_, i) => ({ ref: 'e' + (i + 1), name: 'Preference ' + i,
      role: 'button', tag: 'button', inViewport: true, rect: { x: 5, y: i * 18, width: 42, height: 18 } })),
  };
}

test('browser action reports changed controls, text and fresh refs while explicit snapshots stay complete', () => {
  const session = { consoleErrors: [] };
  const before = snapshot(), after = snapshot();
  const full = actionObservation(session, before);
  after.elements[1].expanded = true;
  after.elements[3].selected = true;
  after.elements[4].disabled = true;
  after.elements[8].checked = false;
  after.excerpt = 'Changed preference. Saved.';
  after.elements.push({ ...before.elements.at(-1), ref: 'e29', role: 'alert', name: 'Saved' });
  session.consoleErrors.push('Network timeout');
  const delta = actionObservation(session, after, true);
  assert.ok(delta.length < full.length);
  assert.doesNotMatch(delta, /@e1 button/);
  for (const key of ['[expanded]', '[selected]', '[unchecked]', '[disabled]', 'Saved.', '@e29 alert', 'Network timeout', 'browser_snapshot']) assert.ok(delta.includes(key));
  const removed = actionObservation(session, before, true);
  assert.match(removed, /Removed refs: @e29/);
  assert.match(actionObservation(session, before), /@e1 button/);
  assert.match(actionObservation({}, before, true), /@e1 button/);
});

test('browser resets to a full observation on navigation, stale refs, viewport changes and periodically', () => {
  for (const mutate of [s => s.url += '#new', s => s.viewport.height++, s => s.elements[0].name = 'New button',
    s => s.elements[5].ref = 'e99', s => s.elements.reverse()]) {
    const session = {}, next = snapshot();
    actionObservation(session, snapshot());
    mutate(next);
    assert.doesNotMatch(actionObservation(session, next, true), /Page changes only/);
  }
  const session = {};
  actionObservation(session, snapshot());
  for (let n = 0; n < 4; n++) assert.match(actionObservation(session, snapshot(), true), /Page changes only/);
  assert.doesNotMatch(actionObservation(session, snapshot(), true), /Page changes only/);
});

test('structured JSON and git excerpts retain error and hunk identities and preserve access to omitted records', async () => {
  const json = JSON.stringify(Array.from({ length: 60 }, (_, i) => ({ id: i, payload: 'john'.repeat(30),
    status: i === 31 ? 'failed' : 'ready' })), null, 2);
  const { options, entries } = fixture('bash', json);
  const text = projectResults(options).messages.at(-1).content[0].text;
  assert.match(text, /60 records/);
  assert.match(text, /"status": "failed"/);
  assert.equal(await retriever(entries)({ ref: refOf(text), line: 42, count: 1 }), json.split('\n')[41]);
  const diff = 'diff --git a/readme.md b/readme.md\n--- a/readme.md\n+++ b/readme.md\n@@ -1,1 +1,301 @@\n--- old\n+++ new\n' +
    '+hello world from the build\n'.repeat(300);
  const result = projectResults(fixture('pwsh', diff).options).messages.at(-1).content[0].text;
  assert.match(result, /Git diff preview/);
  assert.match(result, /\+301 \/ -1/);
  assert.match(result, /@@ -1,1 \+1,301 @@/);
  const bad = fixture('bash', json.slice(0, -2));
  assert.equal(projectResults(bad.options), bad.options);
});
