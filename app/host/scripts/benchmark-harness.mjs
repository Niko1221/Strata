/** Run with Node 24, from anywhere. Only uses synthetic tasks and a local scripted worker. */
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';

import assert from 'node:assert/strict';

const runtime = process.env.STRATA_HARNESS_DIR && resolve(process.env.STRATA_HARNESS_DIR);
if (!runtime) throw Error('Set STRATA_HARNESS_DIR to the staged runtime first');
const bundle = JSON.parse(readFileSync(join(runtime, 'BUNDLE.json')));
assert.ok(['0.2.0','0.2.1','0.4.0'].includes(bundle.strata.version));
const root = mkdtempSync(join(tmpdir(), 'strata-replay-'));
const inherit = Object.fromEntries(
  ['PATH', 'PATHEXT', 'SystemRoot', 'WINDIR', 'COMSPEC', 'LANG']
    .filter((k) => process.env[k])
    .map((k) => [k, process.env[k]]),
);
for (const k of Object.keys(process.env)) delete process.env[k];
Object.assign(process.env, {
  ...inherit,
  HOME: root,
  USERPROFILE: root,
  APPDATA: root,
  LOCALAPPDATA: root,
  DSH_TELEMETRY_DISABLED: '1',
  TMPDIR: root,
  TEMP: root,
  TMP: root,
  LANG: 'en_US.UTF-8',
  STRATA_HARNESS_DIR: runtime,
});
const { createAgentBridge } = await import('../server/agent/agent-bridge.mjs');
const { startScriptedWorker } = await import('../tests/helpers/scripted-worker.mjs');
const bytes = (x) => Buffer.byteLength(typeof x === 'string' ? x : JSON.stringify(x));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const model = 'qwen4-35b-a3b',
  context = 32768;
async function run(n, helpers = true) {
  const dir = join(root, 'profile-' + n + '-' + Number(helpers)),
    workspacePath = join(dir, 'ws'),
    skills = join(dir, 'skills');
  for (const d of [workspacePath, skills]) mkdirSync(d, { recursive: true });
  const skill = (i, suffix = '') => {
    const name = 'report-format-' + String(i).padStart(3, '0'),
      sd = join(skills, name);
    mkdirSync(sd, { recursive: true });
    const description =
      'Prepare the monthly print layout for group ' +
      i +
      '. ' +
      'Keep columns and row totals in view. '.repeat(5) +
      suffix;
    writeFileSync(
      join(sd, 'SKILL.md'),
      [
        '---',
        'name: ' + name,
        'description: ' + JSON.stringify(description),
        '---',
        '',
        'Private body marker for skill ' + i,
        '',
      ].join('\n'),
    );
  };
  for (let i = 0; i < n; ++i) skill(i);
  const target = join(workspacePath, 'test-output.log');
  const log = Array.from({ length: 200 }, (_, i) =>
    i === 109
      ? 'FAIL test-110 expected quantity 24, received 12'
      : 'PASS test-' +
        String(1 + i).padStart(3, '0') +
        ' parsed the report and checked row count, column count and totals',
  ).join('\n');
  writeFileSync(target, log);
  const worker = await startScriptedWorker({ model, chunkDelayMs: 1, serial: true });
  const agent = createAgentBridge({
    dataDir: dir,
    connections: () => [],
    ...(!helpers
      ? { tools: () => ({ off: new Set(['helpers']), search: { provider: 'builtin', key: '' }, servers: {} }) }
      : {}),
    skillsDir: () => skills,
    localInstances: () => [{ id: 'm', label: 'Scripted', modelId: model, baseUrl: worker.url, context }],
  });
  const turns = [];
  const send = async (message, mode = 'manual', chatId = 'trial') => {
    const start = worker.requests.length,
      frames = [];
    const started = performance.now();
    await agent.runTurn({ chatId, workspacePath, mode, message, onFrame: (f) => frames.push(f) });
    const reqs = worker.requests.slice(start).map((r) => JSON.parse(r.raw));
    assert.ok(reqs.length, JSON.stringify(frames.filter((f) => f.type === 'error')).slice(0, 320));
    assert.equal(frames.at(-1)?.type, 'done');
    const end = frames.at(-1),
      usage = end.agentUsage;
    assert.equal(usage.requests, reqs.length);
    turns.push({
      modelRequests: reqs.length,
      reported: usage.reported,
      requestBytes: reqs.reduce((sum, r) => sum + bytes(r), 0),
      wallMs: Math.round(performance.now() - started),
      firstTextMs: usage.firstTextMs,
      retries: usage.retries || 0,
    });
    return reqs;
  };
  try {
    const [a] = await send('SCRIPT:echo first');
    const [b] = await send('SCRIPT:echo next');
    const tools = a.tools || [];
    const system = (r) => r.messages.filter((m) => ['system', 'developer'].includes(m.role));
    const metrics = (r) => ({
      requestBytes: bytes(r),
      toolArrayBytes: bytes(r.tools || []),
      systemArrayBytes: bytes(system(r)),
      skillNameMentions: (JSON.stringify(r.messages).match(/report-format-\d{3}/g) || []).length,
      skillNames: new Set(JSON.stringify(r.messages).match(/report-format-\d{3}/g)).size,
      skillBodyIncluded: JSON.stringify(r.messages).includes('Private body marker'),
      toolsSameAsFirst: same(a.tools, r.tools),
      systemSameAsFirst: same(system(a), system(r)),
      keepsFirstMessages: same(a.messages, r.messages.slice(0, a.messages.length)),
      toolResultBytes: r.messages.filter((m) => m.role === 'tool').reduce((s, m) => s + bytes(m.content), 0),
      includesFailure: JSON.stringify(r.messages).includes('FAIL test-110'),
    });
    const output = {
      helpers,
      skillCount: n,
      turns,
      toolCount: tools.length,
      first: metrics(a),
      second: metrics(b),
      ...(n ? {} : { declarations: tools.map((t) => [t.function.name, bytes(t)]).sort((a, b) => b[1] - a[1]) }),
    };
    if (!helpers) return output;
    if (n) {
      skill(5, 'Custom footer for group 5.');
      await new Promise((resolve) => setTimeout(resolve, 1250));
      const [c] = await send('SCRIPT:echo third');
      const updates = c.messages.filter((m) => JSON.stringify(m).includes('Custom footer'));
      assert.equal(updates.length, 1);
      output.skillUpdateBytes = bytes(updates[0]);
      output.afterEdit = { ...metrics(c), sawEdit: JSON.stringify(c.messages).includes('Custom footer') };
    } else {
      const [p] = await send('SCRIPT:echo plan', 'plan', 'plan-chat');
      output.plan = { ...metrics(p), toolCount: p.tools.length };
      const read = await send('SCRIPT:call read ' + JSON.stringify({ file_path: target }));
      const follow = await send('SCRIPT:echo after-log');
      assert.ok(metrics(follow.at(-1)).includesFailure);
      const logMsg = read
        .at(-1)
        .messages.find((m) => m.role === 'tool' && JSON.stringify(m).includes('FAIL test-110'));
      output.projectedMessageBytes = bytes(logMsg);
      assert.ok(bytes(logMsg) < bytes(log) / 2);
      output.log = { fileBytes: bytes(log), readRequests: read.map(metrics), followup: metrics(follow.at(-1)) };
    }
    return output;
  } finally {
    await agent.close();
    await worker.close();
  }
}
try {
  const results = {
    node: process.version,
    platform: process.platform,
    harness: bundle.strata.version,
    commit: bundle.commit,
    modelLabel: model,
    context,
    units: 'UTF-8 compact JSON bytes. Scripted loopback, no inference or tokenizer.',
    runs: [],
  };
  for (const n of [0, 60]) results.runs.push(await run(n));
  results.runs.push(await run(0, false));
  const [clean, library, without] = results.runs;
  for (const scenario of results.runs) {
    assert.ok(
      scenario.second.toolsSameAsFirst && scenario.second.systemSameAsFirst && scenario.second.keepsFirstMessages,
    );
    assert.ok(!scenario.first.skillBodyIncluded);
    assert.equal(scenario.first.skillNames, scenario.skillCount);
    assert.equal(scenario.second.skillNameMentions, scenario.skillCount);
  }
  assert.ok(library.afterEdit.sawEdit && library.afterEdit.keepsFirstMessages);
  assert.equal(library.afterEdit.skillNameMentions, library.skillCount + 1);
  assert.equal(clean.log.readRequests.at(-1).toolResultBytes, clean.log.followup.toolResultBytes);
  assert.equal(clean.plan.toolsSameAsFirst, true);
  const removed = clean.declarations.filter(([name]) => !without.declarations.some(([n]) => name === n));
  const reduction = clean.first.toolArrayBytes - without.first.toolArrayBytes;
  assert.ok(reduction > 0);
  results.helperComparison = {
    removed: removed.map(([name]) => name),
    removedDeclarationBytes: reduction,
    percentOfToolArray: Number(((100 * reduction) / clean.first.toolArrayBytes).toFixed(2)),
  };
  // Project the same known schemas at multiple widths, with the staged overlay.
  const { pathToFileURL } = await import('node:url');
  const { verifyComponent } = await import('../server/agent/strata-runtime.mjs');
  verifyComponent(runtime);
  const { projectRequest } = await import(pathToFileURL(join(runtime, 'strata/efficiency.mjs')));
  const { syntheticProjection } = await import('./benchmark-projection.mjs');
  results.syntheticProjection = syntheticProjection(projectRequest);
  results.processPeakKiB = process.resourceUsage().maxRSS;
  results.timingNote =
    'Scripted gateway only, milliseconds include startup and host scheduling. Peak RSS is for the benchmark process only. No model latency or VRAM estimates.';
  console.log(JSON.stringify(results, null, 2));
} finally {
  rmSync(root, { recursive: true, force: true, maxRetries: 4 });
}
