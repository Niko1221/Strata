// A time-skip step works from its own line of the plan. The person's request, with its rules, has to be in every step of both versions,
// and no step may change the folder of the person before Keep.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { finish, rig, until } from './helpers/plans-rig.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';
import { createForkTimeskip } from '../server/timeskip-fork.mjs';

const HARNESS = process.env.STRATA_HARNESS_DIR;
const skip = !HARNESS || !resolveHarness({ env: process.env }).ok ? 'STRATA_HARNESS_DIR is not set to a built Harness' : false;

test('every step of a time-skip run holds the request with its rules', { skip }, async t => {
  const worker = await startScriptedWorker({});
  const dir = mkdtempSync(join(tmpdir(), 'strata-tsr-')), project = join(dir, 'project');
  mkdirSync(project); writeFileSync(join(project, 'keep.txt'), 'original');
  const bridge = createAgentBridge({ dataDir: join(dir, 'data'), localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  const ts = createForkTimeskip({ agent: bridge, dir: join(dir, 'ts'), notify: () => {} });
  t.after(async () => { await bridge.close(); await worker.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  const run = ts.start({ prompt: 'Build the shop. Never touch prices.json. SCRIPT:planreply', workspace: project, choice: { instanceId: 'i' }, slots: 2 });
  let state = ts.status(run.id);
  for (const end = Date.now() + 90_000; !['completed', 'failed'].includes(state.phase) && Date.now() < end; state = ts.status(run.id)) await new Promise(r => setTimeout(r, 100));
  assert.equal(state.phase, 'completed', state.error);
  const steps = worker.requests.map(q => JSON.stringify(q)).filter(s => /You are on step \d of \d/.test(s));
  assert.ok(steps.length >= 3, `${steps.length} step requests`);
  assert.equal(steps.filter(s => !s.includes('prices.json')).length, 0, 'step requests without the rule');
});

test('a step that names the folder of the person, by tool and by shell, changes nothing there before Keep; the copy can be written', { skip }, async t => {
  // Beside TEMP, not in it: programs in the closed box may write to TEMP. On Linux that is the whole of /tmp.
  const win = process.platform === 'win32', folder = mkdtempSync(join(win ? dirname(tmpdir()) : dirname(dirname(fileURLToPath(new URL('.', import.meta.url)))), 'person-')), at = name => join(folder, name);
  t.after(() => rmSync(folder, { recursive: true, force: true })); writeFileSync(at('app.js'), 'original');
  const r = await rig(t, a => {
    if (a.step !== 1) return a.step ? null : 'Step 2.';   // which step matters most; the first one is enough here
    return [['write', { file_path: at('new.txt'), content: 'by a step' }], [win ? 'pwsh' : 'bash', { command: win ? `Set-Content -Path '${at('app.js')}' -Value 'by a step'` : `echo 'by a step' > '${at('app.js')}'`, description: 'Change it' }],
      ['write', { file_path: 'copy.txt', content: 'by a step' }]][a.results.length] ?? finish(a.results.slice(3));
  });
  const ts = createForkTimeskip({ agent: r.bridge, dir: join(r.dir, 'ts'), notify: () => {} }), { id } = ts.start({ prompt: 'Change the colour in app.js', workspace: folder, choice: { instanceId: 'i' }, slots: 2 });
  await until(() => existsSync(join(r.dir, 'ts', id, 'A', 'copy.txt')) || ts.status(id).phase === 'failed'); assert.equal(ts.status(id).error ?? null, null);
  assert.deepEqual([readFileSync(at('app.js'), 'utf8'), readdirSync(folder)], ['original', ['app.js']]);
  await ts.stop(id);
});
