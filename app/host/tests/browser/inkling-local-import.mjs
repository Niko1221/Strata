/**
 * Playwright E2E regression: an Inkling-2-Mini whose weights live outside Strata's own model folder must start.
 *
 * The Models screen's own local-file page installs such a file through Control and starts strata-inkling on it, from
 * the folder it is in. The second route to the same files - a local model registered from a folder of the person's
 * choosing ("Use a local model") - did not: the used build answered "Strata runs models on its own engine. Choose a
 * verified llama-server adapter explicitly for this imported model." for a .strata file and pushed a .gguf onto
 * PrismML. A person whose Inkling-2-Mini weights sit on another drive could not start the model at all.
 *
 * This drives the real installed app: STRATA_E2E_BASE is its address, STRATA_E2E_FILE the full path of an
 * Inkling-2-Mini .strata or .gguf that is outside the app's model directory. It uses the app's own API the way the
 * dialog does, then the browser to load it through the Model screen, and asserts the engine that really started.
 *
 *   node tests/browser/inkling-local-import.mjs
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright-core';
import { TEST_BROWSER_LAUNCH_TIMEOUT_MS, testBrowserExecutable } from '../helpers/browser-executable.mjs';

const BASE = (process.env.STRATA_E2E_BASE ?? 'http://127.0.0.1:47831').replace(/\/+$/, '');
const FILE = process.env.STRATA_E2E_FILE ?? 'C:\\Strata\\models\\Inkling-2-Mini-Unbound-Uncensored-v3.1-GSQ-RCO-IQ3_S.gguf';
const NAME = process.env.STRATA_E2E_NAME ?? 'E2E local Inkling-2-Mini';
const READY_TIMEOUT_MS = Number(process.env.STRATA_E2E_READY_MS ?? 900_000);

const log = (...parts) => console.log('[e2e]', ...parts);

const browser = await chromium.launch({ executablePath: testBrowserExecutable(), timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS });
const context = await browser.newContext({ viewport: { width: 1440, height: 1000 } });
const page = await context.newPage();
page.setDefaultTimeout(30000);
const pageErrors = [];
page.on('pageerror', error => pageErrors.push(String(error)));

const call = async (path, body) => {
  const response = await page.request.fetch(BASE + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'content-type': 'application/json' },
    data: body === undefined ? undefined : JSON.stringify(body),
  });
  return { status: response.status(), body: await response.json().catch(() => null) };
};

try {
  // 1. Control reads the file the person pointed at, without copying it.
  const preview = await call('/api/native/local/preview', { path: FILE });
  assert.equal(preview.status, 200, `the preview route answered: ${JSON.stringify(preview.body)}`);
  assert.equal(preview.body.preview.file_set_status, 'plausible', 'Control accepted the file set');
  assert.equal(preview.body.preview.candidate_selection.family, 'inkling-2-mini', 'the file is an Inkling-2-Mini');
  log('preview ok:', preview.body.preview.candidate_selection.model);

  // 2. Register it as a local model, exactly as the "Use a local model" dialog does.
  const added = await call('/api/local-models', { path: FILE, name: NAME });
  assert.equal(added.status, 200, `the local model was registered: ${JSON.stringify(added.body)}`);
  const variantId = added.body.variantId;
  assert.ok(variantId, 'a local variant was created');
  log('local variant:', variantId);

  // 3. Load it through the route the Model screen's "Load model" button uses. This is the route that used to refuse it.
  //    The app is localised, so the press is not matched by its words; the API call is exactly what the screen makes.
  //    The Models screen unloads what runs before it loads: the RAM guard below would otherwise refuse for the
  //    memory the previous model still holds, which is a different thing from the bug this test is about.
  const running = await call('/api/native');
  for (const instance of running.body.instances ?? []) {
    const unloaded = await call(`/api/native/instances/${instance.id}/unload`, {});
    log('unload', instance.id, unloaded.status, unloaded.body?.error ?? '');
  }
  // An unload that was refused (a request still running) leaves the model in memory: wait for it to be gone.
  for (let i = 0; i < 60; i++) {
    const after = await call('/api/native');
    if (!(after.body.instances ?? []).length) break;
    await page.waitForTimeout(5000);
  }
  const load = await call(`/api/models/${encodeURIComponent(variantId)}/load`, {});
  assert.equal(load.status, 200, `the local Inkling was accepted: ${JSON.stringify(load.body)}`);
  assert.ok(load.body.nativeJob, 'an install/load job was started');
  log('load accepted, job:', load.body.nativeJob?.id ?? load.body.nativeJob);

  // The Models screen lists it in the app the person uses, with no engine refusal.
  await page.goto(`${BASE}/#/models/local?variant=${encodeURIComponent(variantId)}`, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(9000);
  const screen = await page.locator('body').innerText();
  assert.doesNotMatch(screen, /not supported by the Strata engine|llama-server adapter explicitly/, 'no engine refusal is shown');

  // 4. The app's own state says the engine that runs: strata-inkling, on the picked file, ready.
  const deadline = Date.now() + READY_TIMEOUT_MS;
  let instance = null;
  for (;;) {
    const native = await call('/api/native');
    instance = (native.body.instances ?? []).find(i => i.status === 'ready') ?? null;
    if (instance) break;
    const failed = (native.body.jobs ?? []).find(j => j.state === 'error');
    if (failed) assert.fail(`the load failed: ${failed.error ?? failed.summary}`);
    assert.ok(Date.now() < deadline, 'the model did not become ready in time');
    await page.waitForTimeout(5000);
  }
  log('ready:', instance.id, instance.model, instance.arch);
  assert.equal(instance.arch, 'inkling2_loop', 'it runs on strata-inkling, not a llama-server adapter');
  assert.match(String(instance.model ?? ''), /inkling-2-mini/i, 'the running instance is the Inkling-2-Mini');

  // 5. The engine's own start line names the file from the other folder, and the host serves through it.
  const engineLog = process.env.STRATA_E2E_ENGINE_LOG;
  if (engineLog) {
    const lines = readFileSync(engineLog, 'utf8').split('\n').filter(l => l.includes('engine started:'));
    const started = lines.at(-1) ?? '';
    log('engine start line:', started.slice(0, 160));
    assert.match(started, /strata-inkling\.exe --serve --native/, 'strata-inkling really started');
    assert.ok(started.includes(FILE.replace(/^.*[\\/]/, '')), 'it started on the picked file, from the other folder');
  }
  const served = await call('/v1/models');
  assert.equal(served.status, 200, 'the host serves a model (through the Inkling engine)');

  // 6. The Model screen in the app the person uses lists it, with no engine refusal.
  await page.goto(`${BASE}/#/models`, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(8000);
  const body = await page.locator('body').innerText();
  assert.match(body, /Inkling-2-Mini/, 'the Models screen lists the Inkling-2-Mini');
  assert.doesNotMatch(body, /not supported by the Strata engine/, 'no engine refusal is shown');
  assert.deepEqual(pageErrors, [], 'no page errors');
  log('PASS');
} finally {
  await browser.close();
}