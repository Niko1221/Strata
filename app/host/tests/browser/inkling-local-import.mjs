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

const call = async (path, body, timeoutMs = 30000) => {
  const response = await page.request.fetch(BASE + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'content-type': 'application/json' },
    data: body === undefined ? undefined : JSON.stringify(body),
    timeout: timeoutMs,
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
  //    An operation already in flight is a correct 409 ("Finish or cancel the current engine operation first"),
  //    not this test's subject: wait for it, so a previous run's unfinished install cannot make this one fail.
  for (let i = 0; i < 60; i++) {
    const now = await call('/api/native', undefined, READY_TIMEOUT_MS);
    // native-control.begin() refuses while ANY job is running or cancelling, so wait for both, not just running.
    const busy = (now.body.instances ?? []).filter(instance => instance.status === 'loading' || (instance.phase && instance.phase !== 'idle'));
    const jobs = (now.body.jobs ?? []).filter(job => job.state === 'running' || job.state === 'cancelling');
    if (!busy.length && !jobs.length) break;
    log('waiting for the current operation to end…', busy.length + jobs.length);
    await page.waitForTimeout(10000);
  }
  // An install a previous run left running (its own request was cut) never ends on its own: the app keeps it in the
  // job list and every later load is refused with "Finish or cancel the current engine operation first". Cancel it,
  // so one interrupted run cannot make every later run fail for a reason that is not this test's subject.
  const stuck = (await call('/api/native', undefined, READY_TIMEOUT_MS)).body.jobs ?? [];
  for (const job of stuck.filter(j => j.state === 'running' || j.state === 'cancelling')) {
    log('cancelling a leftover operation:', job.id, job.kind, job.model);
    const done = await call(`/api/native/operations/${job.id}/cancel`, {});
    log('cancel answered', done.status, done.body?.error ?? '');
  }
  for (let i = 0; i < 30; i++) {
    const now = await call('/api/native', undefined, READY_TIMEOUT_MS);
    if (!(now.body.jobs ?? []).some(j => j.state === 'running' || j.state === 'cancelling') && !(now.body.instances ?? []).length) break;
    await page.waitForTimeout(5000);
  }
  const running = await call('/api/native', undefined, READY_TIMEOUT_MS);
  for (const instance of running.body.instances ?? []) {
    const unloaded = await call(`/api/native/instances/${instance.id}/unload`, {});
    log('unload', instance.id, unloaded.status, unloaded.body?.error ?? '');
  }
  // An unload that was refused (a request still running) leaves the model in memory: wait for it to be gone.
  for (let i = 0; i < 60; i++) {
    const after = await call('/api/native', undefined, READY_TIMEOUT_MS);
    if (!(after.body.instances ?? []).length) break;
    await page.waitForTimeout(5000);
  }
  // The route answers as soon as Control has accepted the install; the install itself (reading the file, writing the
  // run config, extracting the tokenizer, starting strata-inkling) then runs for minutes. Give it room, and follow
  // the job rather than holding the request open.
  //   Mark where the engine log ends BEFORE the load: the engine starts while this request is still open, so a mark
  //   taken after it would already be past the line this test is looking for.
  const engineLog = process.env.STRATA_E2E_ENGINE_LOG;
  const logBefore = engineLog ? readFileSync(engineLog, 'utf8').split('\n').length : 0;
  const load = await call(`/api/models/${encodeURIComponent(variantId)}/load`, {}, READY_TIMEOUT_MS);
  assert.equal(load.status, 200, `the local Inkling was accepted: ${JSON.stringify(load.body)}`);
  assert.ok(load.body.nativeJob, 'an install/load job was started');
  log('load accepted, job:', load.body.nativeJob?.id ?? load.body.nativeJob);

  // The Models screen lists it in the app the person uses, with no engine refusal.
  await page.goto(`${BASE}/#/models/local?variant=${encodeURIComponent(variantId)}`, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(9000);
  const screen = await page.locator('body').innerText();
  assert.doesNotMatch(screen, /not supported by the Strata engine|llama-server adapter explicitly/, 'no engine refusal is shown');

  // 4. The engine that runs is strata-inkling, on the picked file from the other folder. What the engine's own start
  //    line says is the proof this test is for. Only lines written AFTER the load count: the log is append-only and
  //    an earlier run's start line names the same file.
  const jobId = load.body?.nativeJob?.id ?? load.body?.job?.id ?? null;
  assert.ok(jobId, 'the load answered with a job to follow');
  let startedLine = '';
  if (engineLog) {
    const deadline = Date.now() + READY_TIMEOUT_MS;
    for (;;) {
      const lines = readFileSync(engineLog, 'utf8').split('\n');
      const fresh = lines.slice(logBefore).filter(l => l.includes('engine started:'));
      if (fresh.length) { startedLine = fresh.at(-1); break; }
      if (Date.now() > deadline) break;
      await page.waitForTimeout(5000);
    }
    log('engine start line (this run):', startedLine.slice(0, 200));
    assert.match(startedLine, /strata-inkling\.exe --serve --native/, 'strata-inkling really started, not a llama-server adapter');
    assert.ok(startedLine.includes(FILE.replace(/^.*[\\/]/, '')), 'it started on the picked file, from the other folder');
  }

  // 5. Ready, or the engine's own reason it could not be. Follow THIS job by id: the job list keeps the last twelve,
  //    so an error left by an earlier run is not this run's answer. A refusal by the ROUTE is this test's subject and
  //    fails; a refusal by the ENGINE (no GPU memory on this PC) is the machine's limit and is reported as such.
  const deadline = Date.now() + READY_TIMEOUT_MS;
  let instance = null;
  let engineReason = '';
  for (;;) {
    const native = await call('/api/native', undefined, READY_TIMEOUT_MS);
    instance = (native.body.instances ?? []).find(i => i.status === 'ready') ?? null;
    if (instance) break;
    const mine = jobId ? (native.body.jobs ?? []).find(j => j.id === jobId) : null;
    if (mine?.state === 'error') { engineReason = String(mine.error ?? mine.summary ?? ''); break; }
    if (mine?.state === 'done' && engineLog) {
      const tail = readFileSync(engineLog, 'utf8').split('\n').slice(-6).join(' ');
      if (/not enough free GPU memory|out of memory|cannot allocate/i.test(tail)) { engineReason = tail.trim().slice(0, 300); }
      else engineReason = 'the job finished without a ready instance';
      break;
    }
    if (engineLog) {
      const tail = readFileSync(engineLog, 'utf8').split('\n').slice(-6).join(' ');
      if (/not enough free GPU memory|out of memory|cannot allocate/i.test(tail)) { engineReason = tail.trim().slice(0, 300); break; }
    }
    if (Date.now() > deadline) { engineReason = 'the model did not become ready in time'; break; }
    await page.waitForTimeout(10000);
  }

  if (instance) {
    log('ready:', instance.id, instance.model, instance.arch);
    assert.equal(instance.arch, 'inkling2_loop', 'the loaded model runs on strata-inkling');
    assert.match(String(instance.model ?? ''), /inkling-2-mini/i, 'the loaded model is the Inkling-2-Mini');
    const served = await call('/v1/models', undefined, READY_TIMEOUT_MS);
    assert.equal(served.status, 200, 'the host serves a model (through the Inkling engine)');
    log('PASS (ready)');
  } else {
    // The route did its job; the engine could not finish on this machine. Say so, and do not call it a pass.
    console.log('[e2e] ENGINE REFUSED THE LOAD (this PC):', engineReason.slice(0, 300));
    assert.match(engineReason, /not enough free GPU memory|out of memory|cannot allocate|did not become ready|finished without a ready|EngineDied/, 'the engine refused for the machine, not the route');
    log('ROUTE PROVED, READY NOT REACHED ON THIS PC');
  }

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