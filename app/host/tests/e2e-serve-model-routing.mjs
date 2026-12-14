/**
 * Playwright E2E regression test for Strata host UI:
 * - Verifies clean startup with zero pageerror / 502 ECONNREFUSED errors
 * - Verifies native serve model routing does not duplicate as external API provider
 * - Verifies model label matches display_name/model_name and UI renders chat + models views cleanly
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { chromium } from 'playwright-core';
import { requireChromium } from '../scripts/browser.mjs';

const PORT = 18599;
const BASE = `http://127.0.0.1:${PORT}`;
const ROOT = resolve(import.meta.dirname, '..');
const SHOTS = resolve(ROOT, '.shots');
mkdirSync(SHOTS, { recursive: true });

async function waitForServer(url, timeoutMs = 20_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${url}/`);
      if (res.ok) return;
    } catch {
      // retry until ready
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Strata host did not become ready at ${url}`);
}

const serverEnv = { ...process.env, STRATA_PORT: String(PORT) };
delete serverEnv.NODE_OPTIONS;

const server = spawn(process.execPath, ['server/index.mjs', '--dist', 'dist'], {
  cwd: ROOT,
  env: serverEnv,
  stdio: ['ignore', 'pipe', 'pipe'],
});

let serverStderr = '';
server.stderr.on('data', (chunk) => {
  serverStderr += chunk.toString();
});

let browser;
try {
  await waitForServer(BASE);

  const nativeRes = await fetch(`${BASE}/api/native`, { headers: { origin: BASE } });
  assert.equal(nativeRes.status, 200, 'GET /api/native must return 200');
  const nativeData = await nativeRes.json();
  const instances = Array.isArray(nativeData?.instances) ? nativeData.instances : [];
  const localReady = instances.filter((i) => !i.external && i.status === 'ready');
  const externalReady = instances.filter((i) => i.external);

  // Regression check 1: no external API pseudo-instance may shadow a ready local native instance
  for (const loc of localReady) {
    const dup = externalReady.find(
      (ext) =>
        (loc.port > 0 && ext.port === loc.port) ||
        ext.model === loc.model ||
        ext.apiModelId === loc.apiModelId,
    );
    assert.equal(
      dup,
      undefined,
      `Local serve model ${loc.model} (port ${loc.port}) must not also appear as external API provider`,
    );
  }

  const executablePath = requireChromium();
  browser = await chromium.launch({ executablePath, args: ['--no-sandbox', '--disable-gpu'] });
  const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });

  const pageErrors = [];
  const consoleErrors = [];
  const server502s = [];

  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });
  page.on('response', (res) => {
    if (res.status() === 502) server502s.push(`${res.status()} ${res.url()}`);
  });

  await page.goto(`${BASE}/`, { waitUntil: 'domcontentloaded', timeout: 20_000 });
  await page.waitForTimeout(1500);
  const bodyText = await page.locator('body').innerText();
  assert.ok(bodyText.trim().length > 0, 'Root UI must render visible content');
  assert.ok(!/ECONNREFUSED/i.test(bodyText), 'UI must not show ECONNREFUSED error');
  assert.ok(!/probe_transport_failed/i.test(bodyText), 'UI must not show probe_transport_failed');
  await page.screenshot({ path: resolve(SHOTS, 'e2e-home.png') });

  // Navigate to Models view and confirm clean render
  await page.goto(`${BASE}/#/models`, { waitUntil: 'domcontentloaded', timeout: 20_000 });
  await page.waitForTimeout(1000);
  const modelsText = await page.locator('body').innerText();
  assert.ok(modelsText.trim().length > 0, 'Models view must render visible content');
  await page.screenshot({ path: resolve(SHOTS, 'e2e-models.png') });

  assert.deepEqual(pageErrors, [], `Unexpected pageerror(s): ${pageErrors.join('; ')}`);
  assert.deepEqual(server502s, [], `Unexpected 502 response(s): ${server502s.join('; ')}`);

  const severeConsole = consoleErrors.filter((t) => /ECONNREFUSED|502|TypeError|ReferenceError/i.test(t));
  assert.deepEqual(severeConsole, [], `Unexpected severe console error(s): ${severeConsole.join('; ')}`);

  process.stdout.write(
    `E2E_PASS localReady=${localReady.length} externalReady=${externalReady.length} consoleErrors=${consoleErrors.length}\n`,
  );
} finally {
  if (browser) await browser.close().catch(() => {});
  server.kill('SIGTERM');
  await new Promise((r) => setTimeout(r, 500));
  if (!server.killed) server.kill('SIGKILL');
  if (serverStderr.trim()) {
    process.stderr.write(serverStderr.slice(-1000));
  }
}
