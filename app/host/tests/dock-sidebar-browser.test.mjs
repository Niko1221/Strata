// Run with npm run build and STRATA_TEST_CHROME set to a Chromium executable.
import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { once } from 'node:events';
import { existsSync } from 'node:fs';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { chromium } from 'playwright-core';

const root = fileURLToPath(new URL('../', import.meta.url));
const executablePath = process.env.STRATA_TEST_CHROME;
const skip = (!executablePath || !existsSync(join(root, 'dist/index.html')))
  && 'run npm run build and set STRATA_TEST_CHROME to run the browser test';

test('narrow desktop chat navigation can dock without changing the mobile overlay', { skip }, async () => {
  const profile = await mkdtemp(join(tmpdir(), 'strata-sidebar-'));
  const workspace = join(profile, 'workspace');
  await mkdir(workspace);
  const listener = createServer().listen(0, '127.0.0.1');
  await once(listener, 'listening');
  const port = listener.address().port;
  await new Promise(resolve => listener.close(resolve));
  const base = `http://127.0.0.1:${port}`;
  const host = fork(join(root, 'server/index.mjs'), [], { cwd: root, silent: true, env: {
    ...process.env, STRATA_PORT: String(port), STRATA_BIND: '127.0.0.1', STRATA_REAL_ENGINE: '0',
    STRATA_HOME: profile, STRATA_DATA_DIR: join(profile, 'data'), STRATA_COMPONENTS_DIR: join(profile, 'components'),
    STRATA_SETTINGS_FILE: join(profile, 'settings.json'), STRATA_NATIVE_REPO: join(profile, 'no-engine'),
    STRATA_NO_ACQUIRE: '1', STRATA_NO_BUNDLED_ENGINE: '1', STRATA_MODELS_DIR: join(profile, 'models'),
    STRATA_WORKSPACE: workspace, STRATA_DOCUMENTS_DIR: join(profile, 'documents'),
  } });
  host.stdout.resume();
  host.stderr.resume();
  let browser;
  try {
    const [ready] = await once(host, 'message', { signal: AbortSignal.timeout(20_000) });
    assert.deepEqual(ready, { type: 'strata-ready', port });
    const html = await (await fetch(base)).text();
    const token = html.match(/<meta name="strata-token" content="([^"]+)">/)?.[1];
    assert.ok(token);
    async function post(path, body) {
      const response = await fetch(base + path, { method: 'POST', headers: {
        'Content-Type': 'application/json', Origin: base, 'X-Strata-Token': token, 'X-Strata-Client': 'ui',
      }, body: JSON.stringify(body) });
      assert.equal(response.status, 200, path);
    }
    await post('/api/setup/step', { step: 4, flowVersion: 2, dismissed: true });
    const createdAt = '2026-01-01T10:00:00.000Z';
    await post('/api/chats/import', { sessions: ['First chat', 'Second chat'].map((title, i) => ({
      id: `dock-${i}`, title, workspace, createdAt, updatedAt: createdAt, tokensIn: 0, tokensOut: 0, messages: [],
    })) });
    browser = await chromium.launch({ executablePath, headless: true });
    const page = await browser.newPage({ viewport: { width: 1200, height: 1920 }, locale: 'en-US', reducedMotion: 'reduce' });
    page.setDefaultTimeout(7500);
    const nav = page.locator('aside.nav');
    const scrim = page.locator('.nav-scrim');
    const position = () => nav.evaluate(node => getComputedStyle(node).position);
    const selectChat = name => nav.locator('a.navsession').filter({ hasText: name }).click();

    await page.goto(`${base}/#/chat/dock-0`);
    await page.getByRole('button', { name: 'Show sidebar' }).click();
    assert.equal(await position(), 'fixed');
    await selectChat('Second chat');
    await scrim.waitFor({ state: 'detached' });

    await page.goto(`${base}/#/chat/dock-1?settings=1`);
    await page.getByRole('searchbox', { name: 'Search settings' }).fill('Dock sidebar');
    const setting = page.getByRole('switch', { name: 'Dock sidebar in narrow windows' });
    assert.equal(await setting.getAttribute('aria-checked'), 'false');
    await setting.click();
    await page.goto(`${base}/#/chat/dock-1`);
    await selectChat('First chat');
    await page.waitForURL(/dock-0$/);
    assert.notEqual(await position(), 'fixed');
    assert.equal(await scrim.count(), 0);
    await page.getByRole('button', { name: 'Hide sidebar' }).click();
    await page.getByRole('button', { name: 'Show sidebar' }).click();

    await page.setViewportSize({ width: 767, height: 900 });
    await nav.waitFor({ state: 'hidden' });
    await page.getByRole('button', { name: 'Open navigation' }).click();
    assert.equal(await position(), 'fixed');
    assert.equal(await nav.getAttribute('role'), 'dialog');
  } finally {
    await browser?.close();
    if (host.exitCode === null && host.signalCode === null) {
      const exited = once(host, 'exit', { signal: AbortSignal.timeout(20_000) });
      host.kill('SIGTERM');
      await exited;
    }
    await rm(profile, { recursive: true, force: true });
  }
});
