// Run with STRATA_TEST_CHROME set to a Chromium executable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('the engine status follows the secondary line when the sidebar is open', {skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test'}, async t => {
  const vite = await createViteServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    server: {middlewareMode: true, hmr: false, proxy: {}},
    logLevel: 'error',
  });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({executablePath: process.env.STRATA_TEST_CHROME, headless: true});
  t.after(() => browser.close());
  const page = await browser.newPage({viewport: {width: 1400, height: 900}});
  page.setDefaultTimeout(7500);
  await page.route('**/api/**', route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/api/workspaces') return route.fulfill({json: {id: 'root', name: 'Work', path: ''}});
    if (path === '/api/local-models') {
      const model = {id: 'demo', local: true, name: 'Long name '.repeat(20), quant: '长会话'.repeat(30)};
      return route.fulfill({json: {variantId: model.id, library: {loaded: model.id, variants: [model]}}});
    }
    return route.fulfill({status: 404, json: {}});
  });
  await page.goto(`http://127.0.0.1:${server.address().port}/tests/fixtures/all-chats.html`, {timeout: 60000});

  const chip = page.locator('.enginechip');
  await page.locator('.nav a[title="Models"]').waitFor();
  assert.equal(await chip.count(), 0);
  // The fixture renders Sidebar without the app shell.
  await page.locator('#root').evaluate(async root => {
    await import('/src/styles/navigation.css');
    root.className = 'app';
    root.dataset.layout = 'desktop';
    const {addLocalModel, refreshMonitor} = await import('/src/lib/store.ts');
    await addLocalModel('demo');
    await refreshMonitor(async () => ({phase: 'generating', history: []}));
    await document.fonts.ready;
  });
  await page.locator('.enginechip[data-state="busy"]').waitFor();
  const dot = chip.locator('.enginechip__dot');
  assert.equal(await dot.count(), 1);
  const title = await chip.locator('.enginechip__title').boundingBox();
  const sub = await chip.locator('.enginechip__sub').boundingBox();
  const mark = await dot.boundingBox();
  assert.ok(Math.abs(mark.y + mark.height / 2 - sub.y - sub.height / 2) < 1);
  assert.ok(mark.x - (sub.x + sub.width) >= 4, 'space for the halo');
  assert.ok(Math.abs(mark.x + mark.width - title.x - title.width) < 1);

  for (const hidden of [true, false]) {
    await page.locator('#root').evaluate(async (root, hide) => {
      const {toggleRail} = await import('/src/lib/store.ts');
      toggleRail();
      root.dataset.sidebarHidden = String(hide);
    }, hidden);
    await page.locator(hidden ? '.nav[inert]' : '.nav:not([inert])').waitFor({state: 'attached'});
    await dot.waitFor({state: hidden ? 'hidden' : 'visible'});
  }
  await chip.press('Enter');
  await page.waitForURL(/models/);
});
