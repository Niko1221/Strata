// Run with STRATA_TEST_CHROME set to a Chromium executable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('the engine status follows the secondary line and remains visible in the rail', {skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test'}, async t => {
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
  await page.route('**/api/**', route => new URL(route.request().url()).pathname === '/api/workspaces'
    ? route.fulfill({json: {id: 'root', name: 'Work', path: ''}}) : route.fulfill({status: 404, json: {}}));
  await page.goto(`http://127.0.0.1:${server.address().port}/tests/fixtures/all-chats.html`, {timeout: 60000});

  const chip = page.locator('.enginechip');
  await chip.waitFor();
  // The fixture renders Sidebar without the app shell.
  await page.locator('#root').evaluate(root => { root.className = 'app'; });
  await chip.evaluate(button => {
    button.dataset.state = 'busy';
    button.querySelector('.enginechip__title').textContent = 'Long name '.repeat(20);
    button.querySelector('.enginechip__sub').textContent = 'Working · ' + '长会话'.repeat(30);
  });
  const dot = chip.locator('.enginechip__dot');
  assert.equal(await dot.count(), 1);
  const title = await chip.locator('.enginechip__title').boundingBox();
  const sub = await chip.locator('.enginechip__sub').boundingBox();
  const mark = await dot.boundingBox();
  assert.ok(Math.abs(mark.y + mark.height / 2 - sub.y - sub.height / 2) < 1);
  assert.ok(mark.x - (sub.x + sub.width) >= 4, 'space for the halo');
  assert.ok(Math.abs(mark.x + mark.width - title.x - title.width) < 1);

  await page.locator('#root').evaluate(async root => {
    root.dataset.rail = 'true';
    await Promise.all(root.getAnimations().map(animation => animation.finished));
  });
  assert.equal(await chip.locator('.enginechip__sub').isVisible(), false);
  assert.ok(await dot.isVisible());
  const rail = await chip.boundingBox();
  const light = await dot.boundingBox();
  assert.ok(light.x >= rail.x + 4 && light.x + light.width <= rail.x + rail.width - 4);
  assert.ok(light.y >= rail.y + 4 && light.y + light.height <= rail.y + rail.height - 4);
});
