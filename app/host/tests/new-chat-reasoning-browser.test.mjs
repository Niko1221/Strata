// Run with STRATA_TEST_CHROME set to a Chromium executable.
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';
import { effortOf, QWEN4_LOCAL_EFFORTS } from '../server/agent/profile.mjs';

test('new Qwen4 chats show the effort that the Max preference sends', {skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test'}, async t => {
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
  const page = await browser.newPage({locale: 'en-US'});
  page.setDefaultTimeout(7500);
  const instance = {id: 'qwen', arch: 'qwen4exp_q4_lite', model: 'qwen4-35b-a3b', apiModelId: 'qwen4-35b-a3b', label: 'Qwen4-35B-A3B', status: 'ready', gpus: []};
  await page.route('**/api/**', route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/api/native') return route.fulfill({json: {available: true, defaultId: instance.id, instances: [instance], jobs: [], catalog: {families: []}}});
    if (path === '/api/chat/stream') return route.fulfill({contentType: 'application/x-ndjson', body: '{"type":"done","finishReason":"stop"}\n'});
    return route.fulfill({json: {}});
  });
  const ready = page.waitForResponse(r => r.url().endsWith('/api/native'));
  await page.goto(`http://127.0.0.1:${server.address().port}/tests/fixtures/new-chat-reasoning.html`);
  await ready;
  const defaultEffort = page.getByRole('combobox', {name: 'How deeply a new chat thinks'});
  const reasoning = page.getByRole('button', {name: /^Reasoning effort:/});
  await defaultEffort.click();
  await page.getByRole('option', {name: 'Max', exact: true}).click();
  await page.getByRole('button', {name: 'Reasoning effort: X-High', exact: true}).waitFor();
  await page.getByRole('button', {name: 'Start test chat'}).click();

  const sent = page.waitForRequest(r => r.url().endsWith('/api/chat/stream'));
  await page.getByRole('button', {name: 'Send test prompt'}).click();
  const effort = (await sent).postDataJSON().thinking;
  assert.equal(effort, 'Max');
  assert.equal(QWEN4_LOCAL_EFFORTS[effortOf(effort)], 'xhigh');
  assert.equal(await reasoning.getAttribute('aria-label'), 'Reasoning effort: X-High');

  await reasoning.click();
  const xhigh = page.getByRole('menuitemradio', {name: 'X-High', exact: true});
  await xhigh.waitFor();
  assert.equal(await xhigh.getAttribute('aria-checked'), 'true');
  await page.getByRole('menuitemradio', {name: 'Low', exact: true}).click();
  await page.getByRole('button', {name: 'Reasoning effort: Low', exact: true}).waitFor();

  await defaultEffort.click();
  await page.getByRole('option', {name: 'Off', exact: true}).click();
  assert.equal(await reasoning.getAttribute('aria-label'), 'Reasoning effort: Low');
  await page.getByRole('button', {name: 'Start test chat'}).click();
  await page.getByRole('button', {name: 'Reasoning effort: Off', exact: true}).waitFor();
});
