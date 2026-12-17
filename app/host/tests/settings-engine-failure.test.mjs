// Exercise the real Settings component and native job polling, with no engine or update server.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { createServer } from 'vite';
import { chromium } from 'playwright-core';

test('About reports a failed engine job after accepting Update, once and only for that attempt', {
  skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test',
}, async t => {
  // The picture test can be serving on Vite's default port in the same run.
  const server = await createServer({
    root: fileURLToPath(new URL('..', import.meta.url)), logLevel: 'error',
    server: { host: '127.0.0.1', port: 5180, strictPort: false },
  });
  t.after(() => server.close());
  await server.listen();
  const browser = await chromium.launch({ executablePath: process.env.STRATA_TEST_CHROME, headless: true });
  t.after(() => browser.close());
  const page = await browser.newPage();
  const previous = { id: 'old', kind: 'update-engine', state: 'error', error: 'Earlier failure', startedAt: '2026-01-01T00:00:00Z' };
  const jobs = [previous];
  let submitted;
  const attempt = { id: 'new', kind: 'update-engine', state: 'running', summary: 'Downloading…', startedAt: '2026-01-02T00:00:00Z' };
  await page.route('**/api/**', route => {
    const path = new URL(route.request().url()).pathname;
    if (path === '/api/native') return route.fulfill({ json: {
      available: true, version: '0.1.83', capabilities: { componentUpdates: true }, installed: { engine: { version: '0.1.67' }, models: [] }, instances: [], jobs,
    } });
    if (path === '/api/updates/check') return route.fulfill({ json: {
      checkedAt: new Date().toISOString(), strata: { status: 'current' }, engine: { status: 'available', message: 'A new engine is available (3 MB).' },
    } });
    if (path === '/api/native/operations') {
      submitted = route.request().postDataJSON();
      jobs.push(attempt);
      return route.fulfill({ status: 202, json: attempt });
    }
    return route.abort();
  });
  await page.goto(`http://127.0.0.1:${server.httpServer.address().port}/tests/fixtures/settings-updates.html`);
  const button = name => page.getByRole('button', { name, exact: true });
  const dialog = page.getByRole('dialog');
  await page.getByText('Earlier failure').waitFor();
  assert.equal(await dialog.count(), 0);
  await button('Check for updates').click();
  await button('Update available').click();
  await button('Update').click();
  await dialog.waitFor({ state: 'hidden' });
  assert.deepEqual(submitted, { kind: 'update-engine' });
  Object.assign(attempt, { state: 'error', error: 'A model that was not started from this app is running, so nothing was changed. Stop it, then update the engine again.', details: 'Example model on port 8080' });
  await page.getByRole('dialog', { name: 'The engine was not updated' }).waitFor();
  await dialog.getByText(attempt.error, { exact: true }).waitFor();
  await dialog.getByText('Details').click();
  await dialog.getByText(attempt.details).waitFor();
  await button('Close').click();
  await dialog.waitFor({ state: 'hidden' });
  await page.getByRole('alert').getByText(attempt.error).waitFor();
  await page.reload();
  await page.getByText(attempt.error, { exact: true }).waitFor();
  assert.equal(await dialog.count(), 0);
});
