/** Exercise the production bundle against an isolated Host and its native catalog fixture. */
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { chromium } from 'playwright-core';
import { TEST_BROWSER_LAUNCH_TIMEOUT_MS, testBrowserExecutable } from '../helpers/browser-executable.mjs';

function localOrigin(name) {
  const url = new URL(process.env[name]);
  assert.equal(url.protocol, 'http:');
  assert.equal(url.hostname, '127.0.0.1');
  return url.origin;
}

async function makePage(browser, origin, { path = '/', prepare } = {}) {
  const page = await browser.newPage({ locale: 'en-US', viewport: { width: 1440, height: 960 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(30000);
  // The isolated test hosts serve their assets locally. Intercept only
  // the external network so localhost requests do not pause in Playwright.
  await page.route(/^https?:\/\/(?!127\.0\.0\.1(?::\d+)?\/)/, route => route.abort());
  await prepare?.(page);
  const response = await page.goto(origin + path, { waitUntil: 'domcontentloaded', timeout: 30000 });
  assert.equal(response.status(), 200);
  const asset = await page.locator('script[type="module"][src]').first().getAttribute('src');
  assert.match(asset, /^\/assets\/.+\.js$/, 'production asset was loaded');
  return { page, errors };
}

test('actual Host connection and model/settings navigation in the production bundle', { timeout: 240000 }, async () => {
  const host = localOrigin('STRATA_E2E_HOST');
  const preview = localOrigin('STRATA_E2E_PREVIEW');
  assert.notEqual(preview, host);
  const server = await chromium.launchServer({
    executablePath: testBrowserExecutable(), timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS,
    args: ['--disable-gpu', '--disable-background-networking'],
  });
  try {
    const browser = await chromium.connect(server.wsEndpoint(), { timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS });
    const actual = await makePage(browser, host);
    await actual.page.getByRole('button', { name: 'New chat', exact: true }).click();
    const report = await actual.page.request.get(host + '/api/native', { timeout: 15000 });
    assert.ok(report.ok());
    assert.equal(typeof (await report.json()).available, 'boolean');
    assert.deepEqual(actual.errors, []);
    await actual.page.close();

    const { page, errors } = await makePage(browser, preview);
    await page.getByRole('button', { name: 'More', exact: true }).click();
    await page.getByText('Settings', { exact: true }).click();
    const settings = page.getByRole('dialog', { name: 'Settings', exact: true });
    await settings.getByText('Context and memory', { exact: true }).click();
    await settings.getByText('Memory documents', { exact: true }).first().waitFor();
    await page.keyboard.press('Escape');
    await settings.waitFor({ state: 'hidden' });

    const modelChip = page.getByRole('button', { name: /Qwen3\.8-Flash-Next.+GPU 1/ });
    await modelChip.click();
    await page.locator('button.enginechip[aria-current=page]').waitFor();
    await page.getByRole('button', { name: 'New chat', exact: true }).click();
    await page.locator('button.enginechip[aria-current=page]').waitFor({ state: 'hidden' });
    await page.waitForURL(/#\/chat(?:\/|$)/);
    assert.deepEqual(errors, []);
    if (process.env.STRATA_E2E_SCREENSHOT) await page.screenshot({ path: process.env.STRATA_E2E_SCREENSHOT });
  } finally {
    await server.kill();
  }
});

test('the production GGUF import opens the explicit BasinKV setup', { timeout: 120000 }, async () => {
  const preview = localOrigin('STRATA_E2E_PREVIEW');
  const server = await chromium.launchServer({
    executablePath: testBrowserExecutable(), timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS,
    args: ['--disable-gpu', '--disable-background-networking'],
  });
  try {
    const browser = await chromium.connect(server.wsEndpoint(), { timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS });
    const localPath = 'C:/fixture/basinkv-qwen36.gguf';
    const { page, errors } = await makePage(browser, preview, {
      path: '/#/models/local-import',
      prepare: async page => {
        await page.route('**/api/models', async route => {
          const response = await route.fetch({ timeout: 10000 });
          const library = await response.json();
          await route.fulfill({ json: { ...library, variants: [], loaded: null } });
        });
        await page.route('**/api/native/local/preview', async route => {
          assert.deepEqual(route.request().postDataJSON(), { path: localPath });
          await route.fulfill({ json: { path: localPath, preview: {
            file_kind: 'gguf', file_count: 1, total_bytes: 262144,
            file_set_status: 'plausible', issues: [], candidate_selection: { family: 'qwen36', model: 'q2_0' },
          } } });
        });
      },
    });
    await page.getByPlaceholder('Full path to the folder or the file').fill(localPath);
    await page.getByRole('button', { name: 'Check files', exact: true }).click();
    await page.getByRole('button', { name: 'Try with llama-server', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Try with BasinKV', exact: true }).click();
    await page.getByRole('dialog', { name: 'Use a local model', exact: true }).waitFor();
    assert.deepEqual(errors, []);
    if (process.env.STRATA_E2E_BASINKV_SCREENSHOT) {
      await page.screenshot({ path: process.env.STRATA_E2E_BASINKV_SCREENSHOT, timeout: 15000 });
    }
  } finally {
    await server.kill();
  }
});
