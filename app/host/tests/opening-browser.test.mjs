import test from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';
import { build } from 'vite';

const options = { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test' };
test('the opening screen and Reload work while production CSS is pending, before the app starts', options, async t => {
  // Keep the real HTML and Vite asset ordering. Replace the app with a probe
  // that records whether its first render could see the stylesheet.
  const { output } = await build({
    logLevel: 'error', build: { write: false },
    plugins: [{
      name: 'opening-probe',
      load(id) {
        if (id.endsWith('/src/main.tsx')) return `
          import './styles/kit/tokens.css';
          window.styled = !!getComputedStyle(document.documentElement).getPropertyValue('--st-font');
        `;
      },
    }],
  });
  const browser = await chromium.launch({ executablePath: process.env.STRATA_TEST_CHROME });
  t.after(() => browser.close());
  await Promise.all(['light', 'dark'].map(async theme => {
    const page = await browser.newPage({ colorScheme: theme });
    const css = Promise.withResolvers();
    let held = false;
    await page.route('**/*', async route => {
      const filename = new URL(route.request().url()).pathname.slice(1) || 'index.html';
      const asset = output.find(item => item.fileName === filename);
      if (!asset) return route.abort();
      if (filename.endsWith('.css')) {
        held = true;
        await css.promise;
      }
      const contentType = filename.endsWith('.html') ? 'text/html' : filename.endsWith('.css') ? 'text/css' : 'text/javascript';
      await route.fulfill({ contentType, body: asset.code ?? asset.source });
    });
    const url = 'http://127.0.0.1/#/chat/fixture';
    try {
      await page.goto(url, { waitUntil: 'commit' });
      await page.waitForFunction(() => performance.getEntriesByName('first-contentful-paint').length, undefined, { timeout: 5000 });
      const retry = page.locator('#open-retry');
      await retry.waitFor({ timeout: 8000 });
      assert.equal(held, true);
      assert.equal(await page.evaluate(() => window.styled), undefined);
      assert.equal(await retry.getAttribute('href'), url);
      assert.equal(await page.locator('#opening').evaluate(el => getComputedStyle(el).backgroundColor),
        theme === 'dark' ? 'rgb(14, 17, 19)' : 'rgb(249, 250, 251)');
    } finally { css.resolve(); }
    await page.waitForLoadState('load');
    assert.equal(await page.evaluate(() => window.styled), true);
  }));
});
