/** Five-route Playwright regression against a live Host (default http://127.0.0.1:8791). */
import { chromium } from 'playwright-core';
import { TEST_BROWSER_LAUNCH_TIMEOUT_MS, testBrowserExecutable } from '../tests/helpers/browser-executable.mjs';

const base = (process.env.STRATA_URL ?? 'http://127.0.0.1:8791').replace(/\/+$/, '');
const routes = ['/#/chat', '/#/models', '/#/settings', '/#/monitor', '/#/serving'];
let pageErrors = 0;
const server = await chromium.launchServer({
  executablePath: testBrowserExecutable(),
  timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS,
  args: ['--disable-gpu', '--disable-background-networking'],
});
const browser = await chromium.connect(server.wsEndpoint(), { timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS });
const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, locale: 'en-US' });
page.setDefaultTimeout(30000);
page.on('pageerror', error => {
  pageErrors += 1;
  console.error('pageerror:', error.message);
});
const boot = await page.goto(`${base}/`, { waitUntil: 'load', timeout: 45000 });
if (!boot || boot.status() >= 500) throw new Error(`boot HTTP ${boot?.status() ?? 'failed'}`);
for (const route of routes) {
  const hash = route.startsWith('/#') ? route.slice(2) : route;
  await page.evaluate(h => {
    if (location.hash !== h) location.hash = h;
  }, hash);
  await page.waitForLoadState('domcontentloaded').catch(() => {});
  await page.waitForTimeout(2000);
  const snapshot = await page.evaluate(() => ({
    bodyLen: document.body?.innerText?.length ?? 0,
    buttons: document.querySelectorAll('button').length,
    title: document.title,
  }));
  console.log(JSON.stringify({ route, ...snapshot }));
}
console.log('PAGE_ERRORS', pageErrors);
await page.close();
await browser.close();
await server.kill();
process.exit(pageErrors > 0 ? 1 : 0);