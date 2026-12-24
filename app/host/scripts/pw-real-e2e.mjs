/** Five-route Playwright regression against a live Host (default http://127.0.0.1:8791). */
import { chromium } from 'playwright-core';
import { TEST_BROWSER_LAUNCH_TIMEOUT_MS, testBrowserExecutable } from '../tests/helpers/browser-executable.mjs';

const base = (process.env.STRATA_URL ?? 'http://127.0.0.1:8791').replace(/\/+$/, '');
const routes = {
  '/#/chat': 'main .chatsplit',
  '/#/models': 'main h1:text-matches("^Models?$")',
  '/#/settings': '.settings-dialog',
  '/#/monitor': 'main .monitor-metrics',
  '/#/serving': 'main h1:text-is("Serving")',
};
let pageErrors = 0;
const browser = await chromium.launch({
  executablePath: testBrowserExecutable(),
  timeout: TEST_BROWSER_LAUNCH_TIMEOUT_MS,
  args: ['--disable-gpu', '--disable-background-networking'],
});
async function checkRoutes() {
const page = await browser.newPage({ viewport: { width: 1440, height: 960 }, locale: 'en-US' });
page.setDefaultTimeout(30000);
page.on('pageerror', error => {
  pageErrors += 1;
  console.error('pageerror:', error.message);
});
const boot = await page.goto(`${base}/`, { waitUntil: 'load', timeout: 45000 });
if (!boot?.ok()) throw new Error(`boot HTTP ${boot?.status() ?? 'failed'}`);
for (const [route, selector] of Object.entries(routes)) {
  await page.evaluate(hash => { location.hash = hash; }, route.slice(1));
  await page.locator(selector).first().waitFor({state:'visible'}).catch(async error => {
    console.error(route, await page.locator('main h1, main h2, [role=dialog]').evaluateAll(
      nodes => nodes.map(n => n.getAttribute('aria-label') ?? n.tagName)));
    throw error;
  });
  const snapshot = await page.evaluate(() => ({
    bodyLen: document.body?.innerText?.length ?? 0,
    buttons: document.querySelectorAll('button').length,
    title: document.title,
  }));
  console.log(JSON.stringify({ route, ...snapshot }));
}
console.log('PAGE_ERRORS', pageErrors);
await page.close();
}

try {
  await checkRoutes();
} finally {
  await browser.close();
}
if (pageErrors > 0) process.exitCode = 1;
