/** Five-route Playwright regression against a live Host (default http://127.0.0.1:8791). */
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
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
// Only enabled against a disposable, network-enabled Host with packaged Control.
async function checkHub(page) {
  const repo = 'doji-tech/tiny-random-Qwen2ForCausalLM-GGUF';
  const file = 'model-q8_0.gguf';
  const setup = page.getByRole('dialog', { name: 'Set up Strata' });
  if (await setup.isVisible()) {
    await setup.getByRole('button', { name: /Go straight to the app|Only connect to Strata on another computer/ }).click();
    await setup.waitFor({ state: 'hidden' });
    // Connecting without a local engine opens Settings and its API form.
    await page.reload();
  }
  await page.goto(base + '/#/chat');
  await page.locator('.settings-dialog').waitFor({ state: 'hidden' });
  await page.locator('.chat-model-picker').click();
  const ranked = page.waitForResponse(r => r.url().endsWith('/api/hf-discovery/refresh'));
  await page.getByRole('menuitem', { name: 'Uncensored · HF Hub' }).click();
  const result = await ranked;
  assert.equal(result.status(), 200);
  const { models } = await result.json();
  assert.ok(models.length > 0);
  assert.equal(new Set(models.map(m => m.repo)).size, models.length);
  assert.ok(models.every((m, i) => !i || m.downloads <= models[i - 1].downloads));
  const dialog = page.getByRole('dialog').filter({ has: page.getByRole('searchbox') });
  await dialog.getByText(models[0].repo, { exact: true }).first().waitFor();
  console.log('Uncensored ranked repositories', models.length);
  const search = dialog.getByRole('searchbox');
  await search.fill(repo);
  const found = page.waitForResponse(r => r.url().endsWith('/api/hf-discovery/refresh'));
  await search.press('Enter');
  const entry = (await (await found).json()).models.find(m => m.repo === repo);
  assert.equal(entry?.choices.find(c => c.name === file)?.bytes, 11119200);
  const choice = dialog.getByRole('combobox', { name: repo });
  await choice.selectOption(file);
  const card = dialog.getByRole('listitem').filter({ hasText: repo });
  const [response] = await Promise.all([
    page.waitForResponse(r => r.url().endsWith('/api/hf-discovery/download'), { timeout: 60000 }),
    card.getByRole('button', { name: 'Download' }).click(),
  ]);
  assert.equal(response.status(), 202, await response.text());
  await dialog.getByRole('button', { name: 'Close', exact: true }).last().click();
  await page.goto(base + '/#/models');
  await page.getByRole('button', { name: 'Uncensored', exact: true }).waitFor();
  await page.getByRole('button', { name: new RegExp(repo) }).waitFor({ timeout: 120000 });
  await page.goto(base + '/#/chat');
  await page.locator('.chat-model-picker').click();
  const scanned = page.waitForResponse(r => r.url().endsWith('/api/native/files/scan'));
  await page.getByRole('menuitem', { name: new RegExp(repo) }).click();
  const scan = await scanned;
  assert.equal(scan.status(), 200);
  assert.ok(scan.request().postDataJSON().path.endsWith(file));
  console.log('Hub download visible in Models and picker, scanned', file);
}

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
if (process.env.STRATA_E2E_HUB === '1') await checkHub(page);
console.log('PAGE_ERRORS', pageErrors);
await page.close();
}

try {
  await checkRoutes();
} finally {
  await browser.close();
}
if (pageErrors > 0) process.exitCode = 1;
