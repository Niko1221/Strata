import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { chromium } from 'playwright-core';
import { findChromium } from '../scripts/browser.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const executablePath = findChromium();

test('a long streaming reasoning block can expand independently of following the latest text', { skip: !executablePath }, async t => {
  const { outputFiles } = await build({
    stdin: { resolveDir: root, loader: 'tsx', contents: `
      import { createRoot } from 'react-dom/client';
      import { ReasoningBlock } from './src/components/ReasoningBlock';
      const root = createRoot(document.querySelector('main'));
      window.showLines = count => root.render(<ReasoningBlock message={{
        reasoning: Array.from({ length: count }, (_, i) => 'Line ' + i).join('\\n'),
        streaming: true,
      }}/>);
      window.showLines(1);
    ` },
    jsx: 'automatic', bundle: true, write: false, format: 'iife',
    define: { 'process.env.NODE_ENV': '"production"' },
  });
  const browser = await chromium.launch({ executablePath });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
  page.setDefaultTimeout(10000);
  await page.route('http://strata.test/', route => route.fulfill({ contentType: 'text/html', body: '<!doctype html><main></main>' }));
  await page.goto('http://strata.test/');
  for (const name of ['kit/tokens', 'kit/components', 'app', 'liquid']) {
    await page.addStyleTag({ path: fileURLToPath(new URL('../src/styles/' + name + '.css', import.meta.url)) });
  }
  await page.addScriptTag({ content: outputFiles[0].text });
  const summary = page.locator('.rz > summary');
  const body = page.getByLabel('Model reasoning');
  const more = page.getByRole('button', { name: 'More', exact: true });
  await summary.click();
  await body.waitFor();
  assert.ok(await body.evaluate(el => el.clientHeight < 260));
  assert.equal(await more.count(), 0);

  await page.evaluate(() => window.showLines(140));
  await more.waitFor();
  assert.equal(await body.evaluate(el => el.clientHeight), 260);
  assert.equal(await more.getAttribute('aria-controls'), await body.getAttribute('id'));
  await more.focus();
  await page.keyboard.press('Enter');
  const less = page.getByRole('button', { name: 'Less', exact: true });
  await less.waitFor();
  assert.equal(await less.getAttribute('aria-expanded'), 'true');
  assert.ok(await body.evaluate(el => el.clientHeight > 260));
  await page.evaluate(() => window.showLines(150));
  await page.waitForFunction(() => {
    const pane = document.querySelector('.rz__body');
    return pane.textContent.includes('Line 149') && pane.scrollHeight - pane.clientHeight - pane.scrollTop < 2;
  });
  await body.evaluate(el => { el.scrollTop = 40; });
  await page.getByRole('button', { name: 'Jump to latest' }).waitFor();
  await less.click();
  await more.waitFor();
  assert.equal(await body.evaluate(el => el.clientHeight), 260);
  assert.equal(await body.evaluate(el => el.scrollTop), 40);
  await more.click();
  await summary.click();
  await body.waitFor({ state: 'detached' });
  await summary.click();
  await more.waitFor();
  assert.equal(await body.evaluate(el => el.clientHeight), 260);
  await page.setViewportSize({ width: 820, height: 380 });
  await more.waitFor({ state: 'hidden' });
});
