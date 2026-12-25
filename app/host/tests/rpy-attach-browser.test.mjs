// Run with STRATA_TEST_CHROME set to a Chromium executable. The real ComposerControls component
// and browser File objects exercise the picker and drop paths for plain-text Ren'Py scripts (.rpy).
import test from 'node:test';
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import { chromium } from 'playwright-core';

test('composer accepts plain-text .rpy scripts (case-insensitive, empty MIME) via picker and drop while preserving limits', { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test' }, async t => {
  const vite = await createViteServer({
    root: fileURLToPath(new URL('..', import.meta.url)),
    server: { middlewareMode: true, hmr: false, proxy: {} },
    logLevel: 'error',
  });
  t.after(() => vite.close());
  const server = createServer(vite.middlewares).listen(0, '127.0.0.1');
  t.after(() => { server.close(); server.closeAllConnections(); });
  await once(server, 'listening');
  const browser = await chromium.launch({ executablePath: process.env.STRATA_TEST_CHROME, headless: true });
  t.after(() => browser.close());
  const page = await browser.newPage();
  page.setDefaultTimeout(7500);
  await page.route('**/api/native', route => route.fulfill({ json: { available: true, defaultId: 'vision', instances: [{ id: 'vision', status: 'ready', vision: true, model: 'test', label: 'Test', gpus: [] }], jobs: [], catalog: { families: [] } } }));
  const ready = page.waitForResponse(r => r.url().endsWith('/api/native'));
  await page.goto(`http://127.0.0.1:${server.address().port}/tests/fixtures/picture-feedback.html`);
  await ready;

  const input = page.locator('input[type=file]').first();
  const accept = await input.getAttribute('accept');
  assert.ok(accept && accept.split(',').includes('.rpy'), `accept should include .rpy, got: ${accept}`);

  const file = (name, mimeType, text) => ({ name, mimeType, buffer: Buffer.from(text) });

  // 1. Picker path with empty MIME, lower and upper case extensions.
  await input.setInputFiles([
    file('script.rpy', '', 'label start:\n    "hello"\n'),
    file('SCENE.RPY', '', 'label scene:\n    "world"\n'),
  ]);
  await page.waitForFunction(() => document.querySelector('#attached')?.textContent?.includes('label scene:'));
  assert.equal(await page.locator('#notice').textContent(), '');
  const picked = await page.locator('#attached').textContent();
  assert.match(picked, /File: script\.rpy\n\nlabel start:\n    "hello"/);
  assert.match(picked, /File: SCENE\.RPY\n\nlabel scene:\n    "world"/);

  // 2. Drop path using real browser File instances with empty MIME.
  await page.evaluate(() => {
    const detail = [
      new File(['label drop:\n    "one"\n'], 'drop.rpy', { type: '' }),
      new File(['label up:\n    "TWO"\n'], 'DROP.RPY', { type: '' }),
    ];
    window.dispatchEvent(new CustomEvent('strata:drop-files', { detail }));
  });
  await page.waitForFunction(() => document.querySelector('#attached')?.textContent?.includes('label drop:'));
  assert.equal(await page.locator('#notice').textContent(), '');
  const dropped = await page.locator('#attached').textContent();
  assert.match(dropped, /File: drop\.rpy\n\nlabel drop:\n    "one"/);
  assert.match(dropped, /File: DROP\.RPY\n\nlabel up:\n    "TWO"/);

  // 3. Picker preserves size (256 KB), binary (NUL byte), and unsupported extension (.rpyc) checks.
  await input.setInputFiles([
    file('kept.rpy', '', 'label kept:\n    "ok"\n'),
    file('too-big.rpy', '', 'a'.repeat(256 * 1024 + 1)),
    file('binary.rpy', '', 'label bin:\n\u0000\n'),
    file('compiled.rpyc', '', 'RENPY RPC2'),
  ]);
  await page.waitForFunction(() =>
    document.querySelector('#attached')?.textContent?.includes('label kept:') &&
    document.querySelector('#notice')?.textContent?.includes('3 files were skipped')
  );
  const filtered = await page.locator('#attached').textContent();
  assert.match(filtered, /File: kept\.rpy/);
  assert.doesNotMatch(filtered, /too-big\.rpy|binary\.rpy|compiled\.rpyc/);
  assert.match(await page.locator('#notice').textContent(), /3 files were skipped\. Add up to 64 text files, with 256 KB of text in total\./);

  // 4. Drop preserves size and unsupported extension checks.
  await page.evaluate(() => {
    const detail = [
      new File(['a'.repeat(256 * 1024 + 1)], 'huge.rpy', { type: '' }),
      new File(['RENPY RPC2'], 'script.rpyc', { type: '' }),
      new File(['label still_ok:\n    "ok"\n'], 'still.rpy', { type: '' }),
    ];
    window.dispatchEvent(new CustomEvent('strata:drop-files', { detail }));
  });
  await page.waitForFunction(() =>
    document.querySelector('#attached')?.textContent?.includes('label still_ok:') &&
    document.querySelector('#notice')?.textContent?.includes('2 files were skipped')
  );
  const dropFiltered = await page.locator('#attached').textContent();
  assert.match(dropFiltered, /File: still\.rpy/);
  assert.doesNotMatch(dropFiltered, /huge\.rpy|script\.rpyc/);
  assert.match(await page.locator('#notice').textContent(), /2 files were skipped\./);
});
