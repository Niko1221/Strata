// #9533: the final period belongs on the reading end of each line, even after a run in the other direction.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

test('chat paragraphs follow their text in either UI direction', { skip: !process.env.STRATA_TEST_CHROME && 'set STRATA_TEST_CHROME to run browser test' }, async t => {
  const browser = await chromium.launch({ executablePath: process.env.STRATA_TEST_CHROME, headless: true, args: ['--disable-gpu'] });
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.setContent(`<div class="st-msg st-msg--user"><div class="st-bubble"><span class="st-bubble__text">سلام API 42.\nNext שלום.</span></div></div>
    <div class="st-msg st-msg--assistant"><div class="st-bubble">
      <p>مرحبا API 42.</p><p>Next שלום.</p><ul><li>שלום API 42.</li></ul>
      <p class="act__output">Running</p><div class="st-code"><pre><code>hello()</code></pre></div>
    </div></div><div class="document-markdown"><p>Preview</p></div>`);
  await page.addStyleTag({ path: fileURLToPath(new URL('../src/styles/app.css', import.meta.url)) });
  for (const dir of ['ltr', 'rtl']) {
    const ends = await page.evaluate(dir => {
      document.documentElement.dir = dir;
      const range = document.createRange();
      const left = (node, i) => {
        range.setStart(node, i);
        range.setEnd(node, i + 1);
        return range.getBoundingClientRect().left;
      };
      return [...document.querySelectorAll('.st-bubble__text, .st-bubble > p:not(.act__output), li')].flatMap(el => {
        const node = el.firstChild;
        return [...node.data.matchAll(/.+/g)].map(match => {
          const start = match.index;
          return left(node, start + match[0].length - 1) < left(node, start) ? 'left' : 'right';
        });
      });
    }, dir);
    assert.deepEqual(ends, ['left', 'right', 'left', 'right', 'left'], dir);
  }
  const changed = await page.locator('.st-bubble, .act__output, pre, code, .document-markdown p')
    .evaluateAll(els => els.filter(el => getComputedStyle(el).unicodeBidi === 'plaintext').map(el => el.outerHTML));
  assert.deepEqual(changed, []);
});
