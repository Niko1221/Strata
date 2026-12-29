#!/usr/bin/env node
/**
 * Reading-measure check.
 *
 *   node scripts/measure.mjs
 *
 * Count characters in the full lines of a fixed assistant reply at the
 * default interface scale. Check the actual font and Focus state too.
 */
import { preparePage, visit } from './ui-fixture.mjs';
import { chromium } from 'playwright-core';
import { requireChromium } from './browser.mjs';

const BASE = process.env.STRATA_URL ?? 'http://localhost:5199';
const MIN = 45;
const MAX = 75;

const executablePath = requireChromium();

if (!executablePath) {
  console.error('No cached Chromium found.');
  process.exit(2);
}

const browser = await chromium.launch({ executablePath, args: ['--no-sandbox'] });
let failures = 0;
try {
  for (const theme of ['light', 'dark']) for (const size of [10, 12, 16, 22]) {
    const page = await browser.newPage({ viewport: { width: 1512, height: 1110 } });
    page.on('pageerror', e => { failures++; console.error(e.message); });
    await preparePage(page, theme, size, true);
    await visit(page, BASE, 'chat/read_test', theme);
    const prose = page.locator('.st-msg--assistant .st-bubble p').filter({ hasText: 'The right setting' }).first();
    for (const focus of [false, true]) {
      if (focus) {
        await page.keyboard.press('ControlOrMeta+Shift+F');
        await page.waitForSelector('.app[data-focus="true"]', { timeout: 4000 });
        await page.waitForTimeout(400);
      }
      const result = await prose.evaluate(el => {
        const lines = new Map(), walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        while (walker.nextNode()) for (let i = 0; i < walker.currentNode.length; i++) {
          range.setStart(walker.currentNode, i);
          range.setEnd(walker.currentNode, i + 1);
          const y = Math.round(range.getBoundingClientRect().top);
          lines.set(y, (lines.get(y) ?? 0) + 1);
        }
        // Exclude the unfinished last line.
        const lengths = [...lines.values()].slice(0, -1).sort((a, b) => a - b);
        return { median: lengths[Math.floor(lengths.length / 2)], min: lengths[0], max: lengths.at(-1),
          font: parseFloat(getComputedStyle(el).fontSize), focus: document.querySelector('.app').dataset.focus === 'true' };
      });
      const pass = result.font === size && focus === result.focus && result.min >= MIN && result.max <= MAX;
      console.log(pass ? 'PASS' : 'FAIL', theme, size, focus ? 'focus' : 'normal', result);
      if (!pass) failures++;
    }
    await page.close();
  }
} finally { await browser.close(); }
if (failures) process.exitCode = 1;
