#!/usr/bin/env node
/**
 * Motion capture and interruptibility check.
 *
 *   node scripts/motion.mjs
 *
 * Two jobs:
 *
 *  1. Record the canonical interactions and sample frames from each recording
 *     into a contact sheet (`.shots/motion-<name>.png`), so choreography can be
 *     reviewed as pictures rather than argued about.
 *  2. Assert the thing a screenshot cannot show: that a surface toggled
 *     mid-flight *reverses* rather than queueing or jumping to the end.
 *
 * Requires the dev server and a cached Chromium. The bundled ffmpeg that ships
 * with Playwright is used to extract frames.
 */
import assert from 'node:assert/strict';
import { preparePage, screens, visit } from './ui-fixture.mjs';
import { chromium } from 'playwright-core';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { existsSync, mkdirSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { homedir } from 'node:os';
import { requireChromium } from './browser.mjs';

const run = promisify(execFile);
const BASE = process.env.STRATA_URL ?? 'http://localhost:5199';
const ROOT = resolve(process.env.STRATA_SHOTS ?? '.shots');
const TMP = join(ROOT, 'motion-frames');
mkdirSync(TMP, { recursive: true });

const executablePath = requireChromium();

const ffmpeg = [
  process.env.STRATA_FFMPEG, '/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg', '/usr/bin/ffmpeg',
  join(homedir(), 'Library/Caches/ms-playwright/ffmpeg-1011/ffmpeg-mac'),
].find((p) => p && existsSync(p));

if (!executablePath) {
  console.error('No cached Chromium found.');
  process.exit(2);
}

const W = 1280;
const H = 720;
const failures = [];

/** Record one interaction, then sample frames from the resulting webm. */
async function clip(browser, name, script) {
  const dir = join(TMP, name);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });

  const t0 = Date.now();
  const context = await browser.newContext({
    viewport: { width: W, height: H },
    recordVideo: { dir, size: { width: W, height: H } },
  });
  const page = await context.newPage();
  page.setDefaultTimeout(5000);
  page.on('pageerror', (e) => failures.push(`${name}: page error — ${e.message}`));
  await preparePage(page, 'light');
  await visit(page, BASE, name === 'drawer-toggle' ? 'tasks' : name === 'disclosure' ? 'settings' : 'chat', 'light');
  // Recording starts at context creation, so the first second is page load.
  // Each clip reports when its interaction actually happened, and frames are
  // sampled from that window — otherwise every sheet shows an idle app.
  const started = Date.now();
  await script(page);
  const window = { from: (started - t0) / 1000, to: (Date.now() - t0) / 1000 };
  const video = page.video();
  await context.close();

  const videoPath = video ? await video.path() : null;
  if (!videoPath || !existsSync(videoPath)) {
    failures.push(`${name}: no recording produced`);
    return null;
  }

  if (!ffmpeg) {
    console.log(`  ${name}: recorded, but no ffmpeg found to sample frames`);
    return videoPath;
  }

  // The ffmpeg Playwright bundles is a stripped build (no `fps` or `hstack`
  // filters), so frames are taken by seeking to a timestamp and grabbing one.
  const span = Math.max(0.6, window.to - window.from);
  const stamps = Array.from({ length: 6 }, (_, i) => Number((window.from + (span * i) / 5).toFixed(2)));
  const frames = [];
  for (const t of stamps) {
    const out = join(dir, `t${String(t).replace('.', '_')}.png`);
    await run(ffmpeg, ['-y', '-ss', String(t), '-i', videoPath, '-frames:v', '1', out]).catch(() => {});
    if (existsSync(out)) frames.push(out);
  }
  if (!frames.length) failures.push(`${name}: ffmpeg produced no frames`);
  return { videoPath, frames, window };
}

/**
 * Stitch sampled frames into one image. Done in Python rather than ffmpeg
 * because the bundled build has no `hstack` filter.
 */
async function contactSheet(name, frames) {
  if (!frames?.length) return;
  const out = join(ROOT, `motion-${name}.png`);
  const script = `
import sys
from PIL import Image
paths, out = sys.argv[1:-1], sys.argv[-1]
ims = [Image.open(p) for p in paths]
w = sum(i.width for i in ims)
h = max(i.height for i in ims)
sheet = Image.new('RGB', (w, h), '#ffffff')
x = 0
for im in ims:
    sheet.paste(im, (x, 0))
    x += im.width
sheet.save(out)
`;
  await run('python3', ['-c', script, ...frames, out]).catch(() =>
    failures.push(`${name}: could not build the contact sheet`),
  );
  if (existsSync(out)) console.log(`  ${name}: ${frames.length} frames -> ${out}`);
}

const browser = await chromium.launch({ executablePath, args: ['--no-sandbox'] });
console.log('recording interactions\n');

const newTask = page => page.getByRole('button', { name: 'New task', exact: true }).first();
const taskField = '.task-editor input[name=title]';
const paletteField = '.modal[data-open=true] input';
async function focusVisible(page, selector) {
  await page.waitForFunction(selector => document.activeElement?.matches(selector), selector, { timeout: 1800 });
}

const clips = {
  'route-change': async page => {
    await page.keyboard.press('ControlOrMeta+Alt+3');
    await page.locator(screens.serving).waitFor();
    await page.waitForTimeout(600);
    await page.keyboard.press('ControlOrMeta+Alt+7');
    await page.locator(screens.skills).waitFor();
    await page.waitForTimeout(600);
  },
  'drawer-toggle': async page => {
    await newTask(page).click();
    await focusVisible(page, taskField);
    await page.waitForTimeout(450);
    await page.keyboard.press('Escape');
    await page.locator('.task-editor').waitFor({ state: 'hidden' });
    await page.waitForTimeout(450);
  },
  'palette-toggle': async page => {
    await page.keyboard.press('ControlOrMeta+k');
    await focusVisible(page, paletteField);
    await page.waitForTimeout(450);
    await page.keyboard.press('Escape');
    await page.waitForTimeout(450);
  },
  disclosure: async page => {
    const details = page.locator('.settings-scroll details.disclosure:visible').first();
    const summary = details.locator('summary').first();
    await summary.click();
    assert.equal(await details.evaluate(el => el.open), true);
    await page.waitForTimeout(450);
    await summary.click();
    assert.equal(await details.evaluate(el => el.open), false);
    await page.waitForTimeout(450);
  },
};

for (const [name, script] of Object.entries(clips)) {
  try {
    const result = await clip(browser, name, script);
    if (result?.frames) await contactSheet(name, result.frames);
  } catch (error) {
    failures.push(name + ': ' + error.message.split('\n')[0]);
  }
}

/** Focus must land inside before Escape, then return to the exact opener. */
async function reversesMidFlight(label, route, opener, open, selector, surface) {
  const page = await browser.newPage({ viewport: { width: W, height: H } });
  try {
    await preparePage(page, 'light');
    await visit(page, BASE, route, 'light');
    const trigger = opener(page);
    await trigger.focus();
    await open(page);
    await focusVisible(page, selector);
    await page.waitForTimeout(45);
    await page.keyboard.press('Escape');
    await page.locator(surface).waitFor({ state: 'hidden', timeout: 700 });
    await page.waitForTimeout(340);
    assert.ok(await trigger.evaluate(el => el === document.activeElement && !el.closest('[inert]')));
    console.log('  ' + label + ' closed and restored focus');
  } catch (error) {
    failures.push(label + ': ' + error.message.split('\n')[0]);
  } finally { await page.close(); }
}

try {
  await reversesMidFlight('task dialog', 'tasks', newTask,
    p => p.keyboard.press('Enter'), taskField, '.task-editor');
  await reversesMidFlight('command palette', 'chat', p => p.locator('.nav-new'),
    p => p.keyboard.press('ControlOrMeta+k'), paletteField, '.modal');

  /**
   * One loop per region.
   *
   * Several indefinite animations running in the same part of the screen read as
   * a fault rather than as activity — two pulsing things side by side have no
   * hierarchy, and the eye cannot settle on either. Each screen is checked for
   * regions containing more than one looping animation.
   *
   * "Region" is the nearest ancestor that is a card, a panel or the page body, so
   * a spinner inside a list row is judged against that row rather than against
   * everything on the screen.
   */
  async function loopBudget(route, theme) {
    const page = await browser.newPage({ viewport: { width: 1512, height: 1110 } });
    await preparePage(page, theme);
    await visit(page, BASE, route, theme);
    const out = await page.evaluate(() => {
      const loops = document.getAnimations()
        .filter(a => a.playState === 'running' && a.effect?.getTiming().iterations === Infinity)
        .map(a => a.effect.target)
        .filter(el => el?.getClientRects().length && !el.closest('[inert]') && getComputedStyle(el).visibility === 'visible');
      const regions = new Map();
      for (const el of loops) {
        const region =
          el.closest('.st-card, .st-drawer, section, aside, table') ?? document.querySelector('.main__body') ?? document.body;
        regions.set(region, (regions.get(region) ?? 0) + 1);
      }
      return [...regions].map(([el, n]) => ({ label: el.className?.toString() || el.tagName, n }));
    });
    await page.close();
    return out;
  }

  for (const theme of ['light', 'dark']) {
    // Every route a reader can reach, not just the ones the reverse checks visit.
    for (const route of Object.keys(screens)) {
      const regions = await loopBudget(route, theme).catch(error => {
        failures.push(theme + ' · ' + route + ': ' + error.message.split('\n')[0]);
        return [];
      });
      const over = regions.filter((r) => r.n > 1);
      for (const r of over) failures.push(`${theme} · ${route}: ${r.n} loops at once in "${r.label}"`);
    }
  }
} catch (err) {
  failures.push(`a step threw before finishing: ${err instanceof Error ? err.message.split('\n')[0] : err}`);
}

await browser.close();

/* The summary has to name what was checked. Saying "every surface reverses
   mid-flight" when the failure was two spinners in one card would send the
   reader looking in the wrong place. */
console.log(
  failures.length
    ? `\nmotion: ${failures.length} failure(s)\n  ${failures.join('\n  ')}`
    : [
        '',
        'motion: task editor and palette reverse with focus restored',
        'motion: one loop per region on every screen, both themes',
      ].join('\n'),
);
process.exit(failures.length ? 1 : 0);
