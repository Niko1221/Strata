#!/usr/bin/env node
/**
 * Strata motion budget.
 *
 *   node scripts/motionbudget.mjs
 *
 * Drive a fixed, synthetic conversation with Chromium's frame cap off. Time
 * the same scroll distance with and without the transcript timeline and check
 * the median against the existing 1.2x budget. The calibration must demonstrate
 * a measurable difference with an intentionally expensive scroll animation.
 *
 * This is a relative rendering probe. It does not predict native frame rates.
 */
import { chromium } from 'playwright-core';
import { preparePage, visit } from './ui-fixture.mjs';
import { requireChromium } from './browser.mjs';

const BASE = process.env.STRATA_URL ?? 'http://localhost:5199';
const BUDGET = 1.2;

const executablePath = requireChromium();

const browser = await chromium.launch({ executablePath, args: ['--no-sandbox', '--disable-frame-rate-limit', '--disable-gpu-vsync'] });

// Calibrate with a visibly costly, scroll-driven repaint. The timeline
// belongs to the scrolling transcript, never to its non-scrolling messages.
async function canDiscriminate() {
  const page = await makeTranscript();
  await scrollProfile(page);
  const before = await scrollProfile(page);
  const shadows = Array.from({ length: 10 }, (_, n) => n + 'px 4px 14px #0006').join(', ');
  await page.addStyleTag({
    content: `@keyframes probe-expensive {
      from { text-shadow: none; filter: blur(0px); }
      to { text-shadow: ${shadows}; filter: blur(8px) saturate(2); }
    }
    .main__body.chat .st-msg {
      animation: probe-expensive auto linear both !important;
      animation-timeline: --transcript !important;
    }`,
  });
  const active = await page.evaluate(() => document.getAnimations().some(a =>
    a.animationName === 'probe-expensive' && a.timeline instanceof ScrollTimeline && a.timeline.currentTime != null));
  if (!active) throw Error('Calibration animation has no active transcript timeline.');
  await scrollProfile(page);
  const after = await scrollProfile(page);
  await page.close();
  return { before: stats(before.frames), after: stats(after.frames) };
}

/**
 * Scrolls the transcript and returns the frame deltas.
 *
 * Deliberately drives the scroll from inside the page on rAF: driving it over
 * the protocol would measure the round-trip rather than the rendering.
 */
async function scrollProfile(page) {
  return page.evaluate(
    () =>
      new Promise((resolve, reject) => {
        const el = document.querySelector('.main__body.chat');
        if (!el || el.scrollHeight - el.clientHeight < 1200) return reject(new Error('Transcript cannot be scrolled.'));
        el.scrollTop = 0;
        let distance = 0;
        let top = 0;
        const frames = [];
        let last = performance.now();
        const started = last;
        let dir = 1;
        const step = () => {
          const now = performance.now();
          frames.push(now - last);
          last = now;
          // Reverse halfway even in a long transcript.
          distance += Math.abs(el.scrollTop - top);
          top = el.scrollTop;
          el.scrollTop += dir * 24;
          if (frames.length === 120) dir = -1;
          if (el.scrollTop <= 0) dir = 1;
          if (el.scrollTop >= el.scrollHeight - el.clientHeight) dir = -1;
          if (frames.length < 240) requestAnimationFrame(step);
          else if (distance < 4500) reject(new Error('Transcript did not move reliably.'));
          else resolve({ frames: frames.slice(5), wall: performance.now() - started });
        };
        requestAnimationFrame(step);
      }),
  );
}

// A fixed frame count lets us compare elapsed time, including missed frames.
// Also report p95, which can stay at the refresh cap on a fast machine.
const stats = (xs) => {
  const sorted = [...xs].sort((a, b) => a - b);
  const at = (q) => sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * q))];
  return { p50: at(0.5), p95: at(0.95), total: xs.reduce((a, b) => a + b, 0), n: xs.length };
};

async function makeTranscript() {
  const page = await browser.newPage({ viewport: { width: 1512, height: 700 } });
  await preparePage(page, 'light', 12, true, 12);
  await visit(page, BASE, 'chat/read_test', 'light');
  await page.locator('.st-msg--assistant').nth(11).waitFor({ timeout: 5000 });
  // Release follow-latest as a reader would before profiling scripted scrolling.
  await page.locator('.main__body.chat').hover();
  await page.mouse.wheel(0, -180);
  await page.waitForTimeout(250);
  return page;
}

/* ---- run ---------------------------------------------------------------- */

// First: can this harness see a cost at all? Without this the check would
// report "within budget" whether or not it was measuring anything.
const probe = await canDiscriminate();
const probeRatio = probe.before.total > 0 ? probe.after.total / probe.before.total : 1;
const blind = probeRatio < 1.05;

console.log('self-check: known-expensive effect');
console.log(`  total frame time ${probe.before.total.toFixed(0)}ms -> ${probe.after.total.toFixed(0)}ms (${probeRatio.toFixed(3)}x)`);

if (blind) {
  console.log('  the harness cannot see a deliberately expensive effect, so it cannot');
  console.log('  measure the real one either. Reporting nothing rather than passing.');
  console.log('\nmotion budget: NOT MEASURED — the calibration failed');
  await browser.close();
  process.exit(3);
}
console.log('  detected, so the measurement below is meaningful\n');

const page = await makeTranscript();
const { room, live } = await page.evaluate(() => {
  const el = document.querySelector('.main__body.chat');
  const live = document.getAnimations().filter(a => a.timeline instanceof ScrollTimeline && a.timeline.source === el);
  return { room: el ? el.scrollHeight - el.clientHeight : 0, live: live.length };
});

if (room < 200) {
  console.log(`motion budget: not enough transcript to scroll (${room}px) — inconclusive`);
  await browser.close();
  process.exit(3);
}

// Alternating order avoids favouring one condition as the caches warm.
const disable = await page.addStyleTag({ content: '.main__body.chat { scroll-timeline-name: none !important; }' });
const on = [], off = [];
for (let round = 0; round < 6; round++) {
  for (const enabled of (round % 2 ? [false, true] : [true, false])) {
    await disable.evaluate((style, enabled) => { style.sheet.disabled = enabled; }, enabled);
    const sample = await scrollProfile(page);
    if (round) (enabled ? on : off).push(stats(sample.frames));
  }
}
await browser.close();
const median = samples => samples.sort((a, b) => a.total - b.total)[Math.floor(samples.length / 2)];
const a = median(on), b = median(off);
const ratio = a.total / b.total;
console.log(`scroll room           : ${Math.round(room)}px`);
console.log(`active scroll effects : ${live}` + (live ? '' : ' (layout baseline only)'));
console.log(`frames sampled        : ${a.n} per sweep, ${on.length} sweeps per condition, uncapped`);
console.log(`median total time     : ${a.total.toFixed(0)}ms shipped vs ${b.total.toFixed(0)}ms without`);
console.log(`p95 frame             : ${a.p95.toFixed(2)}ms vs ${b.p95.toFixed(2)}ms`);
console.log(`ratio                 : ${ratio.toFixed(3)}x (budget ${BUDGET}x)`);

if (ratio > BUDGET) {
  console.log(`\nmotion budget: FAIL — scroll-driven effects cost ${ratio.toFixed(2)}x, over the ${BUDGET}x budget`);
  process.exit(1);
}
console.log('\nmotion budget: within budget');
