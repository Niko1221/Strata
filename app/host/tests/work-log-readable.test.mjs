/** Readable work log (Settings > Reading & focus): grouping, badge formatting, step times and slow marks. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const here = (path) => fileURLToPath(new URL(path, import.meta.url));

/** Load a fresh copy of src/lib/work-log.ts in Node. */
async function loadWorkLog() {
  const result = await build({
    entryPoints: [here('../src/lib/work-log.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
  });
  const code = result.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
}

test('groupConsecutiveSteps folds a run of the same kind into one counted row', async () => {
  const mod = await loadWorkLog();
  const steps = [
    { key: 'a', kind: 'read', icon: 'read', title: 'Read A' },
    { key: 'b', kind: 'read', icon: 'read', title: 'Read B' },
    { key: 'c', kind: 'read', icon: 'read', title: 'Read C' },
    { key: 'd', kind: 'write', icon: 'write', title: 'Write D' },
    { key: 'e', kind: 'read', icon: 'read', title: 'Read E' },
  ];
  const grouped = mod.groupConsecutiveSteps(steps);
  assert.equal(grouped.length, 3, 'three reads fold into one; the write and a later read stay');
  assert.equal(grouped[0].count, 3, 'the folded row carries the run length');
  assert.equal(grouped[0].title, 'Read A', 'the folded row keeps the first step title');
  assert.equal(grouped[1].kind, 'write');
  assert.equal(grouped[2].kind, 'read');
  assert.equal(grouped[2].count, undefined, 'a lone step has no count');
});

test('groupConsecutiveSteps keeps a live step on its own and folds the finished ones after it', async () => {
  const mod = await loadWorkLog();
  const steps = [
    { key: 'a', kind: 'tool', icon: 'tool', title: 'Running', live: true },
    { key: 'b', kind: 'tool', icon: 'tool', title: 'Running' },
    { key: 'c', kind: 'tool', icon: 'tool', title: 'Running' },
  ];
  const grouped = mod.groupConsecutiveSteps(steps);
  assert.equal(grouped.length, 2, 'the running tool keeps its own row; the two finished ones fold');
  assert.equal(grouped[0].live, true, 'the running tool is never folded');
  assert.equal(grouped[0].count, undefined, 'the live row carries no count');
  assert.equal(grouped[1].count, 2, 'the two finished steps fold and carry the count');
});

test('groupConsecutiveSteps lets a live step interrupt a run of finished steps', async () => {
  const mod = await loadWorkLog();
  const steps = [
    { key: 'a', kind: 'read', icon: 'read', title: 'Read A' },
    { key: 'b', kind: 'read', icon: 'read', title: 'Reading', live: true },
    { key: 'c', kind: 'read', icon: 'read', title: 'Read C' },
  ];
  const grouped = mod.groupConsecutiveSteps(steps);
  assert.equal(grouped.length, 3, 'the live step breaks the run, so nothing folds');
  assert.ok(grouped.every((s) => s.count === undefined), 'no row is counted when a live step interrupts');
});

test('groupConsecutiveSteps leaves a single step untouched and returns [] for none', async () => {
  const mod = await loadWorkLog();
  const one = [{ key: 'a', kind: 'read', icon: 'read', title: 'Read A' }];
  assert.deepEqual(mod.groupConsecutiveSteps(one), one);
  assert.deepEqual(mod.groupConsecutiveSteps([]), []);
  assert.deepEqual(mod.groupConsecutiveSteps(undefined), []);
});

test('formatCounterBadge singularises one-unit badges and trims without touching clean ones', async () => {
  const mod = await loadWorkLog();
  assert.equal(mod.formatCounterBadge('1 tokens'), '1 token');
  assert.equal(mod.formatCounterBadge('1 bytes'), '1 byte');
  assert.equal(mod.formatCounterBadge('1 lines'), '1 line');
  assert.equal(mod.formatCounterBadge('  560   tokens  '), '560 tokens', 'repeated whitespace collapses to one space');
  assert.equal(mod.formatCounterBadge('560 tokens'), '560 tokens', 'a clean badge is left exactly as it is');
});

test('summarizeWorkLog carries when each step began and marks the slow ones', async () => {
  const mod = await loadWorkLog();
  const rawEntries = [
    { text: 'Starting...', at: 1000 },
    { text: 'Read your message', at: 1050 },
    ...Array.from({ length: 15 }, (_, i) => ({
      text: `Thinking... ${i === 0 ? 1 : i * 40} tokens`,
      at: 1200 + i * 1500,
    })),
    { text: 'Reading · src/App.tsx', at: 24200 },
    { text: 'Wrote answer', at: 25000 },
  ];
  const summary = mod.summarizeWorkLog(rawEntries, false);
  assert.ok(summary.steps.every((s) => typeof s.at === 'number'), 'every step carries when it began');
  const think = summary.steps.find((s) => s.kind === 'think');
  assert.equal(think.durationMs, 23000);
  assert.equal(think.slow, true, 'a 23s step reaches the slow threshold and is marked');
  assert.ok(summary.steps.some((s) => !s.slow), 'not every step is marked slow');
});

test('the readable work log strings are in all ten base catalogs', () => {
  const langs = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
  const read = (l) => JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'));
  assert.equal(read('en').s9233, 'Readable work log');
  for (const l of langs) {
    const cat = read(l);
    assert.ok(typeof cat.s9233 === 'string' && cat.s9233.trim(), `${l}: the label exists`);
    assert.ok(typeof cat.s9234 === 'string' && cat.s9234.trim(), `${l}: the hint exists`);
  }
});