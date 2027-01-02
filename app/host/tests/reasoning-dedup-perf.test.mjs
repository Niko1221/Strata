import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import ts from 'typescript';

const HOST_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

async function loadTs(relPath) {
  const source = fs.readFileSync(path.join(HOST_DIR, relPath), 'utf8');
  const transpiled = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  return import(`data:text/javascript;base64,${Buffer.from(transpiled).toString('base64')}`);
}

function normalizeStepKeyRef(text) {
  return text.toLowerCase().replace(/[^a-z0-9\p{L}]+/gu, ' ').trim();
}

function pushUniqueRef(list, value) {
  const norm = normalizeStepKeyRef(value);
  if (!norm || norm.length < 4) return;
  const prev = list.at(-1);
  if (prev) {
    const prevNorm = normalizeStepKeyRef(prev);
    if (prevNorm === norm) return;
    if (norm.startsWith(prevNorm) || prevNorm.startsWith(norm)) {
      list[list.length - 1] = value;
      return;
    }
  }
  if (!list.some(item => normalizeStepKeyRef(item) === norm)) {
    list.push(value);
  }
}

test('#12984: extractReasoningSteps matches reference deduplication on prefix replacements, duplicates, and Unicode', async () => {
  const { extractReasoningSteps } = await loadTs('src/lib/reasoning.ts');

  const headings = [
    '## Checking database layout',
    '## Checking database layout and WAL journal',
    '## Inspecting query plan',
    '## Checking database',
    '## Checking database layout and WAL journal',
    '## Inspecting query plan',
    '## Проверка юникода шага',
    '## Проверка юникода шага один',
    '## Checking database',
    '## Finalizing response structure',
  ];

  const expectedMajor = [];
  for (const h of headings) {
    pushUniqueRef(expectedMajor, h.replace(/^#+\s+/, ''));
  }

  const result = extractReasoningSteps(headings.join('\n'), 50);
  assert.deepEqual(result.majorSteps, expectedMajor);
  assert.equal(result.totalSteps, expectedMajor.length);
});

test('#12984: extractReasoningSteps stays linear on 4000 distinct reasoning lines without blocking the main thread', async () => {
  const { extractReasoningSteps } = await loadTs('src/lib/reasoning.ts');
  const lines = Array.from(
    { length: 4000 },
    (_, i) => `Evaluating candidate reasoning step number ${i} with unique detail alpha ${i * 7}`,
  );
  const text = lines.join('\n');

  const t0 = performance.now();
  const res = extractReasoningSteps(text);
  const elapsedMs = performance.now() - t0;

  assert.equal(res.totalSteps, 4000);
  assert.equal(res.current, lines[lines.length - 1]);
  assert.ok(elapsedMs < 1000, `expected linear extraction under 1000ms, took ${elapsedMs.toFixed(1)}ms`);
});

test('#12984: ReasoningBlock skips extractReasoningSteps when a saved message is not streaming', () => {
  const src = fs.readFileSync(path.join(HOST_DIR, 'src/components/ReasoningBlock.tsx'), 'utf8');
  assert.match(src, /const needsProgress = thinking \|\| \(streaming && !open\);/);
  assert.match(src, /needsProgress \? extractReasoningSteps\(text\) : EMPTY_REASONING_PROGRESS/);
});
