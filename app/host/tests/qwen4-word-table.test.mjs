/**
 * The Models card follows the chosen Qwen4 word table (PLE): the download total adds the full-precision table unless it is on the disk, the memory line the RAM it adds where this PC holds it
 * in RAM (Control's ple_options[].download_extra_gb / ram_extra_gb, the same plan as setup and the TUI; the owner's goal: correct fit, RAM and disk numbers).  lib/qwen4.ts withWordTable.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json' }, logLevel: 'silent' });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-word-table-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const { withWordTable, wordTableExtraGb, wordTableShownExtra } = await bundle('./src/lib/qwen4');
const { sizeGb } = await bundle('./src/lib/format');

const OPTIONS = [{ id: 'default', ram_extra_gb: 0, download_extra_gb: 0 }, { id: 'bf16', ram_extra_gb: 19.7, download_extra_gb: 19.2 }];      // 41.0 GB chosen INSTEAD of the 21.8 GB own table
const FIT = { memoryGb: 45, vramUseGb: 12, ramUseGb: 33, spillGb: 0, known: true };

test('the standard table, or a build without the choice: the figures as they are', () => {
  const same = { downloadGb: 39.3, remainingGb: null, fit: FIT };
  assert.deepEqual(withWordTable(same, OPTIONS, 'default'), same);
  assert.deepEqual(withWordTable(same, [], 'bf16'), same);
  assert.deepEqual(withWordTable(same, undefined, 'bf16'), same);
});

test('Full precision: the download total changes by the swap setup makes, the memory line adds the RAM it takes', () => {
  const got = withWordTable({ downloadGb: 39.3, remainingGb: 2.1, fit: FIT }, OPTIONS, 'bf16');
  assert.equal(got.downloadGb, 58.5);
  assert.equal(got.remainingGb, 21.3);
  assert.equal(got.fit.ramUseGb, 52.7);
  assert.equal(got.fit.memoryGb, 64.7);
  assert.equal(got.fit.vramUseGb, 12, 'the card keeps its share');
});

test('a chosen table on the disk takes the own table out of the download, never below 0; a PC that reads it from the disk keeps its RAM', () => {
  const got = withWordTable({ downloadGb: 39.3, remainingGb: 0, fit: FIT }, [{ id: 'bf16', ram_extra_gb: 0, download_extra_gb: -21.8 }], 'bf16');
  assert.equal(got.downloadGb, 17.5);
  assert.equal(got.remainingGb, 0);
  assert.equal(got.fit.ramUseGb, 33);
});

test('the Models card uses the adjusted figures for the download line and the memory line', () => {
  const page = readFileSync(join(root, 'src/components/NativeModels.tsx'), 'utf8');
  assert.match(page, /const q4Figures = withWordTable\(\{ downloadGb: selectedSize\?\.download_gb \?\? null, remainingGb: selectedSize\?\.remaining_download_gb \?\? null, fit: configuring && selectedSize && !isQ4Selected \? fitOn\(selectedSize, labelHardware, true, \{ context, kv: q4Kv \}\) : null \}, q4PleOptions, q4Ple\);/);
  assert.match(page, /sizeGb\(q4Figures\.downloadGb \?\? selectedSize\.download_gb\)/);
  assert.match(page, /sizeGb\(q4Figures\.remainingGb!\)/);
  assert.match(page, /profileMemory\(selectedSize, q4Ple\)/);
  assert.match(page, /budget=\{unavailable \|\| deviceError \? null : q4Budget\}/);
  assert.match(page, /fit=\{unavailable \|\| deviceError \? null : q4Figures\.fit \?\? null\}/);
});

test('the option says the same extra the total moves by (the coordinator: "+41 GB" beside 39 -> 59 GB read as a contradiction)', () => {
  for (const extra of [19.2, 41, 0, -21.8]) {
    const o = { id: 'bf16', gb: 41, ram_extra_gb: 0, download_extra_gb: extra };
    const before = 39.3, after = withWordTable({ downloadGb: before }, [o], 'bf16').downloadGb;
    assert.equal(wordTableExtraGb(o), Math.max(0, extra));
    assert.equal(Math.round((after - before) * 10) / 10, Math.max(-before, extra), String(extra));
  }
  assert.equal(wordTableExtraGb({ gb: 41 }), 41, 'an older Control without the figure: the table size');
});

test('the select shows the extra, and with Full precision chosen the one-liner (and the PC disk line) under it', () => {
  const page = readFileSync(join(root, 'src/components/NativeModels.tsx'), 'utf8');
  assert.match(page, /tr\("\{0\} · \+\{1\} GB download", \[tr\(o\.label\), String\(wordTableShownExtra\(pleBaseGb, o\)\)\]\)/);
  assert.match(page, /pleBaseGb=\{selectedSize\?\.files_on_disk \? selectedSize\?\.remaining_download_gb \?\? null : selectedSize\?\.download_gb \?\? null\}/);
  assert.match(page, /picked && picked\.id !== 'default' && q4\.ple_hint \? <small className="muted native-ple-hint">\{tr\(q4\.ple_hint\)\}\{picked\.note \? <> \{tr\(picked\.note\)\}<\/> : null\}<\/small> : null/);
  for (const lang of ['en', 'de', 'es', 'fr', 'pt', 'ru', 'ja', 'ko', 'zh', 'he']) {
    const cat = JSON.parse(readFileSync(join(root, `src/locales/gtui-${lang}.json`), 'utf8'));
    assert.ok(cat.q488 && cat.q489, lang);
  }
  const en = JSON.parse(readFileSync(join(root, 'src/locales/gtui-en.json'), 'utf8'));
  assert.equal(en.q488, 'Slightly closer to the original model on the larger builds (up to a few percent on Q4_K_S), no change on the smallest.');
  assert.equal(en.q489, 'On this PC it is read from the disk: replies start a little slower.');
});

test('the option figure is the difference of the totals as they are SHOWN (the coordinator: 39 -> 59 GB beside "+19" read wrong)', () => {
  const cases = [[39.3, 19.2], [39.3, 41], [39.3, -21.8], [39.3, 0], [0.4, 41], [2.1, 19.2], [17.5, -21.8]];
  for (const [base, extra] of cases) {
    const o = { id: 'bf16', gb: 41, download_extra_gb: extra };
    const after = withWordTable({ downloadGb: base }, [o], 'bf16').downloadGb;
    const n = s => Number(String(s).replace(' GB', ''));
    assert.equal(wordTableShownExtra(base, o), Math.max(0, Math.round((n(sizeGb(after)) - n(sizeGb(base))) * 10) / 10), `${base} ${extra}`);
  }
  assert.equal(wordTableShownExtra(39.3, { id: 'bf16', download_extra_gb: 19.2 }), 20, '59 - 39');
  assert.equal(wordTableShownExtra(null, { id: 'bf16', download_extra_gb: 19.2 }), 19, 'no total: the extra itself');
});
