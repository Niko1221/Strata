/** The version list: for one base model, the recommendation and the downloaded versions on top, every other version once below, a fit word per row. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { loadGpuLib } from './helpers/load-gpu-lib.mjs';

const { versionGroups, versionFit, recommendedVersions, PICK_NOTE } = await loadGpuLib('native-fit');
const source = await readFile(new URL('../src/components/VersionPicker.tsx', import.meta.url), 'utf8');

const v = (sourceFamily, model, download_gb, extra = {}) => ({ id: sourceFamily === 'qwen' ? model.toLowerCase() : `${sourceFamily}-${model.toLowerCase()}`, sourceFamily, model, download_gb, memory_gb: download_gb * 0.62, ...extra });
const qwen38 = [v('qwen', 'Q2_0', 66.4), v('qwen', 'IQ2_XS', 68), v('qwen', 'IQ3_XXS', 75.8), v('qwen', 'IQ3_S', 83.6), v('swift', 'IQ2_XS', 68), v('swift', 'IQ3_S', 83.6), v('coder', 'IQ1_M', 58.4), v('unsloth', 'UD-Q4_K_XL', 111.3), v('gyro', 'Gyro-S', 58.5), v('gyro', 'Gyro-M', 92)];
const ids = list => list.map(x => x.id);

test('top: the recommendation and the downloaded versions; below: all the others; nothing doubled, nothing lost', () => {
  const have = new Set(['gyro-gyro-s', 'swift-iq2_xs']);
  const { top, more } = versionGroups(qwen38, new Set(), have, 'iq3_s');
  assert.deepEqual(ids(top), ['iq3_s', 'gyro-gyro-s', 'swift-iq2_xs'], 'the pick first, then the downloaded ones by size');
  assert.equal(top.length + more.length, qwen38.length);
  assert.deepEqual([...ids(top), ...ids(more)].sort(), ids(qwen38).sort());
  assert.ok(!more.some(x => top.includes(x)), 'a version at the top never appears again below');
  assert.deepEqual(more.map(x => x.download_gb), [...more.map(x => x.download_gb)].sort((a, b) => a - b), 'the others by size');
});

test('IQ3_S downloaded and recommended: it is at the top once, with its readiness and goal shown together', async () => {
  const pick = { family: 'qwen', model: 'IQ3_S', why: '64 GB tier' };
  const recommended = recommendedVersions(qwen38, pick);
  assert.equal(recommended[0].v.id, 'iq3_s', 'the pick for this PC comes first');
  assert.equal(recommended[0].r.note, PICK_NOTE);
  const { top, more } = versionGroups(qwen38, new Set(), new Set(['iq3_s']), recommended.map(r => r.v.id));
  assert.equal(top[0].id, 'iq3_s');
  assert.equal([...top, ...more].filter(x => x.id === 'iq3_s').length, 1);
  const { quantShortlist } = await loadGpuLib('quant-picker');
  const rows = qwen38.map(v => ({ v, ready: v.id === 'iq3_s', goal: v.id === 'iq3_s' ? 'system' : undefined }));
  const shortlist = quantShortlist(rows, 'iq3_s');
  assert.deepEqual(shortlist.map(r => [r.v.id, r.ready]), [['iq3_s', true]]);
  assert.match(source, /version-rank-badge/);
});

test('the recommended versions from us come first, in order, then the downloaded ones, then the rest', () => {
  const pick = { family: 'qwen', model: 'IQ3_S', why: '64 GB tier' };
  const rec = recommendedVersions(qwen38, pick);
  assert.deepEqual(rec.map(r => r.v.id), ['iq3_s', 'gyro-gyro-s', 'swift-iq2_xs', 'unsloth-ud-q4_k_xl'], 'the pick, then the fixed picks');
  const have = new Set(['coder-iq1_m', 'iq3_s']);
  const { top, more } = versionGroups(qwen38, new Set(), have, rec.map(r => r.v.id));
  assert.deepEqual(ids(top), ['iq3_s', 'gyro-gyro-s', 'swift-iq2_xs', 'unsloth-ud-q4_k_xl', 'coder-iq1_m']);
  assert.equal(top.length + more.length, qwen38.length, 'none lost');
  assert.ok(!more.some(x => ids(top).includes(x.id)), 'none twice');
  // A base model whose versions are not in the fixed list still shows the engine's own pick.
  const other = [{ id: 'other-a', sourceFamily: 'other', model: 'A', download_gb: 50 }, { id: 'other-b', sourceFamily: 'other', model: 'B', download_gb: 60 }];
  assert.deepEqual(recommendedVersions(other, { family: 'other', model: 'B' }).map(r => r.v.id), ['other-b']);
  assert.deepEqual(recommendedVersions(other, null), [], 'no pick and no fixed picks: nothing is recommended');
});

test('no downloads and no pick: everything is in the one list below, and the first-run page leaves out what it shows elsewhere', () => {
  const { top, more } = versionGroups(qwen38, new Set(['iq3_s', 'gyro-gyro-s']), undefined, undefined);
  assert.equal(top.length, 0);
  assert.equal(more.length, qwen38.length - 2);
  assert.ok(!more.some(x => x.id === 'iq3_s' || x.id === 'gyro-gyro-s'));
});

test("the list uses single-line Discover fit bands (Fits / Likely to fit / May run slower)", () => {
  const big = { id: 'x', download_gb: 111, memory_gb: 78 }, small = { id: 'y', download_gb: 66, memory_gb: 35 };
  assert.equal(versionFit(small, { ram_gb: 128, vram_gb: 24 }), 'fits');
  assert.equal(versionFit(big, { ram_gb: 64, vram_gb: 12 }), 'ssd', 'part of the experts read from the SSD');
  assert.equal(versionFit(small, null), 'unknown', 'no hardware figures: no claim');
  assert.match(source, /'Fits'/);
  assert.match(source, /'Likely to fit'/);
  assert.match(source, /'May run slower'/);
  assert.doesNotMatch(source, /Fits with SSD streaming/);
  assert.doesNotMatch(source, /Compact · fastest|High accuracy|Maximum detail/);
});

test("one rule (owner 2026-11-08): the weight files without the lookup table against RAM + VRAM, nothing taken off", () => {
  // NVFP4: 69 GB of weights. 63.1 GB of RAM and a 11.9 GB card hold 75 GB: it fits, whatever the engine's old RAM-only words said.
  const nvfp4 = { id: 'nvfp4-nvfp4', download_gb: 128, ram_needed_gb: 80, experts_gb: 68, memory_gb: 69, on_this_pc: 'does not fit' };
  assert.equal(versionFit(nvfp4, { ram_gb: 63.1, vram_gb: 11.9 }), 'fits');
  assert.equal(versionFit(nvfp4, { ram_gb: 31, vram_gb: 32 }), 'ssd', 'the V100 32 GB with 31 GB of RAM: 63 GB');
  assert.equal(versionFit({ id: 'u', download_gb: 84, memory_gb: 51.3 }, { ram_gb: 31, vram_gb: 32 }), 'fits', 'UD-IQ3_XXS / IQ3_S there: 51 GB');
  assert.equal(versionFit({ id: 'x', download_gb: 1, memory_gb: 63 }, { ram_gb: 31, vram_gb: 32 }), 'fits', 'exactly as much as there is');
  assert.equal(versionFit({ id: 'x', download_gb: 1, memory_gb: 63.1 }, { ram_gb: 31, vram_gb: 32 }), 'ssd');
  assert.equal(versionFit({ id: 'x', download_gb: 1, memory_gb: 40, fit_gb: 150 }, { ram_gb: 64, vram_gb: 24 }), 'ssd', "the catalog's own files size, not the CPU's share");
  assert.equal(versionFit({ id: 'x', download_gb: 1, memory_gb: 40, fit_gb: 60 }, { ram_gb: 64, vram_gb: 24 }), 'fits');
  assert.equal(versionFit({ ...nvfp4, on_this_pc: 'does not fit' }, { ram_gb: 32, vram_gb: 24 }), 'ssd', 'a smaller PC still runs it, slower');
  assert.equal(versionFit({ ...nvfp4, on_this_pc: 'tight' }, { ram_gb: 128, vram_gb: 32 }), 'fits');
});

test("no card, little memory, a Mac with too little: the same two words, never 'Doesn't fit' (owner 11-08)", () => {
  const v = { id: 'x', download_gb: 66, memory_gb: 35 };
  for (const words of ['does not fit: it needs one or more graphics cards', 'does not fit', 'does not fit: this Mac has too little memory'])
    assert.equal(versionFit({ ...v, on_this_pc: words }, { ram_gb: 8, vram_gb: 0 }), 'ssd', words);
  assert.equal(versionFit({ ...v, on_this_pc: 'does not fit' }, null), 'unknown', 'no hardware figures: no claim');
  assert.equal(versionFit({ ...v, on_this_pc: 'does not fit: about 120 GB of its experts would be read from the SSD' }, { ram_gb: 128, vram_gb: 24 }), 'fits', '35 GB fit 152 GB, whatever the old words said');
});

test('the size is the files without the lookup table (fit_gb): UD-IQ4_XS-v31 is 64.9 GB, 63 GB do not hold it', () => {
  const pc = { ram_gb: 31, vram_gb: 32 };
  assert.equal(versionFit({ id: 'ud-iq4_xs-v31', download_gb: 93.7, memory_gb: 61.4, fit_gb: 64.9 }, pc), 'ssd');
  assert.equal(versionFit({ id: 'ud-q3_k_xl', download_gb: 89.5, memory_gb: 57.2, fit_gb: 60.7 }, pc), 'fits');
  assert.equal(versionFit({ id: 'iq3_s', download_gb: 83.6, memory_gb: 51.3, fit_gb: 54.8 }, pc), 'fits');
});

test("the list is for one base model: the page passes only the chosen model's versions", async () => {
  const screen = await readFile(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
  assert.match(screen, /const allFamilyVersions = selectedFamily\?\.sizes \?\? \[\];/);
  assert.match(screen, /<VersionPicker [^>]*versions=\{pickerVersions\} fullVersions=\{allFamilyVersions\}/);
  assert.ok(!/models=\{families\}/.test(screen));
});

test('family groups conserve IDs, keep each goal unique and lead with the ready selection', async () => {
  const { groupedVersions, quantShortlist } = await loadGpuLib('quant-picker');
  const rows = qwen38.map(v => ({v, ready: v.id === 'q2_0', goal: {iq3_s:'system',q2_0:'speed','unsloth-ud-q4_k_xl':'quality'}[v.id]}));
  const groups = groupedVersions(rows, []);
  assert.deepEqual(groups.map(([name]) => name), ['GSQ-RCO','Unsloth','Swift 1.5','Gyro','Coder']);
  assert.deepEqual(groups.flatMap(([,rs]) => rs.map(r => r.v.id)).sort(), ids(qwen38).sort());
  assert.deepEqual(quantShortlist(rows, 'q2_0').map(r => r.v.id), ['q2_0','iq3_s','unsloth-ud-q4_k_xl']);
  rows[0].reason = 'Blocked';
  assert.deepEqual(quantShortlist(rows, 'q2_0').map(r => r.v.id), ['iq3_s','unsloth-ud-q4_k_xl']);
  assert.match(source, /expanded && <span className="version-row__tech">/);
});

test('matching preserves publisher, exact revisions, build IDs and literal query text', async () => {
  const { groupedVersions, quantCode, versionName, quantAttribution, matchRanges } = await loadGpuLib('quant-picker');
  const { modelTerms, versionKey, matchesModel } = await loadGpuLib('model-search');
  const versions = ['UD-IQ4_XS','UD-IQ4_XS-v31','UD-Q4_K_XL'].map(model => v('unsloth', model, 90));
  const words = modelTerms('unsloth Ｑ４');
  assert.equal(groupedVersions(versions.map(v => ({v})),words)[0][1][0].v.model,'UD-Q4_K_XL');
  assert.deepEqual(versions.filter(x => matchesModel(versionKey(x, versionName(x)),modelTerms('ud iq4 xs v31'))), [versions[1]]);
  assert.equal(versionName(versions[1]),'Unsloth · UD-IQ4_XS-v31');
  assert.deepEqual(matchRanges('UD-IQ4_XS-v31', ['iq4xs','v31']), [[3,9],[10,13]]);
  const variant = v('qwen4-35b-a3b', 'UkisAI-GSQ-RCO-IQ3_S', 20);
  assert.equal(quantCode(variant), 'IQ3_S');
  assert.equal(quantAttribution(variant), 'UkisAI · Swift');
  assert.equal(matchesModel(versionKey(variant, ''), modelTerms('ukisai gsq iq3s')), true);
  assert.equal(matchesModel(versionKey(variant, ''), modelTerms('[<script>]')), false);
});
