// 0.2.36 NemoChonk-Nano-95B-A7B pictures (mirrors nemochonk_family.VISION_GPU_MIN_GIB): the Pixtral reader (the Vision shard, 1.62 GiB) runs on the processor and its RAM on a graphics card of LESS than 40 GB
// (8, 10, 12, 16, 20, 24, 32) and on the card from 40 GB; unified memory (Strix Halo, a Mac, DGX Spark) counts as 40 GB or more; the person's choice (Automatic / GPU / CPU, or Read pictures off) wins.
// The host (server/nemochonk.mjs) and the app (src/lib/nemochonk-pictures.ts) say the same thing; the figures of the fit and the note on the Models page follow the device.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  nemochonkVisionDevice, nemochonkVisionCost, nemochonkVisionPatch, nemochonkSavedVisionDevice, nemochonkPicturesCard, nemochonkVisionShard, withoutNemochonkVision,
  NEMOCHONK_VISION_GIB, NEMOCHONK_VISION_GPU_MIN_GB, NEMOCHONK_VISION_DEVICE_KEY,
} from '../server/nemochonk.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-nemochonk-pic-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');
const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'nemochonk_family.py'), 'utf8');

// the table: [card, expected device]
const card = vram_gb => ({ index: 0, name: 'x', vram_gb, usable: true, vendor: 'nvidia' });
const TABLE = [
  [card(8), 'cpu'], [card(10), 'cpu'], [card(12), 'cpu'], [card(16), 'cpu'], [card(20), 'cpu'],
  [card(24), 'cpu'], [card(23.99), 'cpu'], [card(23.6), 'cpu'], [card(23), 'cpu'], [card(32), 'cpu'],
  [card(40), 'gpu'], [card(39.99), 'gpu'], [card(39.6), 'gpu'], [card(39), 'gpu'], [card(38.5), 'cpu'],
  [{ ...card(0), vendor: 'apple' }, 'gpu'], [card(48), 'gpu'], [card(96), 'gpu'],
  [{ ...card(8), uma: true }, 'gpu'],                              // Strix Halo: a small BIOS carve-out beside a big shared pool
  [{ ...card(0), uma: true, unified_gb: 96 }, 'gpu'],              // a Mac, DGX Spark
  [{ ...card(8), unified_gb: 64 }, 'gpu'],
  [null, 'cpu'], [undefined, 'cpu'], [{}, 'cpu'], [card(0), 'cpu'],
];

test('the rule: below 40 GB the processor, from 40 GB the card, unified memory counts as 40 GB or more', () => {
  for (const [c, want] of TABLE) assert.equal(nemochonkVisionDevice(c, null), want, JSON.stringify(c));
  assert.equal(NEMOCHONK_VISION_GPU_MIN_GB, 40);
  assert.equal(nemochonkVisionDevice(card(20), 'yes'), 'cpu', 'Automatic is the rule');
  assert.equal(nemochonkVisionDevice(card(20), undefined), 'cpu');
});

test('the person\'s choice wins over the rule, both ways', () => {
  assert.equal(nemochonkVisionDevice(card(8), 'gpu'), 'gpu');
  assert.equal(nemochonkVisionDevice(card(12), 'gpu'), 'gpu');
  assert.equal(nemochonkVisionDevice(card(32), 'cpu'), 'cpu');
  assert.equal(nemochonkVisionDevice({ ...card(8), uma: true }, 'cpu'), 'cpu');
});

test('the app\'s rule (src/lib/nemochonk-pictures.ts) is the host\'s rule, for every row of the table and every choice', async () => {
  const lib = await bundle('./src/lib/nemochonk-pictures');
  for (const [c, want] of TABLE) {
    assert.equal(lib.nemochonkPicturesDevice(c, null), want, JSON.stringify(c));
    for (const choice of [undefined, null, 'yes', 'no', 'cpu', 'gpu']) assert.equal(lib.nemochonkPicturesDevice(c, choice), nemochonkVisionDevice(c, choice), `${JSON.stringify(c)} / ${choice}`);
  }
  assert.equal(lib.nemochonkPicturesDevice(card(8), null, true), 'gpu', 'the catalog row says the PC is a unified-memory one');
  assert.equal(lib.NEMOCHONK_VISION_GIB, NEMOCHONK_VISION_GIB);
  assert.equal(lib.NEMOCHONK_VISION_GPU_MIN_GB, NEMOCHONK_VISION_GPU_MIN_GB);
  // the 1.62 GiB is the Vision shard of the Python family module
  assert.match(python, /NemoChonk-Nano-95B-A7B-Vision\.strata": \(1_742_110_720,/);
  assert.equal(Math.round(1_742_110_720 / 2 ** 30 * 100) / 100, NEMOCHONK_VISION_GIB);
});

test('the fit figures count the 1.62 GiB in RAM on the processor and in video memory on the card', async () => {
  const lib = await bundle('./src/lib/nemochonk-pictures');
  assert.deepEqual(nemochonkVisionCost('cpu'), { ram_gb: 1.62, vram_gb: 0 });
  assert.deepEqual(nemochonkVisionCost('gpu'), { ram_gb: 0, vram_gb: 1.62 });
  assert.deepEqual(lib.nemochonkPicturesCost('cpu'), { ramGb: 1.62, vramGb: 0 });
  assert.deepEqual(lib.nemochonkPicturesCost('gpu'), { ramGb: 0, vramGb: 1.62 });
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);
  for (const vram of [8, 12, 16, 20, 24, 32]) { // below 40 GB: the processor reads, the RAM is 1.62 short, the card keeps all of it
    const hw = lib.nemochonkFitHardware({ ram_gb: 32, vram_gb: vram }, nemochonkVisionDevice(card(vram), null));
    close(hw.ram_gb, 32 - 1.62); close(hw.vram_gb, vram);
  }
  for (const vram of [40, 48, 96]) {          // from 40 GB: the card reads, the RAM keeps all of it
    const hw = lib.nemochonkFitHardware({ ram_gb: 32, vram_gb: vram }, nemochonkVisionDevice(card(vram), null));
    close(hw.ram_gb, 32); close(hw.vram_gb, vram - 1.62);
  }
  const uma = lib.nemochonkFitHardware({ ram_gb: 128, vram_gb: 96 }, nemochonkVisionDevice({ uma: true, vram_gb: 96 }, null));
  close(uma.vram_gb, 96 - 1.62); close(uma.ram_gb, 128);
  assert.deepEqual(lib.nemochonkFitHardware({ ram_gb: 1, vram_gb: 1 }, 'cpu'), { ram_gb: 0, vram_gb: 1 }, 'never below zero');
  assert.deepEqual(lib.nemochonkFitHardware({ ram_gb: null, vram_gb: 8 }, 'cpu'), { ram_gb: null, vram_gb: 8 }, 'an unknown figure stays unknown');
  // the fit verdict reads the adjusted memory (the Models page passes it to versionFit)
  const { versionFit } = await bundle('./src/lib/native-fit');
  const v = mode => ({ ram_needed_gb: 16, memory_gb: 50, fit_gb: 50, experts_gb: 46, nemochonk: { mode } });
  assert.equal(versionFit(v('ram_vram_zero_ssd'), lib.nemochonkFitHardware({ ram_gb: 32, vram_gb: 8 }, 'cpu')), 'fits');
  assert.equal(versionFit(v('cross_tier_ssd'), lib.nemochonkFitHardware({ ram_gb: 32, vram_gb: 8 }, 'cpu')), 'ssd');
});

test('the note under Read pictures says where, in the words of the owner rule, and is in all ten languages', async () => {
  const lib = await bundle('./src/lib/nemochonk-pictures');
  assert.equal(lib.nemochonkPicturesNote('cpu'), 'Pictures: read on the processor (needs ~1.6 GiB RAM)');
  assert.equal(lib.nemochonkPicturesNote('gpu'), 'Pictures: read on the graphics card (uses ~1.6 GiB of video memory)');
  const dir = join(root, 'src', 'locales');
  const langs = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he'];
  const catalogs = Object.fromEntries(langs.map(l => [l, JSON.parse(readFileSync(join(dir, `gtui-${l}.json`), 'utf8'))]));
  assert.equal(catalogs.en.nc03, lib.nemochonkPicturesNote('cpu'));
  assert.equal(catalogs.en.nc04, lib.nemochonkPicturesNote('gpu'));
  for (const l of langs.slice(1)) for (const k of ['nc03', 'nc04']) {
    assert.ok(catalogs[l][k] && catalogs[l][k] !== catalogs.en[k], `${l} ${k}`);
    assert.ok(/1[.,]6/.test(catalogs[l][k]), `${l} ${k} keeps the figure`);
  }
  assert.match(catalogs.fr.nc03, /Images : /, 'French: no-break space before the colon');
});

test('a Load\'s picture word is written into nemochonk_vision_device; no takes the shard out of the start', () => {
  assert.equal(NEMOCHONK_VISION_DEVICE_KEY, 'nemochonk_vision_device');
  assert.deepEqual(nemochonkVisionPatch('cpu', card(32)), { nemochonk_vision_device: 'cpu' });
  assert.deepEqual(nemochonkVisionPatch('gpu', card(8)), { nemochonk_vision_device: 'gpu' });
  assert.deepEqual(nemochonkVisionPatch('yes', card(12)), { nemochonk_vision_device: 'cpu' }, 'Automatic on a 12 GB card: the processor');
  assert.deepEqual(nemochonkVisionPatch('yes', card(24)), { nemochonk_vision_device: 'cpu' }, 'Automatic on a 24 GB card: the processor');
  assert.deepEqual(nemochonkVisionPatch('yes', card(40)), { nemochonk_vision_device: 'gpu' });
  assert.deepEqual(nemochonkVisionPatch('yes', { uma: true, vram_gb: 4 }), { nemochonk_vision_device: 'gpu' });
  assert.deepEqual(nemochonkVisionPatch('yes', null), { nemochonk_vision_device: 'cpu' });
  assert.deepEqual(nemochonkVisionPatch('no', card(32)), { nemochonk_vision: null, nemochonk_vision_device: null });
  assert.deepEqual(nemochonkVisionPatch(undefined, card(32)), {});
  assert.equal(nemochonkSavedVisionDevice({ nemochonk_vision_device: 'cpu' }), 'cpu');
  assert.equal(nemochonkSavedVisionDevice({ nemochonk_vision_device: 'auto' }), null);
  assert.equal(nemochonkSavedVisionDevice({}), null);
  assert.equal(nemochonkPicturesCard({ gpus: [card(8), card(24), { ...card(48), usable: false }] }).vram_gb, 24, 'the biggest usable card');
  assert.equal(nemochonkPicturesCard({ gpus: [] }), null);
  const control = src('server/native-control.mjs');
  assert.match(control, /isNemochonk\(cfg\)&&\(noReader\|\|args\.vision!==undefined\)\)\{for\(const \[k,v\] of Object\.entries\(nemochonkVisionPatch\(noReader\?'no':args\.vision,nemochonkPicturesCard\(snapshot\.hardware\)\)\)\)/);
  assert.match(control, /nemochonkPictureArgs\(config,got\.mmproj,device\)/, 'a fetched shard goes in as the engine\'s own flags (a pack: --vision FILE --vision-mode, a GGUF: --mmproj)');
});

test('the run-config checker knows nemochonk_vision_device: cpu or gpu, nothing else', async () => {
  const { checkRunConfig } = await import('../server/run-config-check.mjs');
  const base = { exe: 'component:strata-nemochonk', arch: 'nemochonk', tokenizer: 't', args: ['--model', 'm.strata'] };
  for (const word of ['cpu', 'gpu']) assert.deepEqual(checkRunConfig(JSON.stringify({ ...base, nemochonk_vision_device: word })).issues.filter(i => i.level === 'error' || i.level === 'warning'), [], word);
  assert.equal(checkRunConfig(JSON.stringify({ ...base, nemochonk_vision_device: 'auto' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ ...base, nemochonk_vision_device: 1 })).ok, false);
});

test('the picture shard of a NemoChonk start is --mmproj FILE too (what the launcher writes), and goes with its device words', () => {
  const cfg = { arch: 'nemochonk', args: ['--model', '/m/U.strata', '--mmproj', '/m/NemoChonk-Nano-95B-A7B-Vision.strata', '--ctx', '131072'] };
  assert.equal(nemochonkVisionShard(cfg), '/m/NemoChonk-Nano-95B-A7B-Vision.strata');
  assert.equal(nemochonkVisionShard({ ...cfg, args: ['--mmproj', '--ctx'] }), null);
  assert.deepEqual(withoutNemochonkVision(cfg.args), ['--model', '/m/U.strata', '--ctx', '131072']);
  assert.deepEqual(withoutNemochonkVision(['--vision', 'v', '--vision-device', 'cpu', '--mmproj', 'm', '--kv', 'q8_0']), ['--kv', 'q8_0']);
});

test('the Models page and the setup screen show the note, count the reader in the fit figures and keep the device menu', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /nemoPictures = isNemoSelected && !!selectedSize\?\.images && !noReader && vision !== 'no' \? nemochonkPicturesDevice\(pcGpu, vision, selectedSize\?\.nemochonk\?\.unified\) : null/);
  assert.match(models, /nemochonkFitHardware\(labelHardwareKept, nemoPictures\) : labelHardwareKept/);
  assert.match(models, /nemochonkPicturesNote\(nemoPictures\)/);
  assert.match(models, /expert && \(!isHy4Selected \|\| isNemoSelected\) && vision !== 'no' \? <Select ariaLabel=\{tr\("Image encoder device"\)\}/, 'the Automatic / GPU / CPU menu is there (Expert) and Read pictures is the off switch');
  const guided = src('src/components/GuidedSetup.tsx');
  assert.match(guided, /nemochonkPicturesNote\(nemochonkPicturesDevice\(setupCard, null, version\.nemochonk\?\.unified\)\)/);
});
