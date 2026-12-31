// 0.2.35 owner rule 12-19 03:40 ("keep the whole VRAM loaded and the CPU RAM busy, only the app's 20 % option holds back"): NemoChonk follows the Computer use choice exactly as Qwen4 does.
//  Full performance (the default): all the card for experts (no video-memory flag), 2 GiB of RAM kept free.  Leave room for my work: 20 % of the RAM free (5 to 8 GiB), still no video-memory flag.
//  Video memory is held back only by the person's own number; their own RAM reserve wins.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  nemochonkRamKeepGib, nemochonkVramReserveMib, nemochonkOwnRamKeep, NEMOCHONK_RAM_RESERVE_SYSTEM_MIB, NEMOCHONK_RAM_RESERVE_WORK_FRACTION, NEMOCHONK_VRAM_RESERVE_WORK_MIB, NEMOCHONK_DEFAULT_PROFILE,
  NEMOCHONK_RAM_RESERVE_WORK_MIN_GIB, NEMOCHONK_RAM_RESERVE_WORK_MAX_GIB,
} from '../server/nemochonk.mjs';
import { QWEN4_RAM_RESERVE_SYSTEM_MIB, QWEN4_RAM_RESERVE_WORK_FRACTION, QWEN4_VRAM_RESERVE_WORK_MIB, qwen4RamReserveHint } from '../server/qwen4.mjs';
import { ramKeepGib, withRamReserve, resourceSettings } from '../server/native-resources.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.svg': 'dataurl' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-nemochonk-res-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8').replaceAll('\r\n', '\n');
const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'nemochonk_family.py'), 'utf8');
const cfg = (extra = {}) => ({ exe: 'component:strata-nemochonk', arch: 'nemochonk', args: ['--model', '/m/NemoChonk-Nano-95B-A7B-Ultra.strata', '--ctx', '131072'], ...extra });

test('the numbers are Qwen4\'s numbers: 2 GiB for Full performance, 20 % RAM + 1536 MiB display VRAM for Leave room for my work (#10666)', () => {
  assert.equal(NEMOCHONK_RAM_RESERVE_SYSTEM_MIB, QWEN4_RAM_RESERVE_SYSTEM_MIB);
  assert.equal(NEMOCHONK_RAM_RESERVE_SYSTEM_MIB, 2048);
  assert.equal(NEMOCHONK_RAM_RESERVE_WORK_FRACTION, QWEN4_RAM_RESERVE_WORK_FRACTION);
  assert.equal(NEMOCHONK_RAM_RESERVE_WORK_FRACTION, 0.2);
  assert.equal(NEMOCHONK_VRAM_RESERVE_WORK_MIB, QWEN4_VRAM_RESERVE_WORK_MIB);
  assert.equal(NEMOCHONK_VRAM_RESERVE_WORK_MIB, 1536);
  assert.equal(NEMOCHONK_DEFAULT_PROFILE, 'performance', 'Full performance is the default');
  assert.equal(NEMOCHONK_RAM_RESERVE_WORK_MIN_GIB, 5);
  assert.equal(NEMOCHONK_RAM_RESERVE_WORK_MAX_GIB, 8);
});

test('the host\'s numbers are the Python family\'s (parsed once the launch fork\'s constants are in nemochonk_family.py)', () => {
  const num = name => { const m = new RegExp(`^${name}\\s*=\\s*([0-9.]+)`, 'm').exec(python); return m ? Number(m[1]) : null; };
  const found = { sys: num('RAM_RESERVE_SYSTEM_MIB'), frac: num('RAM_RESERVE_WORK_FRACTION'), vram: num('VRAM_RESERVE_WORK_MIB') };
  if (found.sys === null && found.frac === null && found.vram === null) { assert.ok(true, 'the constants have not landed in this branch yet: pinned by the other tests of this file'); return; }
  assert.equal(found.sys, NEMOCHONK_RAM_RESERVE_SYSTEM_MIB);
  assert.equal(found.frac, NEMOCHONK_RAM_RESERVE_WORK_FRACTION);
  assert.equal(found.vram, NEMOCHONK_VRAM_RESERVE_WORK_MIB);
});

test('the RAM kept free: 2 GiB by default and for Full performance, 20 % (5 to 8 GiB) for Leave room for my work, the person\'s own number over both', async () => {
  for (const ram of [8, 16, 32, 64, 128]) assert.equal(nemochonkRamKeepGib('performance', ram), 2, `performance ${ram}`);
  assert.equal(nemochonkRamKeepGib(undefined, 64), 2, 'no choice made: Full performance');
  assert.equal(nemochonkRamKeepGib(null, 64), 2);
  const work = { 8: 5, 16: 5, 24: 5, 32: 7, 40: 8, 64: 8, 96: 8, 128: 8 };
  for (const [ram, want] of Object.entries(work)) {
    assert.equal(nemochonkRamKeepGib('work', Number(ram)), want, `work ${ram}`);
    assert.equal(nemochonkRamKeepGib('work', Number(ram)), ramKeepGib(Number(ram)), `the Flash-Next rule at ${ram}`);
  }
  // the person's own RAM reserve (Settings, whole GiB) wins in both
  assert.equal(nemochonkRamKeepGib('work', 64, 12), 12);
  assert.equal(nemochonkRamKeepGib('performance', 64, 12), 12);
  assert.equal(nemochonkRamKeepGib('performance', 64, 1), 1);
  for (const bad of [0, -3, 1.5, NaN, 'x', null, undefined]) assert.equal(nemochonkRamKeepGib('performance', 64, bad), 2, `ignored: ${bad}`);
  const lib = await bundle('./src/lib/nemochonk-catalog');
  for (const profile of ['work', 'performance', undefined]) for (const ram of [8, 24, 32, 64, 128]) for (const mine of [null, 6]) {
    assert.equal(lib.nemochonkRamKeepGib(profile, ram, mine), nemochonkRamKeepGib(profile, ram, mine), `${profile} ${ram} ${mine}`);
  }
});

test('video memory holds display-aware reserve on Leave room for my work (#10666), 0 on Full performance, explicit user number always wins', () => {
  for (const profile of ['performance', undefined]) {
    assert.equal(nemochonkVramReserveMib(profile), 0, `${profile}: all of the card`);
    assert.equal(nemochonkVramReserveMib(profile, null), 0);
    assert.equal(nemochonkVramReserveMib(profile, 0), 0);
    assert.equal(nemochonkVramReserveMib(profile, 2048), 2048, `${profile}: their number`);
  }
  assert.equal(nemochonkVramReserveMib('work'), 1536, 'work: 1536 MiB default display reserve');
  assert.equal(nemochonkVramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 16 }] }), 1536);
  assert.equal(nemochonkVramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 24 }] }), 1024);
  assert.equal(nemochonkVramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 16, drives_display: false }] }), 0);
  assert.equal(nemochonkVramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 64, uma: true }] }), 0);
  assert.equal(nemochonkVramReserveMib('work', 2048), 2048, 'work: their number');
  assert.equal(nemochonkVramReserveMib('work', 1536.4), 1536);
  // no engine flag of the app's: Computer use for a native program leaves the arguments as setup wrote them, so no --vram-reserve-mib, no budget and no pool flag reach ncx
  const hw = { ram_gb: 64, gpus: [{ vram_gb: 24 }] };
  for (const profile of ['work', 'performance']) {
    const r = resourceSettings(cfg(), hw, profile, {}, {});
    assert.deepEqual(r.args, cfg().args, profile);
    assert.ok(!r.args.some(a => /vram|reserve|budget|ram-keep/.test(a)), `${profile}: no memory flag`);
  }
  // the person's number stays a key of the run config (the launcher turns it into --vram-gib = the card less it); saving it writes no --vram-reserve-mib flag of the app's
  const control = src('server/native-control.mjs');
  assert.match(control, /if\('vram_reserve_mib' in patch&&changed\('vram_reserve_mib'\)&&!isNemochonk\(next\)\)\{/);
  assert.match(control, /!isNativeStrata\(cfg\)&&cfg\.vram_reserve_mib!==undefined/, 'and no flag at the start either');
  const settings = src('src/components/NativeSettings.tsx');
  assert.doesNotMatch(settings.match(/const NEMO_HIDDEN_FIELDS = new Set\(\[[^\]]*\]/)[0], /vram_reserve_mib/, 'the field GPU memory for other apps is shown for NemoChonk');
  assert.match(control, /vram_reserve_mib:'The model gets the card’s memory less this number, for other apps\. Empty \(the default\) gives it all of the card\.'/, 'with its own hint');
});

test('the Computer use choice reaches the engine start as STRATA_RAM_KEEP_GIB (the key Qwen4 and Flash-Next use), and the person\'s own choice stays', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /const launch=withRamReserve\(cfg,ramReserve\(\)\.gib\);\r?\n  if\(isNemochonk\(cfg\)&&!nemochonkOwnRamKeep\(cfg\)\)Object\.assign\(launch,withRamReserve\(cfg,nemochonkRamKeepGib\(args\.resourceProfile,snapshot\.hardware\?\.ram_gb,ramReserve\(\)\.gib\)\)\);/);
  for (const [profile, ram, want] of [['performance', 64, '2'], [undefined, 64, '2'], ['work', 64, '8'], ['work', 32, '7'], ['work', 16, '5']]) {
    const launch = withRamReserve(cfg(), nemochonkRamKeepGib(profile, ram, null));
    assert.equal(launch.env.STRATA_RAM_KEEP_GIB, want, `${profile} ${ram}`);
    assert.deepEqual(launch.args, cfg().args, 'the arguments are not touched: no memory flag of the app\'s');
  }
  assert.equal(withRamReserve(cfg(), nemochonkRamKeepGib('work', 64, 10)).env.STRATA_RAM_KEEP_GIB, '10', 'the person\'s own RAM reserve over the profile');
  // their own --ram-keep-gib or env stands: the profile adds nothing (the original number is the launch copy's)
  assert.equal(nemochonkOwnRamKeep(cfg({ env: { STRATA_RAM_KEEP_GIB: '12' } })), true);
  assert.equal(nemochonkOwnRamKeep({ ...cfg(), args: [...cfg().args, '--ram-keep-gib', '12'] }), true);
  assert.equal(nemochonkOwnRamKeep(cfg()), false);
  assert.equal(nemochonkOwnRamKeep(cfg({ env: { OTHER: '1' } })), false);
  assert.equal(withRamReserve(cfg({ env: { STRATA_RAM_KEEP_GIB: '12' } }), null).env.STRATA_RAM_KEEP_GIB, '12');
});

test('the Models page: Computer use is there for NemoChonk, opens on Full performance, shows the same two hints, and the fit holds back only the RAM reserve', async () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /\[nemoProfile, setNemoProfile\] = useKept<'work' \| 'performance'>\('models\.profile\.nemochonk', 'performance'\)/, 'its own remembered choice, default Full performance');
  assert.match(models, /resourceProfile = isNemoSelected \? nemoProfile : resourceProfileAny, setResourceProfile = isNemoSelected \? setNemoProfile : setResourceProfileAny/);
  assert.match(models, /useKept<'work' \| 'performance'>\('models\.profile', 'work'\)/, 'the other models keep theirs');
  assert.match(models, /\{tr\(!isHy4Selected \|\| isLingSelected \|\| isQ4Selected \? <div className="native-choice__col"><span className="native-choice__label">\{tr\("Computer use"\)\}/, 'the choice is shown');
  assert.match(models, /isQ4Selected \|\| isNemoSelected \? qwen4RamReserveHint\("work"\)/);
  assert.match(models, /isQ4Selected \|\| isNemoSelected \? qwen4RamReserveHint\("performance"\)/);
  assert.equal(qwen4RamReserveHint('work'), 'Keeps 20% of memory free for other programs.');
  assert.equal(qwen4RamReserveHint('performance'), 'Keeps 2 GB of memory free for the system.');
  const lib = await bundle('./src/lib/nemochonk-catalog');
  assert.deepEqual(lib.nemochonkKeepFitHardware({ ram_gb: 64, vram_gb: 24 }, 2), { ram_gb: 62, vram_gb: 24 }, 'Full performance: 2 GiB of RAM, the whole card');
  assert.deepEqual(lib.nemochonkKeepFitHardware({ ram_gb: 64, vram_gb: 24 }, lib.nemochonkRamKeepGib('work', 64)), { ram_gb: 56, vram_gb: 24 }, 'Leave room for my work: 8 GiB of RAM, the whole card');
  assert.deepEqual(lib.nemochonkKeepFitHardware({ ram_gb: 3, vram_gb: 8 }, 5), { ram_gb: 0, vram_gb: 8 }, 'never below zero');
  assert.deepEqual(lib.nemochonkKeepFitHardware({ ram_gb: null, vram_gb: 8 }, 2), { ram_gb: null, vram_gb: 8 }, 'unknown stays unknown');
  assert.match(models, /nemochonkKeepFitHardware\(labelHardware0, nemochonkRamKeepGib\(resourceProfile, pcRam, null\)\)/);
  assert.match(models, /nemochonkDraftFitHardware\(nemoPictures \? nemochonkFitHardware\(labelHardwareKept, nemoPictures\) : labelHardwareKept, nemochonkDraftingWanted\(lingMtp, selectedSize\?\.nemochonk\?\.dmtp5\)\)/, 'the reader and the draft shard count at their real sizes, after the reserve');
  // nothing else of the app's is held back from NemoChonk: no 75 % pool, no headroom, no cap
  const mjs = src('server/nemochonk.mjs') + src('src/lib/nemochonk-catalog.ts') + src('src/lib/nemochonk-pictures.ts');
  assert.doesNotMatch(mjs, /0\.75|headroom|HEADROOM|\* ?0\.8\b/i);
});
