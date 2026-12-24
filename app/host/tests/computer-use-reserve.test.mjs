// The Computer use choice for Qwen4 and Ling. Owner rule (2026-12-17 06:40): for Qwen4, "Leave room for my work" is RAM only (the shared reserve STRATA_RAM_KEEP_GIB) and frees no video memory on any
// route; Full performance = today's defaults. Ling turns the choice into its engine's budgets. The numbers are pinned to terminal/strata_control/qwen4_family.py; every flag the app adds is checked against
// the engine's own argument table (engine/src/program/generate.cpp for every Qwen4 route since 0.2.34, engine/src/ling32/ling32_main.cpp for Ling).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { QWEN4_VRAM_RESERVE_WORK_MIB, QWEN4_VRAM_RESERVE_FLAG, QWEN4_STALE_VRAM_RESERVE_FLAG, qwen4VramReserveMib, qwen4VramReserveArgs, qwen4RamReserveArgs } from '../server/qwen4.mjs';
import { withRamReserve, ramKeepGib } from '../server/native-resources.mjs';
import { LING32_VRAM_RESERVE_WORK_GIB, LING32_RAM_BUDGET_WORK_FRACTION, LING32_BUDGET_FLAGS, ling32ReserveArgs } from '../server/ling32.mjs';

const root = join(import.meta.dirname, '..');
const read = path => readFileSync(join(root, path), 'utf8');
const py = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');
const engine = readFileSync(join(root, '..', '..', 'engine', 'src', 'program', 'generate.cpp'), 'utf8');

const strata = { arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-compact', backend: 'cuda', args: ['--model', '/m/Qwen4-35B-A3B-Compact.strata', '--ple-gguf', '/m/ple.gguf', '--max-ctx', '32768'] };
const moved = { arch: 'qwen4exp', model_name: 'qwen4-35b-a3b-compact', backend: 'cuda', args: ['--pack', '/d/packs/qwen4-35b-a3b-compact', '--native', '/m/qwen4-35b-a3b/main/compact/Qwen4-35B-A3B-Compact.gguf', '--kv-grow', '--spec', '2'] };
const gguf = { arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', backend: 'cuda', args: ['--native', '/m/trunk40.gguf', '--ple-gguf', '/m/shard2.gguf', '--expert-cache', 'auto', '--vram-reserve-mib', '512', '--max-context', '32768'] };
const mac = { ...strata, backend: 'metal' };
const ling = { arch: 'ling32', model_name: 'ling-3.2-air-sq-96', backend: 'cuda', args: ['--model', '/m/Ling.strata', '--ctx', '32768', '--tier', 'auto'] };
const hw = { ram_gb: 64, gpus: [{ index: 0, vram_gb: 24 }, { index: 1, vram_gb: 12 }] };
const value = (args, flag) => args[args.indexOf(flag) + 1];
const qwen4Routes = { strata, 'strata on hip': { ...strata, backend: 'hip' }, moved, 'moved on hip': { ...moved, backend: 'hip' }, gguf, mac };
/** The engine's own table of flags: every `a == "--x"` its argument parser compares. */
const engineFlags = new Set([...engine.matchAll(/\ba == "(--[a-z0-9-]+)"/g)].map(m => m[1]));

test('Qwen4 holds display-aware VRAM reserve for Leave room for my work and protects <= 16 GB HIP display GPUs (#10666, #10791); pinned to the Python', () => {
  assert.equal(QWEN4_VRAM_RESERVE_WORK_MIB, Number(/^VRAM_RESERVE_WORK_MIB = (\d+)/m.exec(py)[1]));
  assert.equal(QWEN4_VRAM_RESERVE_WORK_MIB, 1536);
  assert.equal(qwen4VramReserveMib('work'), 1536);
  assert.equal(qwen4VramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 16 }] }), 1536);
  assert.equal(qwen4VramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 24 }] }), 1024);
  assert.equal(qwen4VramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 16, drives_display: false }] }), 0, 'headless GPU needs no desktop reserve');
  assert.equal(qwen4VramReserveMib('work', null, { gpus: [{ index: 0, vram_gb: 64, uma: true }] }), 0, 'UMA/shared GPU uses RAM reserve only');
  assert.equal(qwen4VramReserveMib('performance'), 0);
  assert.equal(qwen4VramReserveMib(undefined), 0);
  assert.equal(qwen4VramReserveMib('performance', null, { gpus: [{ index: 0, vram_gb: 16 }] }, { backend: 'hip' }), 1536, '#10791: <= 16 GB HIP display GPU protects Wayland/WebKit');
  assert.equal(qwen4VramReserveMib('performance', 3000), 3000, 'the settings field "GPU memory for other apps" is passed on both choices');
  assert.equal(qwen4VramReserveMib('work', 1024), 1024);
});

test('Leave room for my work applies RAM reserve and display-aware --vram-reserve-mib to Qwen4; Full performance keeps setup defaults on CUDA/Mac', () => {
  for (const [route, cfg] of Object.entries(qwen4Routes)) {
    const launchPerf = withRamReserve(cfg, ramKeepGib(hw.ram_gb));
    launchPerf.args = qwen4RamReserveArgs(launchPerf, 'performance', hw.ram_gb, ramKeepGib(hw.ram_gb));
    launchPerf.args = qwen4VramReserveArgs(launchPerf, 'performance', null, hw);
    assert.deepEqual(launchPerf.args.filter(a => /vram/i.test(a)), cfg.args.filter(a => /vram/i.test(a)), `${route} / performance: no video-memory flag added on 24 GB card`);
    assert.equal(launchPerf.env.STRATA_RAM_KEEP_GIB, String(ramKeepGib(hw.ram_gb)));
    const launchWork = withRamReserve(cfg, ramKeepGib(hw.ram_gb));
    launchWork.args = qwen4RamReserveArgs(launchWork, 'work', hw.ram_gb, ramKeepGib(hw.ram_gb));
    launchWork.args = qwen4VramReserveArgs(launchWork, 'work', null, hw);
    if (cfg.backend === 'metal') {
      assert.deepEqual(launchWork.args, cfg.args, 'Metal gets no --vram-reserve-mib');
    } else {
      assert.equal(value(launchWork.args, '--vram-reserve-mib'), '1024', `${route} / work on 24 GB display GPU reserves 1024 MiB`);
    }
  }
  const rx9070 = { ram_gb: 96, gpus: [{ index: 0, vram_gb: 16 }] };
  assert.equal(value(qwen4VramReserveArgs(gguf, 'work', null, rx9070), '--vram-reserve-mib'), '1536', '#10666/#10791: work upgrades setup 512 MiB to 1536 MiB on 16 GB display GPU');
  assert.equal(value(qwen4VramReserveArgs({ ...gguf, backend: 'hip' }, 'performance', null, rx9070), '--vram-reserve-mib'), '1536', '#10791: RX 9070 HIP auto-fit upgrades 512 MiB to 1536 MiB');
});

test('strata-q4-lite\'s --vram-reserve is taken out of every Qwen4 launch; the person\'s own number goes in as --vram-reserve-mib', () => {
  for (const [route, cfg] of Object.entries(qwen4Routes)) {
    const stale = { ...cfg, args: [...cfg.args, QWEN4_STALE_VRAM_RESERVE_FLAG, '2048'] };
    assert.ok(!qwen4VramReserveArgs(stale, 'work').includes(QWEN4_STALE_VRAM_RESERVE_FLAG), route);
    assert.deepEqual(qwen4VramReserveArgs(stale, 'performance'), cfg.args, `${route}: the flag and its value go, nothing else`);
  }
  const own = qwen4VramReserveArgs({ ...moved, args: [...moved.args, '--vram-reserve', '640'] }, 'work', 1536);
  assert.deepEqual(own.slice(-2), [QWEN4_VRAM_RESERVE_FLAG, '1536']);
  assert.ok(!own.includes('--vram-reserve'));
  const replaced = qwen4VramReserveArgs(gguf, 'performance', 3000);
  assert.equal(value(replaced, '--vram-reserve-mib'), '3000', 'the person\'s number replaces the one setup wrote');
  assert.equal(replaced.filter(a => a === '--vram-reserve-mib').length, 1);
  assert.deepEqual(qwen4VramReserveArgs(mac, 'work', 1536), mac.args, 'a Mac\'s Metal engine gets none');
});

test('Ling: Work turns the reserve into the engine\'s budgets (the card less 2 GiB, 80 % of the RAM), Full performance passes nothing, a budget already there stays, a Mac has none', () => {
  assert.equal(LING32_VRAM_RESERVE_WORK_GIB, 2);
  assert.equal(LING32_RAM_BUDGET_WORK_FRACTION, 0.8);
  const work = ling32ReserveArgs(ling, 'work', hw);
  assert.equal(value(work, LING32_BUDGET_FLAGS.vram), '22', 'the largest card (24 GiB) less 2');
  assert.equal(value(work, LING32_BUDGET_FLAGS.ram), '51.2', '80 % of 64 GiB');
  assert.deepEqual(work.slice(0, ling.args.length), ling.args);
  assert.deepEqual(ling32ReserveArgs(ling, 'performance', hw), ling.args, 'today\'s defaults');
  assert.deepEqual(ling32ReserveArgs({ ...ling, backend: 'metal' }, 'work', hw), ling.args);
  const own = { ...ling, args: [...ling.args, '--vram-budget-gib', '18'] };
  assert.equal(value(ling32ReserveArgs(own, 'work', hw), '--vram-budget-gib'), '18', 'the person\'s own budget stays');
  assert.equal(ling32ReserveArgs(own, 'work', hw).filter(a => a === '--vram-budget-gib').length, 1);
  assert.deepEqual(ling32ReserveArgs(ling, 'work', { ram_gb: 4, gpus: [{ vram_gb: 5 }] }), ling.args, 'too little memory to hold anything back: nothing is passed');
  assert.deepEqual(ling32ReserveArgs(ling, 'work', {}), ling.args, 'no hardware report: nothing');
});

test('the Load applies them to the launch copy of the run config only', () => {
  const control = read('server/native-control.mjs');
  assert.match(control, /if\(isQwen4\(launch\)&&Array\.isArray\(launch\.args\)\)launch\.args=qwen4VramReserveArgs\(launch,args\.resourceProfile,launch\.vram_reserve_mib,snapshot\.hardware\);/);
  assert.match(control, /if\(isLing32\(launch\)&&Array\.isArray\(launch\.args\)\)launch\.args=ling32ReserveArgs\(launch,args\.resourceProfile,snapshot\.hardware\);/);
  assert.match(control, /qwen4RamReserveArgs\(launch,args\.resourceProfile/);
  assert.match(control, /const launch=withRamReserve\(cfg,ramReserve\(\)\.gib\);/);
});

test('every flag the app adds is one the engine\'s own argument table takes: the main strata for every Qwen4 route, Ling\'s planner for its budgets', () => {
  assert.ok(engineFlags.size > 50, 'the table was read');
  assert.ok(engineFlags.has(QWEN4_VRAM_RESERVE_FLAG), 'the main strata takes --vram-reserve-mib');
  assert.ok(engineFlags.has('--ram-keep-gib'), 'and --ram-keep-gib (the RAM reserve; the app sends it as STRATA_RAM_KEEP_GIB)');
  assert.match(engine, /STRATA_RAM_KEEP_GIB/);
  assert.ok(!engineFlags.has(QWEN4_STALE_VRAM_RESERVE_FLAG), 'strata-q4-lite\'s --vram-reserve is not a flag of the main strata: it must never reach it');
  assert.ok(!engineFlags.has('--ram-reserve-mib'), 'nor strata-q4-lite\'s --ram-reserve-mib');
  assert.match(py, /^STRATA_BUILD_FLAG_READY\["ram_reserve"\] = False$/m, 'so qwen4RamReserveArgs adds nothing (QWEN4_RAM_RESERVE_READY.strata is false)');
  for (const [route, cfg] of Object.entries(qwen4Routes)) {
    for (const profile of ['work', 'performance']) {
      for (const userMib of [null, 2048]) {
        const added = qwen4VramReserveArgs(cfg, profile, userMib).filter(a => a.startsWith('--') && !cfg.args.includes(a));
        for (const flag of added) assert.ok(engineFlags.has(flag), `${route} / ${profile} / ${userMib}: ${flag} is in the engine's table`);
      }
    }
  }
  const ling32 = readFileSync(join(root, '..', '..', 'engine', 'src', 'ling32', 'ling32_main.cpp'), 'utf8');
  assert.ok(ling32.includes('a == "--vram-budget-gib"') && ling32.includes('a == "--ram-budget-gib"'));
});
