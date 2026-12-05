// 0.2.28: the Computer use choice does something for Qwen4 and Ling.  Leave room for my work = a video-memory reserve and a RAM reserve (Ling: budgets) passed to the engine; Full performance = today's defaults.
// The numbers are pinned to terminal/strata_control/qwen4_family.py; the flags are the engines' own (strata-q4-lite --vram-reserve / --ram-reserve-mib, the qwen4exp strata --vram-reserve-mib, strata-ling32 --vram-budget-gib / --ram-budget-gib).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { QWEN4_VRAM_RESERVE_WORK_MIB, QWEN4_VRAM_RESERVE_FLAGS, qwen4VramReserveMib, qwen4VramReserveArgs, qwen4RamReserveArgs } from '../server/qwen4.mjs';
import { LING32_VRAM_RESERVE_WORK_GIB, LING32_RAM_BUDGET_WORK_FRACTION, LING32_BUDGET_FLAGS, ling32ReserveArgs } from '../server/ling32.mjs';

const root = join(import.meta.dirname, '..');
const read = path => readFileSync(join(root, path), 'utf8');
const py = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');

const strata = { arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-compact', backend: 'cuda', args: ['--model', '/m/Qwen4-35B-A3B-Compact.strata', '--ple-gguf', '/m/ple.gguf', '--max-ctx', '32768'] };
const gguf = { arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', backend: 'cuda', args: ['--native', '/m/trunk40.gguf', '--ple-gguf', '/m/shard2.gguf', '--expert-cache', 'auto', '--vram-reserve-mib', '512', '--max-context', '32768'] };
const mac = { ...strata, backend: 'metal' };
const ling = { arch: 'ling32', model_name: 'ling-3.2-air-sq-96', backend: 'cuda', args: ['--model', '/m/Ling.strata', '--ctx', '32768', '--tier', 'auto'] };
const hw = { ram_gb: 64, gpus: [{ index: 0, vram_gb: 24 }, { index: 1, vram_gb: 12 }] };
const value = (args, flag) => args[args.indexOf(flag) + 1];

test('the Qwen4 video-memory reserve: 2048 MiB for Leave room for my work, nothing for Full performance, the person\'s own number over both; pinned to the Python', () => {
  assert.equal(QWEN4_VRAM_RESERVE_WORK_MIB, Number(/^VRAM_RESERVE_WORK_MIB = (\d+)/m.exec(py)[1]));
  assert.equal(QWEN4_VRAM_RESERVE_WORK_MIB, 2048);
  assert.equal(qwen4VramReserveMib('work'), 2048);
  assert.equal(qwen4VramReserveMib('performance'), 0);
  assert.equal(qwen4VramReserveMib('performance', 3000), 3000, 'the settings field "GPU memory for other apps" wins on both profiles');
  assert.equal(qwen4VramReserveMib('work', 1024), 1024);
  assert.equal(qwen4VramReserveMib(undefined), 0);
});

test('Qwen4 .strata build on cuda / hip: Work adds --vram-reserve, Full performance adds nothing, a Mac and an unknown build get nothing', () => {
  const work = qwen4VramReserveArgs(strata, 'work');
  assert.equal(value(work, QWEN4_VRAM_RESERVE_FLAGS.strata), '2048');
  assert.deepEqual(work.slice(0, strata.args.length), strata.args, 'the rest of the start is untouched');
  assert.deepEqual(qwen4VramReserveArgs(strata, 'performance'), strata.args, 'today\'s defaults');
  assert.deepEqual(qwen4VramReserveArgs(mac, 'work'), mac.args, 'a Mac has no such flag');
  assert.deepEqual(qwen4VramReserveArgs({ ...strata, backend: 'hip' }, 'work').slice(-2), ['--vram-reserve', '2048']);
  const mine = { ...strata, args: [...strata.args, '--vram-reserve', '4096'] };
  assert.equal(value(qwen4VramReserveArgs(mine, 'work'), '--vram-reserve'), '4096', 'a larger reserve already in the start stays');
  assert.equal(qwen4VramReserveArgs(mine, 'work').filter(a => a === '--vram-reserve').length, 1);
  assert.equal(value(qwen4VramReserveArgs({ ...strata, args: [...strata.args, '--vram-reserve', '640'] }, 'work'), '--vram-reserve'), '2048', 'a smaller one is raised');
  assert.equal(value(qwen4VramReserveArgs(mine, 'work', 1536), '--vram-reserve'), '1536', 'the person\'s own number replaces what is there');
});

test('Qwen4 UD GGUF builds (the qwen4exp strata): Work raises its --vram-reserve-mib, Full performance leaves it', () => {
  const work = qwen4VramReserveArgs(gguf, 'work');
  assert.equal(value(work, QWEN4_VRAM_RESERVE_FLAGS.gguf), '2048');
  assert.equal(work.filter(a => a === '--vram-reserve-mib').length, 1);
  assert.deepEqual(qwen4VramReserveArgs(gguf, 'performance'), gguf.args);
  assert.deepEqual(qwen4VramReserveArgs({ ...gguf, backend: 'metal' }, 'work'), gguf.args);
});

test('Qwen4 Work passes both halves of the reserve: the RAM flag (20 % of the RAM) and the video-memory flag', () => {
  const both = qwen4VramReserveArgs({ ...strata, args: qwen4RamReserveArgs(strata, 'work', 32, null, { strata: true }) }, 'work');
  assert.equal(value(both, '--ram-reserve-mib'), '6554');
  assert.equal(value(both, '--vram-reserve'), '2048');
  const full = qwen4VramReserveArgs({ ...strata, args: qwen4RamReserveArgs(strata, 'performance', 32, null, { strata: true }) }, 'performance');
  assert.equal(value(full, '--ram-reserve-mib'), '2048', 'Full performance: the engine\'s own 2 GiB');
  assert.ok(!full.includes('--vram-reserve'));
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
  assert.match(control, /if\(isQwen4\(launch\)&&Array\.isArray\(launch\.args\)\)launch\.args=qwen4VramReserveArgs\(launch,args\.resourceProfile,launch\.vram_reserve_mib\);/);
  assert.match(control, /if\(isLing32\(launch\)&&Array\.isArray\(launch\.args\)\)launch\.args=ling32ReserveArgs\(launch,args\.resourceProfile,snapshot\.hardware\);/);
  assert.match(control, /qwen4RamReserveArgs\(launch,args\.resourceProfile/);
});

test('every flag is one the engine takes: strata-q4-lite\'s serve table lists --vram-reserve and --ram-reserve-mib, Ling\'s planner the two budgets', () => {
  assert.match(py, /"--vram-reserve": 1/);
  assert.match(py, /STRATA_SERVE_FLAGS\["--ram-reserve-mib"\] = 1/);
  const ling32 = readFileSync(join(root, '..', '..', 'engine', 'src', 'ling32', 'ling32_main.cpp'), 'utf8');
  assert.ok(ling32.includes('a == "--vram-budget-gib"') && ling32.includes('a == "--ram-budget-gib"'));
});
