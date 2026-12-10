// 0.2.26 owner rule: the RAM the system keeps while a Qwen4 model runs: 2 GiB for "Full performance", 20 % of the physical RAM for "Leave room for my work", the person's own reserve over both.
// The numbers are pinned to terminal/strata_control/qwen4_family.py (qwen4_ram_reserve_mib), the flag goes to strata-q4-lite only and only when the engine takes it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  QWEN4_RAM_RESERVE_FLAG, QWEN4_RAM_RESERVE_SYSTEM_MIB, QWEN4_RAM_RESERVE_WORK_FRACTION, QWEN4_RAM_RESERVE_READY, QWEN4_RAM_RESERVE_WORK_HINT, QWEN4_RAM_RESERVE_PERFORMANCE_HINT,
  qwen4RamReserveMib, qwen4RamReserveArgs, qwen4RamReserveHint,
} from '../server/qwen4.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.mjs': 'js' } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-qwen4-ram-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');
const py = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'qwen4_family.py'), 'utf8');
const LANGS = ['en', 'de', 'fr', 'es', 'ru', 'pt', 'zh', 'ja', 'ko', 'he', 'sv'];

const strata = { exe: 'component:strata-q4-lite/strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-compact', args: ['--model', '/m/Qwen4-35B-A3B-Compact.strata', '--ple-gguf', '/m/P.gguf', '--max-ctx', '8192'] };
const gguf = { exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', args: ['--native', '/m/trunk40.gguf', '--ple-gguf', '/m/s2.gguf'] };
const mac = { ...strata, backend: 'metal', exe: 'component:strata-q4-lite' };
const ready = Object.freeze({ strata: true });

test('the numbers: 2 GiB for Full performance, 20 % of the physical RAM for Leave room for my work, the person\'s own reserve over both', () => {
  assert.equal(qwen4RamReserveMib('performance', 64), 2048);
  assert.equal(qwen4RamReserveMib('performance', 8), 2048);
  assert.equal(qwen4RamReserveMib('work', 64), 13107);          // 64 GiB x 0.20 = 12.8 GiB
  assert.equal(qwen4RamReserveMib('work', 16), 3277);
  assert.equal(qwen4RamReserveMib(undefined, 32), 6554);         // no profile: the app's default is Leave room for my work
  assert.equal(qwen4RamReserveMib('weird', 32), 6554);
  assert.equal(qwen4RamReserveMib('work', 64, 10), 10240, 'the person\'s reserve (GiB) replaces the 20 %');
  assert.equal(qwen4RamReserveMib('performance', 64, 6), 6144, 'and the 2 GiB');
  assert.equal(qwen4RamReserveMib('work', 64, null), 13107);
  assert.equal(qwen4RamReserveMib('work', 64, 0), 13107, 'zero is not a reserve: the rule decides');
  assert.equal(qwen4RamReserveMib('work', undefined), 0, 'RAM unknown: nothing to compute');
});

test('the host mirror is the Python table (qwen4_family.py)', () => {
  assert.ok(py.includes(`RAM_RESERVE_SYSTEM_MIB = ${QWEN4_RAM_RESERVE_SYSTEM_MIB}`));
  assert.ok(py.includes(`RAM_RESERVE_WORK_FRACTION = ${QWEN4_RAM_RESERVE_WORK_FRACTION.toFixed(2)}`));
  assert.ok(py.includes(`RAM_RESERVE_FLAG = {"strata": "${QWEN4_RAM_RESERVE_FLAG}", "gguf": None}`));
  assert.ok(py.includes(`RAM_RESERVE_WORK_HINT = "${QWEN4_RAM_RESERVE_WORK_HINT}"`));
  assert.ok(py.includes(`RAM_RESERVE_PERFORMANCE_HINT = "${QWEN4_RAM_RESERVE_PERFORMANCE_HINT}"`));
  assert.ok(py.includes(`STRATA_BUILD_FLAG_READY["ram_reserve"] = ${QWEN4_RAM_RESERVE_READY.strata ? 'True' : 'False'}`), 'the readiness says the same in Python and here');
  const screens = src('src/lib/qwen4.ts');
  assert.ok(screens.includes(`'${QWEN4_RAM_RESERVE_WORK_HINT}'`) && screens.includes(`'${QWEN4_RAM_RESERVE_PERFORMANCE_HINT}'`), 'the screens say the same words');
});

test('a package without the flag (not ready): nothing is added to any start; OFF for the released engines (0.1.74 exits 2 on the flag); the Control turns it on by the installed engine version', () => {
  assert.equal(QWEN4_RAM_RESERVE_READY.strata, false);
  for (const cfg of [strata, gguf, mac]) assert.deepEqual(qwen4RamReserveArgs(cfg, 'performance', 64, null, { strata: false }), cfg.args, cfg.model_name);
  assert.deepEqual(qwen4RamReserveArgs(strata, 'performance', 64, null), strata.args, 'the released engines: nothing added');
  assert.deepEqual(qwen4RamReserveArgs(strata, 'work', 64, null), strata.args, 'the released engines: nothing added');
});

test('ready: strata-q4-lite (the .strata builds on cuda / hip) gets --ram-reserve-mib, the qwen4exp strata (GGUF build, a Mac tier) gets nothing', () => {
  assert.deepEqual(qwen4RamReserveArgs(strata, 'performance', 64, null, ready), [...strata.args, '--ram-reserve-mib', '2048']);
  assert.deepEqual(qwen4RamReserveArgs(strata, 'work', 64, null, ready), [...strata.args, '--ram-reserve-mib', '13107']);
  assert.deepEqual(qwen4RamReserveArgs({ ...strata, backend: 'hip' }, 'work', 16, null, ready), [...strata.args, '--ram-reserve-mib', '3277']);
  assert.deepEqual(qwen4RamReserveArgs(strata, 'work', 64, 10, ready), [...strata.args, '--ram-reserve-mib', '10240'], 'the person\'s own reserve wins');
  assert.deepEqual(qwen4RamReserveArgs(gguf, 'work', 64, null, ready), gguf.args, 'the qwen4exp engine has no such flag');
  assert.deepEqual(qwen4RamReserveArgs(mac, 'work', 64, null, ready), mac.args, 'a Mac tier runs the qwen4exp strata');
  assert.deepEqual(qwen4RamReserveArgs(strata, 'work', undefined, null, ready), strata.args, 'RAM unknown: nothing');
});

test('a saved flag is replaced, never doubled', () => {
  const had = { ...strata, args: [...strata.args, '--ram-reserve-mib', '999', '--kv', 'int8'] };
  const out = qwen4RamReserveArgs(had, 'performance', 64, null, ready);
  assert.equal(out.filter(a => a === '--ram-reserve-mib').length, 1);
  assert.equal(out[out.indexOf('--ram-reserve-mib') + 1], '2048');
  assert.ok(out.includes('--kv') && out.includes('int8'));
});

test('the words under the two buttons: Qwen4 and NemoChonk; every other family keeps its own', async () => {
  assert.equal(qwen4RamReserveHint('work'), 'Keeps 20% of memory free for other programs.');
  assert.equal(qwen4RamReserveHint('performance'), 'Keeps 2 GB of memory free for the system.');
  assert.equal(qwen4RamReserveHint(undefined), 'Keeps 20% of memory free for other programs.');
  const screens = await bundle('./src/lib/qwen4');
  assert.equal(screens.qwen4RamReserveHint('performance'), 'Keeps 2 GB of memory free for the system.');
  const tsx = src('src/components/NativeModels.tsx');
  assert.ok(tsx.includes('isQ4Selected || isNemoSelected ? qwen4RamReserveHint("work") : "Keeps 5-8 GB of memory free for other programs."'), 'the old words stay for the others');
  assert.ok(tsx.includes('isQ4Selected || isNemoSelected ? qwen4RamReserveHint("performance") : "Give Strata priority"'));
  assert.ok(src('server/native-control.mjs').includes('qwen4RamReserveArgs(launch,args.resourceProfile,snapshot.hardware?.ram_gb,ramReserve().gib)'), 'applied at Load, with the person\'s reserve');
});

test('both sentences are translated in all supported languages', () => {
  for (const lang of LANGS) {
    const c = JSON.parse(readFileSync(join(root, 'src', 'locales', `gtui-${lang}.json`), 'utf8'));
    assert.ok(typeof c.q438 === 'string' && c.q438.length > 8 && /20/.test(c.q438), `${lang} q438`);
    assert.ok(typeof c.q439 === 'string' && c.q439.length > 8 && /2/.test(c.q439), `${lang} q439`);
    if (lang === 'en') { assert.equal(c.q438, QWEN4_RAM_RESERVE_WORK_HINT); assert.equal(c.q439, QWEN4_RAM_RESERVE_PERFORMANCE_HINT); }
    else { assert.notEqual(c.q438, QWEN4_RAM_RESERVE_WORK_HINT, `${lang} q438 is translated`); assert.notEqual(c.q439, QWEN4_RAM_RESERVE_PERFORMANCE_HINT, `${lang} q439 is translated`); }
  }
});
