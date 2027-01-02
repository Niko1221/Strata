// "why cant loop be turned off????" (owner, 0.2.28): Loop Off in the app still started the engine with --loop-adapter ... --loop-passes 2.
// The host half of the fix (the Control half is setup's `qwen4_off_cleaner` and serve/qwen4_kind: terminal/tools/test_qwen4_off_stale.py):
// Off is written Off in every spelling, in "args", in "user_args" and in the key, and a Load/start with a stale flag and no key writes it Off again.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { qwen4WithLoop, qwen4WithoutStaleLoop, qwen4HasLoopFlags, qwen4LoopChoice, withoutQwen4Loop, QWEN4_LOOP_KEY, QWEN4_LOOP_DIRECT_KEY } from '../server/qwen4.mjs';
import { capture } from '../server/native-user-args.mjs';

const root = join(import.meta.dirname, '..');
const LOOP = 'C:/m/Qwen4-35B-A3B-Loop.safetensors';
const ALL = ['--loop-adapter', '--loop-passes', '--loop-coda', '--loop-direct-t1', '--loop', '--loop-file'];
const strata = (extra = {}) => ({ exe: 'component:strata-q4-lite/strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-balanced', backend: 'cuda', port: 8080,
  args: ['--model', 'C:/m/Qwen4-35B-A3B-Balanced.strata', '--ple-gguf', 'C:/m/ple.gguf', '--max-ctx', '32768'], ...extra });
const gguf = (extra = {}) => ({ exe: 'component:strata-q4-lite', arch: 'qwen4exp_q4_lite', model_name: 'qwen4-35b-a3b-ud-q4_k_xl', backend: 'cuda', port: 8080,
  args: ['--native', 'C:/m/trunk40.gguf', '--ple-gguf', 'C:/m/shard2.gguf', '--max-context', '32768'], ...extra });
const builds = { strata, gguf };
const noLoop = c => {
  for (const list of [c.args, c.user_args, c.args_written]) for (const f of ALL) assert.ok(!(list ?? []).includes(f), `${f} must not be in ${JSON.stringify(list)}`);
  assert.equal(c[QWEN4_LOOP_KEY], undefined);
  assert.equal(c[QWEN4_LOOP_DIRECT_KEY], undefined);
  assert.equal(qwen4LoopChoice(c), 'off');
  assert.ok(!JSON.stringify(c).includes('Loop.safetensors'), 'no Loop file anywhere in the config');
};

test('On then Off writes none of the flags, in any spelling, in args, user_args or the key (both builds)', () => {
  for (const [name, make] of Object.entries(builds)) {
    const start = make({ args_written: make().args });
    const on = qwen4WithLoop(start, 'on', LOOP);
    assert.equal(qwen4LoopChoice(on), 'on', name);
    assert.ok(qwen4HasLoopFlags(on), name);
    noLoop(qwen4WithLoop(on, 'off', null));
    noLoop(qwen4WithLoop(qwen4WithLoop(qwen4WithLoop(on, 'off', null), 'on', LOOP), 'off', null));      // Off -> On -> Off, and again after a restart (the same file read again)
  }
});

test('the engine spelling (--loop N --loop-file F) and the server flag in args and user_args go with Off', () => {
  for (const [name, make] of Object.entries(builds)) {
    const flags = ['--loop', '2', '--loop-file', LOOP];
    const cfg = make({ args: [...make().args, ...flags, '--loop-direct-t1'], user_args: [...flags, '--loop-direct-t1'], args_written: make().args, [QWEN4_LOOP_KEY]: LOOP, [QWEN4_LOOP_DIRECT_KEY]: true });
    noLoop(qwen4WithLoop(cfg, 'off', null));
    const everything = make({ args: [...make().args, '--loop-adapter', LOOP, '--loop-passes', '2', '--loop-coda', 'universal', ...flags], user_args: ['--loop-adapter', LOOP, '--loop-passes', '2', '--loop-coda', 'universal', ...flags] });
    noLoop(qwen4WithLoop(everything, 'off', null));
    assert.deepEqual(withoutQwen4Loop(everything.args), make().args, name);
  }
});

test('other options of the person survive an Off', () => {
  const cfg = strata({ args: [...strata().args, '--loop-adapter', LOOP, '--loop-passes', '2', '--vram-reserve', '2048'], user_args: ['--vram-reserve', '2048', '--loop-adapter', LOOP, '--loop-passes', '2'] });
  const off = qwen4WithLoop(cfg, 'off', null);
  assert.deepEqual(off.user_args, ['--vram-reserve', '2048']);
  assert.ok(off.args.includes('--vram-reserve'));
  assert.deepEqual(capture(off), ['--vram-reserve', '2048']);
});

test('a stale flag with no key (Loop shows Off) is written Off again: the Load and the start do it', () => {
  for (const [name, make] of Object.entries(builds)) {
    for (const flags of [['--loop-adapter', LOOP, '--loop-passes', '2'], ['--loop', '2', '--loop-file', LOOP], ['--loop-direct-t1']]) {
      for (const where of ['args', 'user_args', 'both']) {
        const cfg = make({ ...(where !== 'user_args' ? { args: [...make().args, ...flags] } : {}), ...(where !== 'args' ? { user_args: flags } : {}) });
        assert.equal(qwen4LoopChoice(cfg), 'off', 'the UI shows Off');
        assert.ok(qwen4HasLoopFlags(cfg), `${name} ${where} ${flags[0]}`);
        const clean = qwen4WithoutStaleLoop(cfg);
        assert.notEqual(clean, cfg);
        noLoop(clean);
      }
    }
  }
});

test('Loop On, or Off with nothing stale, is returned untouched (the same object)', () => {
  const on = qwen4WithLoop(strata(), 'on', LOOP);
  assert.equal(qwen4WithoutStaleLoop(on), on);
  const off = strata();
  assert.equal(qwen4WithoutStaleLoop(off), off);
});

// the same pass: after a failed load the sidebar still showed the model as loaded ("UD-Q4_K_XL · GPU 1", status error): the failed instance stayed in the list until the next load
// (the run itself is in packaged-control.test.mjs, "an engine that stops while loading"). The model it replaced is started again only after that.
test('a load that fails drops its failed instance at once, so the model is not shown as loaded', () => {
  const src = readFileSync(join(root, 'server/native-control.mjs'), 'utf8');
  assert.match(src, /\(kind==='load'\|\|kind==='prepare-load'\)\?loadEngine\(job,args\)\.catch\(async error=>\{await dropFailedInstances\(\)\.catch\(\(\)=>\{\}\);await bringBack\(job\);emit\(\);throw error;\}\)/);
  assert.match(src, /async function dropFailedInstances\(\)\{for\(const \[id,instance\] of \[\.\.\.instances\]\)\{if\(instance\.status!=='error'\)continue;/);
});

test('the Load and the start clean a stale Loop out of the file and the launch copy', () => {
  const src = readFileSync(join(root, 'server/native-control.mjs'), 'utf8');
  assert.match(src, /import \{[^}]*qwen4WithoutStaleLoop[^}]*\} from '\.\/qwen4\.mjs'/);
  const uses = src.match(/qwen4WithoutStaleLoop\(/g) ?? [];
  assert.equal(uses.length, 2, 'once for the saved file in the Load, once for the launch copy in buildConfig');
  assert.match(src, /const clean=qwen4WithoutStaleLoop\(config\);if\(clean!==config\)\{try\{writeConfigExact\(configFile,clean\)/);
  assert.match(src, /const clean=qwen4WithoutStaleLoop\(cfg\);if\(clean!==cfg\)/);
});
