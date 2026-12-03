import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  INKLING_ARCH,
  discoverInklingScratchCandidates,
  inklingExpertCacheDir,
  resolveInklingExpertCacheDir,
} from '../server/inkling.mjs';
import { USER_KEY, capture as captureUserArgs, merge as mergeUserArgs } from '../server/native-user-args.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const GIB = 1024 * 1024 * 1024;

test('inkling scratch resolver honors config.env.STRATA_INK_SCRATCH_DIRS when process.env omits it', () => {
  const prev = process.env.STRATA_INK_SCRATCH_DIRS;
  delete process.env.STRATA_INK_SCRATCH_DIRS;
  try {
    const config = {
      arch: INKLING_ARCH,
      args: ['--expert-cache-dir', 'X:\\unusable'],
      env: { STRATA_INK_SCRATCH_DIRS: 'Y:\\model-preferred' },
    };
    const freeByRoot = new Map([
      ['X:\\unusable', 0],
      ['Y:\\model-preferred', 100 * GIB],
    ]);
    const deps = {
      platform: 'win32',
      driveLetters: [],
      exists: p => freeByRoot.has(p),
      statfs: p => ({ bsize: 4096, bavail: Math.floor((freeByRoot.get(p) ?? 0) / 4096) }),
      mkdir: () => {},
      canWrite: () => true,
    };

    const candidates = discoverInklingScratchCandidates(config, deps);
    assert.deepEqual(candidates, ['Y:\\model-preferred']);

    const resolved = resolveInklingExpertCacheDir(config.args, config, 'inkling-2-mini-sq-15', deps);
    assert.equal(resolved.redirectedFrom, 'X:\\unusable');
    assert.equal(resolved.redirectedTo, 'Y:\\model-preferred');
    assert.equal(inklingExpertCacheDir(resolved.args), 'Y:\\model-preferred');
  } finally {
    if (prev !== undefined) process.env.STRATA_INK_SCRATCH_DIRS = prev;
  }
});

test('native-control forwards config.env STRATA_INK_SCRATCH_DIRS and keeps redirected dir across user_args merge', async () => {
  const prev = process.env.STRATA_INK_SCRATCH_DIRS;
  delete process.env.STRATA_INK_SCRATCH_DIRS;
  let seenEnv = null;
  const f = nativeFixture({
    resolveInklingScratch: (args, config, model, deps) => {
      seenEnv = deps?.env ?? null;
      return resolveInklingExpertCacheDir(args, config, model, {
        ...deps,
        platform: 'win32',
        driveLetters: [],
        exists: p => p === 'X:\\unusable' || p === 'Y:\\model-preferred',
        statfs: p => ({ bsize: 4096, bavail: p === 'Y:\\model-preferred' ? Math.floor((100 * GIB) / 4096) : 0 }),
        mkdir: () => {},
        canWrite: () => true,
      });
    },
  });
  try {
    const modelId = 'inkling-2-mini-sq-15';
    const cfgPath = join(f.repo, `strata-${modelId}.json`);
    writeFileSync(
      cfgPath,
      JSON.stringify({
        arch: INKLING_ARCH,
        exe: 'component:strata-inkling',
        backend: 'cuda',
        args: ['--expert-cache-dir', 'X:\\unusable', '--max-context', '32768'],
        args_written: ['--max-context', '32768'],
        [USER_KEY]: ['--expert-cache-dir', 'X:\\unusable'],
        env: { STRATA_INK_SCRATCH_DIRS: 'Y:\\model-preferred' },
      }),
    );
    f.installed.models.push({
      model: modelId,
      config: `strata-${modelId}.json`,
      ready: true,
    });
    await f.control.refresh(true);
    const job = f.control.operation('load', { model: modelId });
    const done = await finishJob(f.control, job.id);
    assert.equal(done.state, 'done', done.error);
    assert.equal(seenEnv?.STRATA_INK_SCRATCH_DIRS, 'Y:\\model-preferred');

    const instDir = join(f.directory, 'native-instances');
    const files = readdirSync(instDir).filter(n => n.endsWith('.json'));
    assert.equal(files.length, 1);
    const runtimeCfg = JSON.parse(readFileSync(join(instDir, files[0]), 'utf8'));
    assert.equal(inklingExpertCacheDir(runtimeCfg.args), 'Y:\\model-preferred');
    assert.equal(inklingExpertCacheDir(runtimeCfg[USER_KEY]), 'Y:\\model-preferred');

    // Simulate downstream Python inkling_kind.engine_args() re-merging user_args over args.
    const downstreamMerged = mergeUserArgs(runtimeCfg.args, captureUserArgs(runtimeCfg));
    assert.equal(inklingExpertCacheDir(downstreamMerged), 'Y:\\model-preferred');
  } finally {
    if (prev !== undefined) process.env.STRATA_INK_SCRATCH_DIRS = prev;
    await f.cleanup();
  }
});
