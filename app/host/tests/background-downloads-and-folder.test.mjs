import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import { createCatalogDownloadQueue } from '../server/catalog-download-queue.mjs';

test('G-18 (#10905): reviewDownload accepts custom data_dir, wraps non-Strata folder, and exposes knownFolders', async () => {
  const f = nativeFixture({ statfsImpl: () => ({ bsize: 1e9, bavail: 200, blocks: 500 }) });
  try {
    f.catalog.families[0].sizes.push({ id: 'q2_0', model: 'Q2_0', on_this_pc: 'fits', download_gb: 22.5 });
    await f.control.refresh(true);
    const known = f.control.state().knownFolders;
    assert.ok(Array.isArray(known) && known.length >= 1, 'knownFolders lists default models folder');
    assert.equal(known[0].current, true);
    assert.equal(known[0].freeBytes, 200e9);

    const driveFolder = join(f.repo, 'DriveD-Models');
    mkdirSync(driveFolder);
    const expectedTarget = join(driveFolder, 'Strata');

    const planned = await f.control.plan({
      family: 'qwen',
      model: 'Q2_0',
      vision: 'yes',
      context: 32768,
      reviewDownload: true,
      data_dir: driveFolder,
    });
    assert.equal(planned.review.directory, expectedTarget);
    assert.equal(existsSync(expectedTarget), false, 'planning must not create target folder');

    const started = await f.control.operation('install', {
      family: 'qwen',
      model: 'Q2_0',
      vision: 'yes',
      context: 32768,
      catalogId: 'q2_0',
      reviewDownload: true,
      reviewKey: planned.review.key,
      data_dir: driveFolder,
      loadAfter: false,
      confirmedUnloads: [],
      confirmedUnloadIds: [],
    });
    const done = await finishJob(f.control, started.id);
    assert.equal(done.state, 'done', done.error);
    const installCall = f.rpcCalls.find(c => c.name === 'strata_install' && c.arguments.confirm);
    assert.ok(installCall);
    assert.equal(installCall.arguments.data_dir, expectedTarget);
  } finally {
    await f.cleanup();
  }
});

test('G-17 (#8338): background catalog download queue never unloads running model, serializes queue, and blocks duplicates', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-catdl-'));
  try {
    let jobSeq = 0;
    const jobs = [];
    const startedCalls = [];
    const unloaded = [];
    const runningInstances = [{ id: 'inst-1', model: 'qwen-small', status: 'ready', phase: 'generating' }];
    const fakeNative = {
      state: () => ({ available: true, instances: runningInstances, jobs }),
      operation: async (kind, args) => {
        startedCalls.push({ kind, args });
        const job = { id: `job-${++jobSeq}`, kind, state: 'running', model: args.model, family: args.family, result: { install: { running: true, download: { done_gb: 1, total_gb: 4, percent: 25, file: 'shard-1.gguf' } } } };
        jobs.push(job);
        return job;
      },
      cancel: async (jobId) => {
        const j = jobs.find(x => x.id === jobId);
        if (j) j.state = 'cancelled';
      },
      unload: async (id) => { unloaded.push(id); },
    };

    const queue = createCatalogDownloadQueue({ directory: dir, native: fakeNative });
    const first = queue.enqueue({
      title: 'Qwen4 · Compact',
      catalogId: 'qwen4-compact',
      family: 'qwen4-35b-a3b',
      model: 'Compact',
      folder: 'D:\\Strata',
      totalBytes: 4e9,
      args: { family: 'qwen4-35b-a3b', model: 'Compact', catalogId: 'qwen4-compact', loadAfter: true },
    });
    assert.equal(first.state, 'queued');
    assert.equal(queue.hasActiveFor('qwen4-compact'), true);

    // Duplicate enqueue for the same model must be refused (409).
    assert.throws(() => queue.enqueue({
      title: 'Qwen4 · Compact',
      catalogId: 'qwen4-compact',
      family: 'qwen4-35b-a3b',
      model: 'Compact',
      args: { family: 'qwen4-35b-a3b', model: 'Compact', catalogId: 'qwen4-compact' },
    }), err => err.status === 409);

    // Wait one microtask for pump() to start the first download.
    await new Promise(r => setTimeout(r, 20));
    assert.equal(startedCalls.length, 1);
    assert.equal(startedCalls[0].args.loadAfter, false, 'background queue forces loadAfter: false');
    assert.equal(startedCalls[0].args.backgroundQueue, true);
    assert.equal(unloaded.length, 0, 'running model must NEVER be unloaded');
    assert.equal(runningInstances.length, 1);

    // Enqueue a second model while the first is downloading.
    const second = queue.enqueue({
      title: 'Muse Glimmer · Q4',
      catalogId: 'glimmer-q4',
      family: 'glimmer',
      model: 'Q4',
      folder: 'E:\\Strata',
      totalBytes: 8e9,
      args: { family: 'glimmer', model: 'Q4', catalogId: 'glimmer-q4', data_dir: 'E:\\Strata' },
    });
    await new Promise(r => setTimeout(r, 20));
    assert.equal(startedCalls.length, 1, 'second model waits sequentially while first is running');
    assert.equal(queue.list().find(i => i.id === second.id)?.state, 'queued');

    // Sync progress and finish first job -> second starts automatically!
    queue.syncFromNative();
    assert.equal(queue.list().find(i => i.id === first.id)?.percent, 25);
    jobs[0].state = 'done';
    queue.syncFromNative();
    await new Promise(r => setTimeout(r, 20));
    assert.equal(queue.list().find(i => i.id === first.id)?.state, 'done');
    assert.equal(startedCalls.length, 2, 'second queued model automatically starts when first completes');
    assert.equal(startedCalls[1].args.model, 'Q4');
    assert.equal(startedCalls[1].args.data_dir, 'E:\\Strata');
    assert.equal(unloaded.length, 0, 'running model stayed untouched across both downloads');

    // Pause and resume second item.
    await queue.pause(second.id);
    assert.equal(queue.list().find(i => i.id === second.id)?.state, 'paused');
    await queue.resume(second.id);
    await new Promise(r => setTimeout(r, 20));
    assert.equal(startedCalls.length, 3);
    assert.equal(queue.list().find(i => i.id === second.id)?.state, 'running');

    // Cancel clears active state cleanly.
    await queue.cancel(second.id);
    assert.equal(queue.list().find(i => i.id === second.id)?.state, 'cancelled');
    assert.equal(queue.hasActiveFor('glimmer-q4'), false);
    queue.close();
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
