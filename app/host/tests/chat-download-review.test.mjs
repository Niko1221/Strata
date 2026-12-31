import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

test('Chat reviews one folder without moving the library and refuses stale consent before installation', async () => {
    const f = nativeFixture({ statfsImpl: () => ({ bsize: 1e9, bavail: 100, blocks: 250 }) });
    try {
        f.catalog.families[0].sizes.push({ id: 'q2_0', model: 'Q2_0', on_this_pc: 'fits', download_gb: 66.4 });
        await f.control.refresh(true);
        const first = f.control.state().downloadDirectory;
        const folder = join(f.repo, 'New SSD');
        const target = join(folder, 'Strata');
        mkdirSync(folder);
        const args = { family: 'qwen', model: 'Q2_0', vision: 'yes', context: 32768, chatDownload: true, data_dir: folder };
        const operations = () => f.rpcCalls.filter(c => c.name === 'strata_install' && c.arguments.confirm);
        const { review } = await f.control.plan(args);
        assert.equal(review.directory, target);
        assert.equal(typeof review.freeBytes, 'number');
        assert.equal(existsSync(target), false, 'opening review must leave the drive untouched');
        assert.equal(f.control.state().downloadDirectory, first);
        for (const path of ['relative', join(folder, 'missing'), join(f.repo, 'setup.py')]) {
            await assert.rejects(() => f.control.plan({ ...args, data_dir: path }), /folder/i);
        }
        const start = async change => finishJob(f.control, (await f.control.operation('install', {
            ...args, catalogId: 'q2_0', loadAfter: false, confirmedUnloadIds: [], confirmedUnloads: [],
            reviewKey: review.key, ...change,
        })).id);
        for (const change of [{ data_dir: f.repo }, { context: 131072 }, { vision: 'no' }, { reviewKey: undefined }]) {
            const job = await start(change);
            assert.equal(job.state, 'error');
            assert.match(job.error, /changed/i);
            assert.equal(operations().length, 0);
        }
        const approved = await start({});
        assert.equal(approved.state, 'done', approved.error);
        assert.equal(operations().length, 1);
        assert.equal(operations()[0].arguments.data_dir, target);
        assert.equal(operations()[0].arguments.chatDownload, undefined);
        assert.equal(operations()[0].arguments.reviewKey, undefined);
        assert.equal(f.control.state().downloadDirectory, first);
        assert.equal(f.control.state().instances.length, 0);
    } finally { await f.cleanup(); }
});
