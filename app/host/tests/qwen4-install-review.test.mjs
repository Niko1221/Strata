import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { checkInstallConsent, installReview } from '../server/install-review.mjs';
import { qwen4BudgetGb } from '../server/qwen4-budget.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const family = 'qwen4-35b-a3b';
const names = ['Qwen4-35B-A3B-Compact.strata', 'Qwen4-35B-A3B-PLE-Q8_0.gguf',
    'Qwen4-35B-A3B-Vision.strata', 'Qwen4-35B-A3B-MTP.strata'];
const row = { family, model: 'Compact', context: 131072, qwen4_backend: 'cuda', install_names: names,
    data_folder: import.meta.dirname, download_gb: 38.3, download_left_gb: 27.7, disk_needed_gb: 46 };
const request = { family, model: 'Compact', context: row.context, confirm: false };
const read = (plan, drafting) => installReview(request, { plan, drafting }, { freeOn: () => 100e9 });

test('Qwen4 uses the selected files, including its table and draft, for the remaining amount', () => {
    const fresh = read(row);
    assert.equal(fresh.plan.download_left_gb, 38.3);
    assert.equal(fresh.plan.disk_required_gb, 49);
    assert.equal(fresh.plan.model_folder, join(row.data_folder, 'models', family));
    const resume = read({ ...row, download_gb: 22.1, files_complete: true, download_left_gb: 0, disk_needed_gb: 30 });
    assert.equal(resume.plan.download_left_gb, 22.1);
    assert.equal(resume.plan.files_complete, false);
    const complete = read({ ...row, download_gb: 0, disk_needed_gb: 8 });
    assert.equal(complete.plan.download_left_gb, 0);
    assert.equal(complete.plan.files_complete, true);
    const legacy = read({ ...row, qwen4_backend: null, install_names: null, download_left_gb: 0.4 });
    assert.equal(legacy.plan.download_left_gb, 0.4);
    for (const invalid of [{ download_gb: undefined }, { install_names: [] }, { install_names: ['x', 'x'] }, { disk_needed_gb: -1 }])
        assert.throws(() => read({ ...row, ...invalid }), /size unavailable/);
});

test('a different file at the same price, another draft or context needs a new review', () => {
    const first = read(row);
    const { key } = first.review;
    for (const next of [read({ ...row, install_names: [...names.slice(0, -1), 'another.strata'] }),
        read({ ...row, context: 32768 }), read({ ...row, download_gb: 38.4 }),
        read(row, { needed: true, gb: 0.5, drafter: 'dflash2' })])
        assert.throws(() => checkInstallConsent(key, next), /changed/);
    assert.doesNotThrow(() => checkInstallConsent(key, read({ ...row, disk_free_gb: 102 })));
    assert.throws(() => checkInstallConsent(key, read({ ...row, disk_short: 'Low disk space' })), /Low disk space/);
    assert.throws(() => checkInstallConsent(key, { ...first, review: { key, freeBytes: null } }), /check free space/);
});

test('a reused models library with spaces is measured separately and cannot redirect a picked folder', () => {
    const base = join(import.meta.dirname, 'shared models');
    const plan = { ...row, data_folder: join(import.meta.dirname, 'separate'), disk_free_gb: 200,
        setup_command: './setup.sh --yes --models-dir ' + base + ' --ple q8' };
    const args = { ...request, data_dir: plan.data_folder };
    const regular = installReview(args, { plan }, { freeOn: () => 42e9 });
    assert.equal(regular.plan.model_folder, join(base, family));
    assert.equal(regular.review.freeBytes, 42e9);
    assert.equal(regular.plan.disk_free_gb, 42);
    assert.throws(() => checkInstallConsent(regular.review.key, regular), /Not enough storage/);
    assert.throws(() => installReview(args, { plan }, { pickedFolder: true, freeOn: () => 200e9 }), /folder changed/);
});

test('a replaced local file invalidates approval before stopping the existing chat model', async () => {
    const f = nativeFixture({ statfsImpl: () => ({ bsize: 1e9, bavail: 100, blocks: 250 }),
        installPlan: args => ({ ...row, data_folder: args.data_dir }) });
    try {
        const id = family + '-compact';
        f.catalog.families.push({ family, sizes: [{ id, model: 'Compact', qwen4: { backend: 'cuda', engine_exists: true } }] });
        await f.control.refresh(true);
        const active = await finishJob(f.control, f.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id);
        assert.equal(active.state, 'done', active.error);
        const args = { family, model: 'Compact', data_dir: f.repo, reviewDownload: true };
        const folder = join(f.repo, 'models', family);
        mkdirSync(folder, { recursive: true });
        const file = join(folder, names[0]);
        writeFileSync(file, 'old');
        const { review } = await f.control.plan(args);
        writeFileSync(file + '.new', 'new');
        renameSync(file + '.new', file);
        const job = await finishJob(f.control, f.control.operation('install', {
            ...args, catalogId: id, reviewKey: review.key, confirmedUnloads: f.control.state().instances,
        }).id);
        assert.match(job.error, /changed/);
        assert.deepEqual(f.control.state().instances.map(i => i.id), [active.result.instanceId]);
        assert.ok(!f.rpcCalls.some(c => c.name === 'strata_install' && c.arguments.confirm));
    } finally { await f.cleanup(); }
});

test('the two GGUF profiles keep the selected PLE through the last preflight and installer call', async () => {
    for (const [model, ple, download, required] of [
        ['GSQ-RCO-IQ3_XXS', 'default', 38.2, 61],
        ['GSQ-RCO-Q4_K_S', 'bf16', 62.8, 92],
    ]) {
        assert.equal(qwen4BudgetGb(model, download), required);
        const id = family + '-' + model.toLowerCase();
        let free = 150;
        const plan = { family, model, ple, download_gb: download, download_left_gb: 43.6,
            qwen4_backend: 'cuda', disk_needed_gb: Math.round(download + 8) };
        const f = nativeFixture({ statfsImpl: () => ({ bsize: 1e9, bavail: free, blocks: 250 }), installPlan: () => plan });
        try {
            f.catalog.families.push({ family, sizes: [{ id, model, qwen4: { backend: 'cuda', engine_exists: true,
                ple_options: ple === 'bf16' ? [{ id: 'default' }, { id: 'bf16' }] : [] } }] });
            await f.control.refresh(true);
            const data_dir = join(f.repo, 'Strata');
            mkdirSync(data_dir);
            const profile = ple === 'default' ? { chatDownload: true } : { reviewDownload: true };
            const args = { family, model, ple, ...profile, data_dir, context: row.context };
            const result = await f.control.plan(args);
            assert.equal(result.plan.disk_required_gb, required);
            assert.equal(result.plan.download_left_gb, download);
            const start = () => finishJob(f.control, f.control.operation('install', {
                ...args, catalogId: id, reviewKey: result.review.key, confirmedUnloads: [],
            }).id);
            const installs = () => f.rpcCalls.filter(c => c.name === 'strata_install' && c.arguments.confirm);
            plan.ple = ple === 'default' ? 'bf16' : null;
            assert.match((await start()).error, /changed/);
            plan.ple = ple;
            free = required - 1;
            assert.match((await start()).error, /Not enough storage/);
            assert.equal(installs().length, 0);
            free = required;
            const done = await start();
            assert.equal(done.state, 'done', done.error);
            assert.equal(installs().length, 1);
            const sent = installs()[0].arguments;
            assert.equal(sent.ple, ple);
            assert.equal(sent.model, model);
            assert.equal(sent.reviewKey, undefined);
            assert.equal(sent.reviewDownload, undefined);
            assert.equal(sent.chatDownload, undefined);
        } finally { await f.cleanup(); }
    }
});

test('a drafter on the preparation drive does not consume library space twice', () => {
    const plan = {...row, models_dir:join(import.meta.dirname,'shared'),storage:{separate:true,scratch_gb:12,transfer_gb:38.3}};
    const reviewed = read(plan,{needed:true,gb:5});
    assert.equal(reviewed.plan.disk_required_gb,38.3);
    checkInstallConsent(reviewed.review.key,{...reviewed,review:{...reviewed.review,freeBytes:39e9}});
    assert.throws(()=>checkInstallConsent(reviewed.review.key,{...reviewed,review:{...reviewed.review,freeBytes:38e9}}),/Not enough storage/);
});
