/**
 * Verification suite for Desktop App P1 hotfixes (v0.2.46):
 *   - #12263: Muse-Glimmer drafter preserved despite legacy "drafting": "off"
 *   - #12262: Saving Model Settings (Conversation context & runtime run settings) saves & applies without re-preparing files
 *   - #12220: Host-side prevention of doubled main/<tier>/main/<tier> conversion paths
 *   - #12255: Windows Alt+Tab focus restoration to Chat composer + .nav-new focus guard
 *   - #12251: Allowing deletion of installed models on renamed / unmounted storage drives
 *   - plain-errors.ts: OS-aware EPERM / EACCES wording on Linux & macOS vs Windows
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { EventEmitter } from 'node:events';
import { dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { build } from 'esbuild';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

import { applyCompanionOptions } from '../server/native-companions.mjs';
import { glimmerMtpPatch } from '../server/glimmer.mjs';
import { contextFlagsFor, readContextFromConfig, withContext, withKv, withLowRam } from '../server/native-context.mjs';
import { capture as captureUserArgs } from '../server/native-user-args.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { createNativeControl, mtpSourceDir, unwrapConversionDir } from '../server/native-control.mjs';
import { NATIVE_FIELDS } from '../server/native-settings.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const ROOT = resolve(import.meta.dirname, '..');
const require = createRequire(import.meta.url);

async function bundleModule(code) {
  const out = await build({
    stdin: { contents: code, resolveDir: ROOT, loader: 'ts' },
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    loader: { '.json': 'json' },
    logLevel: 'silent',
  });
  const dir = mkdtempSync(join(tmpdir(), 'strata-h5-'));
  try {
    const file = join(dir, 'mod.mjs');
    writeFileSync(file, out.outputFiles[0].text, 'utf8');
    return await import(pathToFileURL(file).href);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

// ============================================================================
// Task 1: #12263 — Muse-Glimmer Drafter Stripped by Legacy "drafting": "off"
// ============================================================================

test('#12263: applyCompanionOptions preserves Glimmer --draft despite legacy "drafting": "off" (both mtp:true and default auto)', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-glimmer-12263-'));
  try {
    const main = join(dir, 'Muse-Glimmer-1.5.gguf');
    const draft = join(dir, 'Muse-Glimmer-1.5-DFlash2.gguf');
    writeFileSync(main, 'main');
    writeFileSync(draft, 'draft');

    // Default v0.2.45 setup.py config: drafting="off" + glimmer_draft + --draft (mtp undefined)
    const autoCfg = {
      arch: 'muse-glimmer',
      drafting: 'off',
      glimmer_draft: draft,
      args: ['--model', main, '--draft', draft, '--ctx', '131072'],
    };
    applyCompanionOptions(autoCfg, undefined, { gpus: [{ index: 0, vram_gb: 24 }] }, dir);
    assert.equal(autoCfg.drafting, undefined, 'stale legacy drafting:"off" is cleared from launch copy');
    assert.equal(autoCfg.glimmer_draft, draft);
    assert.equal(autoCfg.args.includes('--draft'), true);
    assert.equal(autoCfg.args[autoCfg.args.indexOf('--draft') + 1], draft);

    // Explicit mtp: true + legacy drafting: "off"
    const onCfg = {
      arch: 'muse-glimmer',
      mtp: true,
      drafting: 'off',
      glimmer_draft: draft,
      args: ['--model', main, '--ctx', '131072'],
    };
    applyCompanionOptions(onCfg, undefined, { gpus: [{ index: 0, vram_gb: 24 }] }, dir);
    assert.equal(onCfg.drafting, undefined);
    assert.equal(onCfg.glimmer_draft, draft);
    assert.equal(onCfg.args[onCfg.args.indexOf('--draft') + 1], draft);

    // Explicit mtp: false STILL disables drafting cleanly
    const offCfg = {
      arch: 'muse-glimmer',
      mtp: false,
      drafting: 'off',
      glimmer_draft: draft,
      args: ['--model', main, '--draft', draft, '--ctx', '131072'],
    };
    applyCompanionOptions(offCfg, undefined, { gpus: [{ index: 0, vram_gb: 24 }] }, dir);
    assert.equal(offCfg.glimmer_draft, undefined);
    assert.equal(offCfg.args.includes('--draft'), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('#12263: glimmerMtpPatch clears legacy drafting:"off" for all choices and real fixture load keeps --draft', async t => {
  assert.deepEqual(glimmerMtpPatch('on'), { mtp: true, drafting: null });
  assert.deepEqual(glimmerMtpPatch('auto'), { mtp: null, drafting: null });
  assert.deepEqual(glimmerMtpPatch('off'), { mtp: false, drafting: null, glimmer_draft: null });

  const f = nativeFixture();
  t.after(f.cleanup);
  const model = 'glimmer-iq4_xs';
  const cfgPath = join(f.repo, `strata-${model}.json`);
  const main = join(f.repo, 'glimmer-main.gguf');
  const draft = join(f.repo, 'glimmer-dflash2.gguf');
  writeFileSync(main, 'main');
  writeFileSync(draft, 'draft');
  f.catalog.families.push({ family: 'glimmer', title: 'Muse-Glimmer 1.5', images: false, sizes: [{ id: model, model: 'IQ4_XS', installed: true }] });
  f.installed.models.push({ model, config: `strata-${model}.json`, model_name: model, context: 131072, ready: true });
  writeFileSync(cfgPath, JSON.stringify({
    model,
    arch: 'muse-glimmer',
    exe: 'component:strata-glimmer',
    drafting: 'off',
    glimmer_draft: draft,
    args: ['--model', main, '--draft', draft, '--ctx', '131072'],
  }));
  await f.control.refresh(true);

  // Loading an existing v0.2.45 Glimmer install without touching settings recovers --draft immediately
  const job1 = await finishJob(f.control, f.control.operation('load', { model }).id);
  assert.equal(job1.state, 'done', job1.error);
  const inst1 = f.control.resolveInstance(job1.result.instanceId);
  const launch1 = JSON.parse(readFileSync(inst1.configPath, 'utf8'));
  assert.equal(launch1.args.includes('--draft'), true, 'launch config preserves --draft');
  assert.equal(launch1.args[launch1.args.indexOf('--draft') + 1], draft);
  assert.notEqual(inst1.drafter, 'off');

  // Toggling Draft layer On via Run settings persists cleanly and deletes stale "drafting": "off"
  f.control.saveRunSettings(model, { ling_mtp: 'on' });
  const savedOn = JSON.parse(readFileSync(cfgPath, 'utf8'));
  assert.equal(savedOn.mtp, true);
  assert.equal('drafting' in savedOn, false, 'stale drafting:"off" removed from disk');
  assert.equal(savedOn.glimmer_draft, draft, 'draft file path stays intact');

  // Toggling Draft layer Off via Run settings keeps glimmer_draft on disk so toggling back On works without reinstall
  f.control.saveRunSettings(model, { ling_mtp: 'off' });
  const savedOff = JSON.parse(readFileSync(cfgPath, 'utf8'));
  assert.equal(savedOff.mtp, false);
  assert.equal('drafting' in savedOff, false);
  assert.equal(savedOff.glimmer_draft, draft);
});

test('#12263: dsv41 with explicit mtp:true overrides stale drafting:"off" while default drafting:"off" still disables dspark', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-dsv41-12263-'));
  try {
    const main = join(dir, 'dsv41.gguf');
    const draft = join(dir, 'dspark.gguf');
    writeFileSync(main, 'main');
    writeFileSync(draft, 'draft');

    const explicitOn = {
      arch: 'deepseek41',
      mtp: true,
      drafting: 'off',
      dsv41_dspark: draft,
      args: ['--model', main, '--dspark-gguf', draft],
    };
    applyCompanionOptions(explicitOn, undefined, { gpus: [{ index: 0, vram_gb: 24 }] }, dir);
    assert.equal(explicitOn.drafting, undefined);
    assert.equal(explicitOn.args[explicitOn.args.indexOf('--dspark-gguf') + 1], draft);

    const legacyOff = {
      arch: 'deepseek41',
      drafting: 'off',
      dsv41_dspark: draft,
      args: ['--model', main, '--dspark-gguf', draft],
    };
    applyCompanionOptions(legacyOff, undefined, { gpus: [{ index: 0, vram_gb: 24 }] }, dir);
    assert.equal(legacyOff.dsv41_dspark, undefined);
    assert.equal(legacyOff.args.includes('--dspark-gguf'), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// ============================================================================
// Task 2: #12262 + #12220 — Save Model Settings (Context) & Path Doubling
// ============================================================================

test('#12262: native-context updates CLI context, KV, and low-RAM flags cleanly across every engine family with 0 config warnings', () => {
  const samples = [
    { name: 'flash-next', cfg: { args: ['--native', 'm.gguf', '--max-context', '1048576', '--kv', 'int8'], args_written: ['--native', 'm.gguf', '--max-context', '1048576', '--kv', 'int8'], user_args: ['--max-context', '524288'] }, expectedFlag: '--max-context' },
    { name: 'qwen4-lite', cfg: { arch: 'qwen4exp_q4_lite', exe: 'component:strata-q4-lite/strata-q4-lite.exe', args: ['--model', 'm.strata', '--max-ctx', '1048576'], args_written: ['--model', 'm.strata', '--max-ctx', '1048576'] }, expectedFlag: '--max-ctx' },
    { name: 'qwen4-main', cfg: { arch: 'qwen4exp_q4_lite', exe: 'component:strata-engine/strata.exe', args: ['--native', 'm.gguf', '--max-context', '1048576'], args_written: ['--native', 'm.gguf', '--max-context', '1048576'] }, expectedFlag: '--max-context' },
    { name: 'glimmer', cfg: { arch: 'muse-glimmer', args: ['--model', 'm.gguf', '--ctx', '131072'] }, expectedFlag: '--ctx' },
    { name: 'ling32', cfg: { arch: 'ling32', args: ['--model', 'm.strata', '--ctx', '131072'] }, expectedFlag: '--ctx' },
    { name: 'nemochonk', cfg: { arch: 'nemochonk', args: ['--model', 'm.gguf', '--ctx', '131072'] }, expectedFlag: '--ctx' },
    { name: 'dsv41', cfg: { arch: 'deepseek41', args: ['--model', 'm.gguf', '--max-context', '131072'] }, expectedFlag: '--max-context' },
    { name: 'hy4-gguf', cfg: { arch: 'hy4-flash', args: ['--model', 'm.gguf', '--context', '131072'] }, expectedFlag: '--context' },
  ];

  for (const { name, cfg, expectedFlag } of samples) {
    assert.ok(contextFlagsFor(cfg).includes(expectedFlag), name);
    const updated = withContext(cfg, 262144);
    assert.equal(readContextFromConfig(updated), 262144, name);
    assert.equal(updated.ui_context_chosen, true, name);
    assert.equal('context' in updated, false, `${name}: must not write unknown top-level "context" key`);
    assert.equal(updated.args[updated.args.indexOf(expectedFlag) + 1], '262144', name);
    assert.equal(captureUserArgs(updated).includes(expectedFlag), false, `${name}: args_written synced & stale user_args cleared`);
    const check = checkRunConfig(JSON.stringify(updated));
    assert.equal(check.ok, true, `${name}: checkRunConfig ok`);
    assert.deepEqual(check.issues, [], `${name}: zero warnings or errors`);
  }

  const kvUpdated = withKv({ args: ['--native', 'm.gguf', '--kv', 'int8'], args_written: ['--native', 'm.gguf', '--kv', 'int8'] }, 'q4_0');
  assert.equal(kvUpdated.args[kvUpdated.args.indexOf('--kv') + 1], 'q4_0');
  const kvCleared = withKv(kvUpdated, 'auto');
  assert.equal(kvCleared.args.includes('--kv'), false);

  const ramUpdated = withLowRam({ args: ['--native', 'm.gguf'], args_written: ['--native', 'm.gguf'] }, 'mmap');
  assert.equal(ramUpdated.args.includes('--mmap-experts'), true);
  assert.equal(ramUpdated.args.includes('--resident-experts'), false);
  const ramAuto = withLowRam(ramUpdated, 'auto');
  assert.equal(ramAuto.args.includes('--mmap-experts'), false);
});

test('#12262: canApplyRuntimeSettings allows context/KV/lowRam edits directly while still requiring preparation for weight-file changes', async () => {
  const { loadsAsIs, canApplyRuntimeSettings } = await bundleModule(`export * from './src/lib/load-decision';`);
  const installed = (extra = {}) => ({
    ready: true,
    settings_epoch: { stale: false, refresh: false },
    context: 1048576,
    images: 'gpu',
    kv: 'int8',
    lowRamMode: 'auto',
    draftLayer: true,
    q4Loop: 'off',
    q4Ple: 'default',
    ...extra,
  });
  const choices = (extra = {}) => ({
    context: 1048576,
    vision: 'yes',
    kv: 'int8',
    lowRam: 'auto',
    lingMtp: 'auto',
    q4Loop: 'off',
    imagesOffered: true,
    picturesByLoad: true,
    isLingSelected: false,
    isQ4Selected: true,
    q4Own: true,
    q4Ple: 'default',
    ...extra,
  });

  // Changing conversation context 1M -> 256K is a runtime setting, NOT a weight-file prepare!
  assert.equal(loadsAsIs(installed(), choices({ context: 262144 })), false);
  assert.equal(canApplyRuntimeSettings(installed(), choices({ context: 262144 })), true);
  assert.equal(canApplyRuntimeSettings(installed(), choices({ kv: 'q4_0', lowRam: 'mmap' })), true);

  // Changes that require downloading or converting weight files still return false
  assert.equal(canApplyRuntimeSettings(installed(), choices({ q4Loop: 'on' })), false, 'Loop On needs Loop file');
  assert.equal(canApplyRuntimeSettings(installed(), choices({ q4Ple: 'bf16' })), false, 'BF16 word table needs download');
  assert.equal(canApplyRuntimeSettings(installed({ images: 'off', visionPrepared: false }), choices({ vision: 'yes' })), false, 'unprepared vision');
  assert.equal(canApplyRuntimeSettings(installed({ move: { ok: true, minutes: 3 } }), choices()), false, 'move to main engine');
  assert.equal(canApplyRuntimeSettings(installed({ ready: false }), choices()), false, 'missing files');
  assert.equal(canApplyRuntimeSettings(installed({ settings_epoch: { stale: true, refresh: true } }), choices()), false, 'stale settings epoch');
});

test('#12262: saving Conversation context (1M -> 256K) on a loaded model saves directly, persists on reopen, and reloads cleanly without strata_install', async t => {
  const f = nativeFixture();
  t.after(f.cleanup);
  const model = 'qwen-iq2_m';
  const cfgPath = join(f.repo, `strata-${model}.json`);
  const weights = join(f.repo, 'qwen.gguf');
  writeFileSync(weights, 'weights');
  f.catalog.families.push({ family: 'qwen', title: 'Qwen', images: false, sizes: [{ id: model, model: 'IQ2_M', installed: true }] });
  f.installed.models.push({ model, config: `strata-${model}.json`, model_name: 'Qwen IQ2_M', context: 1048576, ready: true });
  writeFileSync(cfgPath, JSON.stringify({
    model,
    args: ['--native', weights, '--max-context', '1048576', '--kv', 'int8'],
    args_written: ['--native', weights, '--max-context', '1048576', '--kv', 'int8'],
  }));
  await f.control.refresh(true);

  // 1. Load model at 1M context
  const load1 = await finishJob(f.control, f.control.operation('load', { model }).id);
  assert.equal(load1.state, 'done', load1.error);
  const inst1 = f.control.resolveInstance(load1.result.instanceId);
  assert.equal(inst1.context, 1048576);

  // 2. While loaded, save Conversation context = 256K + KV = q4_0 + low_ram = mmap
  const saved = f.control.saveRunSettings(model, {
    context: 262144,
    kv: 'q4_0',
    low_ram: 'mmap',
    resourceProfile: 'performance',
  });
  assert.equal(saved.ok, true);
  assert.equal(saved.context, 262144);
  assert.equal(saved.restartNeeded, true);

  // 3. Reopen / refresh immediately shows 256K persisted on disk and in installed row
  const refreshed = await f.control.refresh(true);
  const row = refreshed.installed.models.find(m => m.model === model);
  assert.equal(row.context, 262144, 'reopening Model Settings displays 256K');
  assert.equal(row.contextChosen, true);
  assert.equal(row.lowRamMode, 'mmap');
  assert.equal(row.resourceProfile, 'performance');
  const onDisk = JSON.parse(readFileSync(cfgPath, 'utf8'));
  assert.equal(onDisk.args[onDisk.args.indexOf('--max-context') + 1], '262144');
  assert.equal(onDisk.args[onDisk.args.indexOf('--kv') + 1], 'q4_0');
  assert.equal(onDisk.args.includes('--mmap-experts'), true);
  assert.equal(checkRunConfig(JSON.stringify(onDisk)).issues.length, 0);

  // 4. Reload while loaded cleanly replaces the running instance with 256K — zero strata_install calls!
  const confirmedUnloads = [{ id: inst1.id, model: inst1.model, loadedAt: inst1.loadedAt }];
  const load2 = await finishJob(f.control, f.control.operation('load', { model, context: 262144, resourceProfile: 'performance', confirmedUnloads }).id);
  assert.equal(load2.state, 'done', load2.error);
  const inst2 = f.control.resolveInstance(load2.result.instanceId);
  assert.equal(inst2.context, 262144);
  const launch2 = JSON.parse(readFileSync(inst2.configPath, 'utf8'));
  assert.equal(launch2.args[launch2.args.indexOf('--max-context') + 1], '262144');
  assert.equal(f.rpcCalls.some(c => c.name === 'strata_install'), false, 'context change never invokes strata_install');
});

test('#12220: host unwraps single and doubled main/<tier>/main/<tier> conversion dirs in mtpSourceDir, installedInfo, and installArgs', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-12220-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const fam = join(dir, 'models', 'qwen4-35b-a3b');
  const doubled = join(fam, 'main', 'balanced', 'main', 'balanced');
  mkdirSync(doubled, { recursive: true });
  const weight = join(doubled, 'Qwen4-35B-A3B-Balanced.gguf');
  writeFileSync(weight, 'gguf');

  assert.deepEqual(unwrapConversionDir(doubled), { dir: fam, stripped: true });
  assert.deepEqual(unwrapConversionDir(join(fam, 'metal', 'compact')), { dir: fam, stripped: true });
  assert.deepEqual(unwrapConversionDir(fam), { dir: fam, stripped: false });
  assert.equal(mtpSourceDir({}, weight), fam);
  assert.equal(mtpSourceDir({ own_gguf_dir: join(fam, 'main', 'balanced') }, weight), fam);
  assert.equal(mtpSourceDir({ own_gguf_dir: doubled }, weight), fam);

  // End-to-end check through nativeFixture installedInfo + plan (installArgs)
  const f = nativeFixture();
  t.after(f.cleanup);
  const model = 'qwen4-balanced';
  const cfgPath = join(f.repo, `strata-${model}.json`);
  f.catalog.families.push({ family: 'qwen4-35b-a3b', title: 'Qwen4', images: false, sizes: [{ id: model, model: 'Balanced', installed: true }] });
  f.installed.models.push({ model, config: `strata-${model}.json`, model_name: 'Qwen4 Balanced', context: 131072, ready: true });
  writeFileSync(cfgPath, JSON.stringify({
    model,
    arch: 'qwen4exp_q4_lite',
    own_gguf_dir: join(fam, 'main', 'balanced'),
    args: ['--native', weight, '--max-context', '131072'],
  }));
  const st = await f.control.refresh(true);
  const row = st.installed.models.find(m => m.model === model);
  assert.equal(row.ownGgufDir, undefined, 'Strata conversion dir under models/ is never treated as ownGgufDir');
  assert.equal(row.dataFolder, dir, 'dataFolder resolves cleanly past doubled main/balanced');
  await f.control.plan({ family: 'qwen4-35b-a3b', model: 'Balanced', gguf_dir: join(fam, 'main', 'balanced') });
  const installCall = f.rpcCalls.find(c => c.name === 'strata_install');
  assert.ok(installCall);
  assert.equal(installCall.arguments.gguf_dir, undefined, 'installArgs never passes main/balanced back as gguf_dir');
});

test('#12262: NativeModels.tsx wires Save settings, runtimeConfigOnly reload, and Run settings dirty-close guard', () => {
  const page = readFileSync(join(ROOT, 'src/components/NativeModels.tsx'), 'utf8');
  const server = readFileSync(join(ROOT, 'server/index.mjs'), 'utf8');
  assert.match(page, /import \{ canApplyRuntimeSettings \} from '\.\.\/lib\/load-decision';/);
  assert.match(page, /\/api\/native\/models\/\$\{encodeURIComponent\(targetInstalled\.model\)\}\/run-settings/);
  assert.match(page, /tr\(savingRun \? 'Saving…' : 'Save settings'\)/);
  assert.match(page, /else if \(installed && runtimeConfigOnly\)/);
  assert.match(page, /runEditStateRef\.current = \(\) => \(savingRun \? 'saving' : runDirty \? 'dirty' : 'clean'\)/);
  assert.match(page, /resetRunDraftRef\.current\(\)/);
  assert.ok(server.includes('/run-settings$/'), 'index.mjs exposes PATCH /api/native/models/:id/run-settings');
});

// ============================================================================
// Task 3: #12255 — Windows Alt+Tab Focus Restoration & .nav-new Guard
// ============================================================================

test('#12255: composer-focus restores focus from body/.nav-new/chrome while respecting dialogs, menus, and active inputs', async () => {
  const { shouldRestoreComposerFocus, restoreChatComposerFocus, focusChatComposer } =
    await bundleModule(`export * from './src/lib/composer-focus';`);

  function makeEnv({ hidden = false, overlay = null, active = null, composerDisabled = false, hasComposer = true } = {}) {
    let focusedCount = 0;
    const composer = hasComposer ? {
      disabled: composerDisabled,
      focus(opts) { focusedCount++; this.lastFocusOpts = opts; },
      matches: sel => sel.includes('textarea'),
      closest: () => null,
    } : null;
    const body = { tagName: 'BODY', matches: () => false, closest: () => null };
    const doc = {
      hidden,
      body,
      documentElement: { tagName: 'HTML', matches: () => false, closest: () => null },
      activeElement: active === 'body' ? body : active === 'composer' ? composer : active,
      querySelector(sel) {
        if (sel.includes('textarea') && composer && !composer.disabled) return composer;
        return null;
      },
      querySelectorAll(sel) {
        if (overlay && sel.includes('[role="dialog"]')) return [overlay];
        return [];
      },
    };
    return { doc, composer, getFocusedCount: () => focusedCount };
  }

  // Body focus after Alt+Tab -> restores to composer
  {
    const env = makeEnv({ active: 'body' });
    assert.equal(shouldRestoreComposerFocus(env.doc), true);
    assert.equal(restoreChatComposerFocus(env.doc), true);
    assert.equal(env.getFocusedCount(), 1);
    assert.deepEqual(env.composer.lastFocusOpts, { preventScroll: true });
  }

  // Focus landed on .nav-new (New chat button) after Alt+Tab -> restores to composer
  {
    const navNew = {
      matches: () => false,
      closest: sel => (sel.includes('.nav-new') ? navNew : null),
    };
    const env = makeEnv({ active: navNew });
    assert.equal(shouldRestoreComposerFocus(env.doc), true);
    assert.equal(restoreChatComposerFocus(env.doc), true);
    assert.equal(env.getFocusedCount(), 1);
  }

  // Open dialog blocks restoration
  {
    const dialog = { closest: () => null };
    const env = makeEnv({ active: 'body', overlay: dialog });
    assert.equal(shouldRestoreComposerFocus(env.doc), false);
    assert.equal(restoreChatComposerFocus(env.doc), false);
    assert.equal(focusChatComposer(env.doc), false);
    assert.equal(env.getFocusedCount(), 0);
  }

  // Inert dialog does NOT block restoration
  {
    const inertDialog = { closest: sel => (sel.includes('[inert]') ? inertDialog : null) };
    const env = makeEnv({ active: 'body', overlay: inertDialog });
    assert.equal(shouldRestoreComposerFocus(env.doc), true);
  }

  // Hidden document does NOT restore
  {
    const env = makeEnv({ hidden: true, active: 'body' });
    assert.equal(shouldRestoreComposerFocus(env.doc), false);
  }

  // Active <input> inside the page is NEVER stolen
  {
    const input = { matches: sel => sel.includes('input'), closest: () => null };
    const env = makeEnv({ active: input });
    assert.equal(shouldRestoreComposerFocus(env.doc), false);
  }

  // Disabled composer or non-chat page (no composer) -> false
  {
    assert.equal(shouldRestoreComposerFocus(makeEnv({ active: 'body', composerDisabled: true }).doc), false);
    assert.equal(shouldRestoreComposerFocus(makeEnv({ active: 'body', hasComposer: false }).doc), false);
  }
});

test('#12255: Chat, Sidebar, ChatNavigation, and Tauri main.rs wire focus restoration and .nav-new blur', () => {
  const chat = readFileSync(join(ROOT, 'src/screens/Chat.tsx'), 'utf8');
  const sidebar = readFileSync(join(ROOT, 'src/app/Sidebar.tsx'), 'utf8');
  const mainRs = readFileSync(join(ROOT, '../desktop/src-tauri/src/main.rs'), 'utf8');
  assert.match(chat, /window\.addEventListener\('focus', scheduleRestore\)/);
  assert.match(chat, /window\.addEventListener\('strata:window-focus', scheduleRestore\)/);
  assert.match(chat, /document\.addEventListener\('visibilitychange', onVisibility\)/);
  assert.match(sidebar, /<button type="button" className="st-btn st-btn--primary nav-new"[\s\S]{0,220}e\.currentTarget\.blur\(\); runCommand\('new'\); requestAnimationFrame\(\(\) => focusChatComposer\(document\)\)/);
  const focusMatches = mainRs.match(/WindowEvent::Focused\(true\)/g) ?? [];
  assert.equal(focusMatches.length, 2, 'Tauri emits strata:window-focus in both embedded (Win/Mac) and window-process (Linux) loops');
});

// ============================================================================
// Task 4: #12251 — Delete Models on Renamed / Unmounted Storage Drives
// ============================================================================

test('#12251: ManagedVersions and SettingsStorage still list models with missing/unmounted drives so users can delete them', async () => {
  const missingModel = {
    model: 'qwen-iq2_m',
    config: 'strata-qwen-iq2_m.json',
    model_name: 'Qwen3.8-Flash-Next IQ2_M',
    ready: false,
    diskGb: 0,
    missing_files: ['Z:\\Models\\Qwen3.8-Flash-Next-IQ2_M.gguf'],
  };

  // Render ManagedVersions
  {
    const out = await build({
      entryPoints: [join(ROOT, 'src/components/ModelLibrary.tsx')],
      bundle: true,
      write: false,
      platform: 'node',
      format: 'cjs',
      jsx: 'automatic',
      loader: { '.css': 'empty', '.json': 'json' },
      external: ['react', 'react-dom', 'react/jsx-runtime'],
      logLevel: 'silent',
    });
    const mod = { exports: {} };
    new Function('exports', 'require', 'module', out.outputFiles[0].text)(mod.exports, require, mod);
    const html = renderToStaticMarkup(React.createElement(mod.exports.ManagedVersions, {
      native: { installed: { models: [missingModel] }, instances: [], jobs: [] },
      families: [],
      busy: false,
      onUse: () => {},
      onDelete: () => {},
    }));
    assert.match(html, /Qwen3\.8-Flash-Next IQ2_M/, 'orphaned missing-drive model appears in Manage models');
    assert.match(html, /Missing files/, 'shows Missing files indicator');
    assert.match(html, /Delete/, 'shows Delete button');
  }

  // Render SettingsStorage
  {
    const fixture = {
      native: {
        available: true,
        error: null,
        instances: [],
        jobs: [],
        installed: {
          models: [
            missingModel,
            // Stale row with NO config file still remains hidden (preserves storage-retired.test.mjs invariant)
            { model: 'phantom-no-config', ready: false, diskGb: 0 },
          ],
        },
      },
    };
    const out = await build({
      entryPoints: [join(ROOT, 'src/components/SettingsStorage.tsx')],
      bundle: true,
      write: false,
      platform: 'node',
      format: 'cjs',
      jsx: 'automatic',
      loader: { '.css': 'empty', '.json': 'json' },
      external: ['react', 'react-dom', 'react/jsx-runtime'],
      plugins: [{
        name: 'stub-storage',
        setup(b) {
          b.onResolve({ filter: /\/(store|native|files)$/ }, a => ({ path: a.path.split('/').pop(), namespace: 'stub' }));
          b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
            contents: 'module.exports = { useStore: fn => fn(fixture), useLifecycle: () => ({allowed:true}), useNative: () => fixture.native, installedListPending: () => false, useDownloads: () => ({items:[]}), isActive: () => false };',
          }));
        },
      }],
      logLevel: 'silent',
    });
    const mod = { exports: {} };
    new Function('module', 'exports', 'require', 'fixture', out.outputFiles[0].text)(mod, mod.exports, require, fixture);
    const html = renderToStaticMarkup(React.createElement(mod.exports.SettingsStorage));
    assert.match(html, /Qwen3\.8-Flash-Next IQ2_M/);
    assert.match(html, /Missing files/);
    assert.match(html, /Delete files…/);
    assert.doesNotMatch(html, /phantom-no-config/);
  }
});

function createRemoveFixture({ model, ready, diskGb, onRemove }) {
  const root = mkdtempSync(join(realpathSync(tmpdir()), 'strata-remove-12251-'));
  const repo = join(root, 'repo');
  const directory = join(root, 'data');
  const venvBin = process.platform === 'win32' ? '.venv/Scripts' : '.venv/bin';
  const venvPython = process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python';
  for (const p of ['tools', 'serve', venvBin]) mkdirSync(join(repo, p), { recursive: true });
  writeFileSync(join(repo, 'setup.py'), '# fixture\n');
  writeFileSync(join(repo, 'tools/strata_mcp.py'), 'fixture');
  writeFileSync(join(repo, venvPython), 'fixture');
  writeFileSync(join(repo, 'serve/server.py'), NATIVE_FIELDS.map(f => f.id).join('\n'));
  const cfgPath = join(repo, `strata-${model}.json`);
  const bakPath = cfgPath + '.bak';
  writeFileSync(cfgPath, JSON.stringify({ model, args: ['--native', 'Z:\\RenamedDrive\\missing.gguf'] }));
  writeFileSync(bakPath, '{}');

  const spawnProcess = (_command, args) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.exitCode = null;
    child.kill = () => { child.exitCode = 0; queueMicrotask(() => child.emit('exit', 0)); return true; };
    if (args[0]?.endsWith('strata_mcp.py')) {
      child.stdin = {
        write(line) {
          const message = JSON.parse(line);
          if (!message.id) return;
          let result;
          if (message.method === 'initialize') result = { protocolVersion: '2024-11-05' };
          else if (message.method === 'tools/list') result = { tools: ['strata_models', 'strata_status', 'strata_remove'].map(name => ({ name })) };
          else if (message.params.name === 'strata_models') result = { structuredContent: { families: [], contexts: [32768], recommendation: {} } };
          else if (message.params.name === 'strata_status') {
            result = {
              structuredContent: {
                summary: 'ok',
                installed: {
                  data_folder: repo,
                  models: existsSync(cfgPath) ? [{ model, config: `strata-${model}.json`, model_name: model, ready, diskGb }] : [],
                },
                hardware: { cpu: { cores: 8 }, ram_gb: 64, gpus: [{ index: 0, name: 'RTX', vram_gb: 24, usable: true }] },
              },
            };
          } else if (message.params.name === 'strata_remove') {
            result = onRemove(message.params.arguments);
          }
          queueMicrotask(() => child.stdout.emit('data', Buffer.from(JSON.stringify({ jsonrpc: '2.0', id: message.id, result }) + '\n')));
        },
      };
    } else {
      queueMicrotask(() => { child.exitCode = 0; child.emit('exit', 0); });
    }
    return child;
  };
  const control = createNativeControl({ directory, defaultRepo: repo, spawnProcess, fetcher: async () => Response.json({ status: 'ok' }) });
  return {
    control,
    cfgPath,
    bakPath,
    cleanup: async () => { await control.close(); rmSync(root, { recursive: true, force: true }); },
  };
}

test('#12251: server removeModel cleanly deletes orphaned run config when storage drive is renamed/disconnected (ENOENT) without bypassing ready models', async t => {
  // Case 1: strata_remove returns an MCP error with ENOENT for an unmounted-drive model (ready:false, diskGb:0)
  {
    const f = createRemoveFixture({
      model: 'qwen-missing-drive',
      ready: false,
      diskGb: 0,
      onRemove: () => ({ isError: true, structuredContent: { error: 'ENOENT: no such file or directory, stat Z:\\RenamedDrive\\missing.gguf' } }),
    });
    t.after(f.cleanup);
    await f.control.refresh(true);
    const job = await finishJob(f.control, f.control.operation('remove', { model: 'qwen-missing-drive' }).id);
    assert.equal(job.state, 'done', job.error);
    assert.equal(existsSync(f.cfgPath), false, 'orphaned run config deleted');
    assert.equal(existsSync(f.bakPath), false, 'orphaned .bak deleted');
  }

  // Case 2: strata_remove returns failed: ['ENOENT ...'] for an unmounted-drive model
  {
    const f = createRemoveFixture({
      model: 'qwen-missing-drive-2',
      ready: false,
      diskGb: 0,
      onRemove: () => ({ structuredContent: { summary: 'partial', failed: ['ENOENT: Z:\\RenamedDrive\\missing2.gguf'], plan: { remove: [], gb: 0 } } }),
    });
    t.after(f.cleanup);
    await f.control.refresh(true);
    const job = await finishJob(f.control, f.control.operation('remove', { model: 'qwen-missing-drive-2' }).id);
    assert.equal(job.state, 'done', job.error);
    assert.equal(existsSync(f.cfgPath), false);
  }

  // Case 3: A ready model with files on disk (ready:true, diskGb:20) still fails if strata_remove throws ENOENT
  {
    const f = createRemoveFixture({
      model: 'qwen-ready-model',
      ready: true,
      diskGb: 20,
      onRemove: () => ({ isError: true, structuredContent: { error: 'ENOENT: unexpected failure' } }),
    });
    t.after(f.cleanup);
    await f.control.refresh(true);
    const job = await finishJob(f.control, f.control.operation('remove', { model: 'qwen-ready-model' }).id);
    assert.equal(job.state, 'error');
    assert.equal(existsSync(f.cfgPath), true, 'must never delete config of a ready model on unexpected error');
  }
});

// ============================================================================
// Task 5: plain-errors.ts — OS-Aware EPERM / EACCES Wording
// ============================================================================

test('plain-errors.ts: EPERM/EACCES wording is OS-aware (Linux/macOS filesystem permissions vs Windows security software) and translated in all 9 languages', async () => {
  const { plainFailure, plainFailureText, setTranslationLanguage, loadCatalog } =
    await bundleModule(`export * from './src/lib/plain-errors'; export * from './src/lib/i18n';`);
  const langs = ['zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
  for (const l of langs) await loadCatalog(l);

  const posixErrors = [
    'spawn /mnt/9p/strata-engine EPERM',
    'EACCES: permission denied, open /opt/strata/model.gguf',
    'operation not permitted',
  ];

  // Linux & macOS get accurate POSIX permission/mount wording (never mention Windows!)
  for (const platform of ['linux', 'darwin', 'MacIntel', 'Linux x86_64']) {
    for (const raw of posixErrors) {
      const f = plainFailure(raw, { platform });
      assert.equal(f.kind, 'blocked', `${platform}: ${raw}`);
      assert.equal(f.message, 'The system did not allow Strata to run or access the engine files.');
      assert.equal(f.next, 'Check file permissions and mount options for your Strata and model folders, then try again.');
      assert.doesNotMatch(f.message + ' ' + f.next, /Windows|security software/i);
    }
  }

  // Windows keeps the Windows security-software wording
  for (const platform of ['win32', 'Win32', 'Windows']) {
    for (const raw of posixErrors) {
      const f = plainFailure(raw, { platform });
      assert.equal(f.kind, 'blocked', `${platform}: ${raw}`);
      assert.equal(f.message, 'Windows or your security software stopped the engine from starting.');
      assert.equal(f.next, 'Allow Strata in your security software, then try again.');
    }
  }

  // Windows NTSTATUS 0xC0000022 always uses the Windows message regardless of platform
  const nt = plainFailure('server_exited (exit code 0xC0000022)', { platform: 'linux' });
  assert.equal(nt.kind, 'blocked');
  assert.match(nt.message, /Windows or your security software/);

  // Non-Windows EPERM strings are translated in all 9 non-English languages
  const en = plainFailure('EPERM: operation not permitted', { platform: 'linux' });
  try {
    for (const l of langs) {
      setTranslationLanguage(l);
      const translated = plainFailureText('EPERM: operation not permitted', { platform: 'linux' });
      assert.notEqual(translated.message, en.message, `${l}: message translated`);
      assert.notEqual(translated.next, en.next, `${l}: next translated`);
    }
  } finally {
    setTranslationLanguage('en');
  }
});
