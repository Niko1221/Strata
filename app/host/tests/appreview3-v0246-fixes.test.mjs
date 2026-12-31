import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { createControl } from '../server/control-runtime.mjs';

const read = rel => readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8');

async function loadTs(rel) {
  const entry = fileURLToPath(new URL(`../${rel}`, import.meta.url));
  const out = await build({
    entryPoints: [entry],
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'node',
    loader: { '.css': 'empty', '.json': 'json' },
    jsx: 'automatic',
  });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

test('Problem 1: Workspace header uses flex truncation and non-overlapping hover actions', () => {
  const sidebar = read('src/app/Sidebar.tsx');
  assert.match(sidebar, /className="ws__actions"/);
  assert.match(sidebar, /className="ws__name"[^>]*title=\{w\.name\}/);

  const css = read('src/styles/liquid.css');
  assert.match(css, /\.ws__row \.ws__name\s*\{[^}]*flex:\s*1 1 0;[^}]*min-width:\s*0;[^}]*overflow:\s*hidden;/s);
  assert.match(css, /\.ws__row \.ws__name > span\s*\{[^}]*text-overflow:\s*ellipsis;[^}]*white-space:\s*nowrap;/s);
  assert.match(css, /\.ws__actions\s*\{[^}]*flex-shrink:\s*0;/s);
  assert.doesNotMatch(css, /\.ws__row > \.st-btn--icon\s*\{[^}]*position:\s*absolute;/s);
});

test('Problem 2: Static local version card, paired CLI args, clean flags teaser & unified MCP disclosures', async () => {
  const models = read('src/components/NativeModels.tsx');
  assert.match(models, /scopedForInstalled && localVersions\.length <= 1/);
  assert.match(models, /className="version-static-card"/);
  assert.match(models, /showRecommended=\{!scopedForInstalled\}/);

  const { pairEngineArgs, formatArgValue } = await loadTs('src/components/NativeSettings.tsx');
  assert.deepEqual(
    pairEngineArgs(['--pack', 'C:\\strata-lanes\\models\\qwen4\\pack', '--no-mmap', '--ctx-size', '32768', '--vision-mode', 'cpu']),
    [
      { flag: '--pack', value: 'C:\\strata-lanes\\models\\qwen4\\pack', startIndex: 0, count: 2 },
      { flag: '--no-mmap', value: null, startIndex: 2, count: 1 },
      { flag: '--ctx-size', value: '32768', startIndex: 3, count: 2 },
      { flag: '--vision-mode', value: 'cpu', startIndex: 5, count: 2 },
    ],
  );
  const longPath = 'C:\\strata-lanes\\_v0246-gate-scratch\\owner-preview\\home\\data\\models\\qwen4-35b-a3b-compact\\pack';
  const shortened = formatArgValue(longPath);
  assert.ok(shortened.length < longPath.length && shortened.includes('…'), 'long paths middle-elide cleanly');
  assert.equal(formatArgValue('32768'), '32768');

  const settingsTsx = read('src/components/NativeSettings.tsx');
  assert.match(settingsTsx, /className="native-mcp-pane"/);
  assert.match(settingsTsx, /className="native-mcp-disclosure"/);
  const mcp = read('src/components/NativeMcpEditor.tsx');
  assert.match(mcp, /entries\.length > 0 && <div className="native-mcp-list"/);
  const settingsCss = read('src/styles/native-engine-editor.css');
  assert.match(settingsCss, /\.native-arg-row\s*\{/);
  assert.match(settingsCss, /\.native-flags-teaser\s*\{/);
  assert.match(settingsCss, /\.native-mcp-disclosure\s*\{/);
});

test('Problem 3a: Shape-engine-only install (q4_lite active, no generic engine) makes Qwen4 35B ready to load with no fake warning banner', async () => {
  const { libraryAction, savedLoad } = await loadTs('src/lib/model-library.ts');
  const { entryNeedsEngine } = await loadTs('src/components/ModelLibrary.tsx');
  const { loadUnavailable, shapeEngineUsable } = await loadTs('src/lib/model-pick.ts');
  const { engineMissing } = await loadTs('src/components/EngineWarning.tsx');
  const { engineUpdateOffered } = await loadTs('src/components/EngineUpdateCard.tsx');

  const hw = {
    ram_gb: 64,
    engine_vendor: 'nvidia',
    gpus: [{ index: 0, name: 'RTX 5090', vendor: 'nvidia', backend: 'cuda', vram_gb: 32, usable: true }],
  };
  const q4OnlyNative = {
    available: true,
    hardware: hw,
    instances: [],
    jobs: [],
    engine: {
      usable: false,
      wrongMake: false,
      updateAvailable: { engine: '0.1.95' },
      shapes: [{ shape: 'q4_lite', usable: true, backend: 'cuda' }],
    },
    installed: {
      models: [{ model: 'qwen4-35b-a3b-compact', model_name: 'Qwen4 35B · Compact', ready: true }],
    },
  };
  const compactVersion = {
    id: 'qwen4-35b-a3b-compact',
    sourceFamily: 'qwen4-35b-a3b',
    model: 'Compact',
    download_gb: 21.4,
    qwen4: { build: 'Compact', mode: 'resident', backend: 'cuda', engine_exists: true, main_route: true, feasible: true },
  };
  const ggufVersion = {
    id: 'qwen4-35b-a3b-q4_k_m',
    sourceFamily: 'qwen4-35b-a3b',
    model: 'Q4_K_M',
    format: 'gguf',
    qwen4: { build: 'Q4_K_M', mode: 'resident', backend: 'cuda', engine_exists: true, main_route: true, feasible: true },
  };
  const entry = {
    id: compactVersion.id,
    family: { family: 'qwen4-35b-a3b', title: 'Qwen4 35B', sizes: [compactVersion] },
    version: compactVersion,
    saved: q4OnlyNative.installed.models[0],
  };

  assert.equal(shapeEngineUsable(q4OnlyNative, 'qwen4-35b-a3b'), true);
  assert.equal(loadUnavailable(compactVersion.id, q4OnlyNative, compactVersion), null);
  assert.equal(loadUnavailable(ggufVersion.id, q4OnlyNative, ggufVersion), null);
  assert.equal(libraryAction(entry, q4OnlyNative), 'load');
  assert.equal(entryNeedsEngine(entry, q4OnlyNative), false);
  assert.ok(savedLoad(entry, q4OnlyNative, false), 'savedLoad returns a valid load operation immediately');
  assert.equal(engineMissing(q4OnlyNative, 'qwen4-35b-a3b'), false, 'no yellow banner for Qwen4 when q4_lite is installed');
  assert.equal(engineUpdateOffered(q4OnlyNative), false, 'no generic engine update nag when only shape engines are installed');

  // Unrelated generic family still reports missing engine when generic engine is absent.
  const qwenEntry = {
    id: 'qwen-q4',
    family: { family: 'qwen', title: 'Qwen', sizes: [] },
    version: { id: 'qwen-q4', sourceFamily: 'qwen', model: 'q4' },
    saved: { model: 'qwen-q4', ready: true },
  };
  assert.equal(entryNeedsEngine(qwenEntry, q4OnlyNative), true);
  assert.equal(engineMissing(q4OnlyNative, 'qwen'), true);
});

test('Problem 3b: Engine stage works without policy_version=1 (no false 501), retries without --stage-engine, and UI surfaces errors cleanly', async t => {
  const sha = 'd'.repeat(64);
  const opCalls = [];
  const listing = {
    schema_version: 1,
    families: [{
      family: 'shape:q4_lite',
      shape: 'q4_lite',
      title: 'Qwen4-35B-A3B',
      engines: [{ version: '0.1.94', folder: '0.1.94-windows-x86_64-cuda-cuda13', active: true, fits: true, backend: 'cuda', bytes: 861_000_000 }],
    }],
    total_bytes: 861_000_000,
    serving: false,
  };
  const lib = createEngineLibrary({
    control: {
      engines: async () => listing,
      updateCheck: async () => ({
        engine: { status: 'install', offered: { version: '0.1.95', manifest_sha256: sha, backend: 'cuda' }, download_bytes: 600_000_000 },
        shape_engines: [],
      }),
    },
    native: {
      state: () => ({ instances: [], jobs: [], installed: { models: [] }, hardware: { gpus: [] } }),
      operation: async (kind, args) => { opCalls.push({ kind, args }); return { id: 'job-stage-1', kind, state: 'running' }; },
    },
    fetchReleases: null,
  });
  t.after(lib.close);

  const checked = await lib.act('check');
  assert.equal(checked.status, 200);
  assert.equal(checked.body.offers.length, 1);

  // Must NOT fail with 501 "Update Strata to manage engine versions." when real Control omits policy_version.
  const staged = await lib.act('stage', { family: 'qwen', identity: sha });
  assert.equal(staged.status, 200);
  assert.equal(staged.body.job.id, 'job-stage-1');
  assert.deepEqual(opCalls, [{ kind: 'update-engine', args: { wantEngine: true, family: 'qwen', expectedIdentity: sha } }]);

  // Version-policy `use` with an identity still requires policy_version === 1.
  const unsupportedUse = await lib.act('use', { family: 'qwen', folder: 'a', identity: sha, revision: 'rev', policy: 'keep' });
  assert.equal(unsupportedUse.status, 501);

  // Control runtime automatically retries without --stage-engine if Control CLI rejects the flag (exit 2).
  const cliCalls = [];
  const control = createControl({
    control: { dir: '/c', python: '/p', cli: '/c/strata.py' },
    env: {},
    run: async args => {
      cliCalls.push(args);
      if (args.includes('--stage-engine')) {
        return { code: 2, stderr: 'strata.py update: error: unrecognized arguments: --stage-engine', stdout: '' };
      }
      return { code: 0, json: { ok: true, engine: { status: 'installed' } } };
    },
  });
  const res = await control.update({ stageEngine: sha });
  assert.equal(res.ok, true);
  assert.equal(cliCalls.length, 2);
  assert.ok(cliCalls[0].includes('--stage-engine'));
  assert.ok(!cliCalls[1].includes('--stage-engine') && cliCalls[1].includes('--want-engine') && cliCalls[1].includes('--force'));

  // Native control populates job.progress and fails loudly if an explicit install ends as not-used/skipped.
  const nativeControl = read('server/native-control.mjs');
  assert.match(nativeControl, /job\.progress\s*=\s*\{/);
  assert.match(nativeControl, /No compatible engine package could be downloaded for this computer\./);

  // SettingsEngine and EngineRequiredDialog track real jobId and surface errors visibly.
  const settingsEngine = read('src/components/SettingsEngine.tsx');
  assert.match(settingsEngine, /activateAfter\.jobId/);
  assert.match(settingsEngine, /tracked\.error \|\| tracked\.summary \|\| tr\('Engine download failed\.'\)/);
  assert.match(settingsEngine, /if \(!list\?\.available \|\| autoChecked\.current/);
  const reqDialog = read('src/components/EngineRequiredDialog.tsx');
  assert.match(reqDialog, /downloadJobId/);
  assert.match(reqDialog, /wantEngine: true/);

  // Yellow banner links to Engines tab, not stale Review engine modal.
  const warn = read('src/components/EngineWarning.tsx');
  assert.match(warn, /tr\("Engines"\)/);
  assert.doesNotMatch(warn, /tr\("Review engine"\)/);
  const models = read('src/components/NativeModels.tsx');
  assert.match(models, /libraryWarningFamily/);
  assert.doesNotMatch(models, /openEngineReview\(true\)/);
});

test('Problem 4: Polished circular 1/2/3 rank badges and real memory fit (no Fit unknown)', async () => {
  const { versionSummaryText } = await loadTs('src/components/VersionPicker.tsx');
  const hw = { vram_gb: 32, ram_gb: 64, shared: false, gpu: { name: 'RTX 5090', vendor: 'nvidia', vram_gb: 32, usable: true } };
  const v = { id: 'qwen4-35b-a3b-compact', sourceFamily: 'qwen4-35b-a3b', model: 'Compact', download_gb: 21.4 };
  const summary = versionSummaryText(v, 'default', hw);
  assert.match(summary, /21\.4[\s\u00a0]+GB/);
  assert.match(summary, /Fits/);
  assert.doesNotMatch(summary, /Fit unknown/);

  const tightHw = { vram_gb: 8, ram_gb: 16, shared: false, gpu: { name: 'RTX 4060', vendor: 'nvidia', vram_gb: 8, usable: true } };
  const tightSummary = versionSummaryText({ ...v, download_gb: 48 }, 'default', tightHw);
  assert.match(tightSummary, /May run slower/);
  assert.doesNotMatch(tightSummary, /Fit unknown/);

  const picker = read('src/components/VersionPicker.tsx');
  assert.match(picker, /className="version-rank-badge" data-rank=\{rank\}/);
  assert.match(picker, /tr\('Top pick'\)/);
  const pickerCss = read('src/styles/model-version-picker.css');
  assert.match(pickerCss, /\.version-rank-badge\s*\{[^}]*border-radius:\s*var\(--st-r-pill\);/s);
  assert.match(pickerCss, /\.version-rank-badge\[data-rank='1'\]\s*\{/);
});

test('Problem 5: Right-sidebar glyph, top-bar fullscreen+toggle ordering, and per-chat Files scoping', () => {
  const sprite = read('public/icons/sprite.svg');
  assert.match(sprite, /<symbol id="i-panel-right"/);
  assert.match(sprite, /<symbol id="i-panel-right"[\s\S]*?<path d="M15 4V20"/);

  const ui = read('src/components/ui.tsx');
  assert.match(ui, /'panel-right'/);

  const toolbar = read('src/components/ChatToolbar.tsx');
  const chromeBlock = toolbar.slice(toolbar.indexOf('const chromeActions ='), toolbar.indexOf('return <header'));
  const menuIdx = chromeBlock.indexOf('ref={menuRef}');
  const expandIdx = chromeBlock.indexOf('chat-preview-expand');
  const toggleIdx = chromeBlock.indexOf('chat-preview-toggle');
  assert.ok(menuIdx > 0 && expandIdx > menuIdx && toggleIdx > expandIdx, 'top bar order: ... -> fullscreen -> right-sidebar toggle');
  assert.match(chromeBlock, /name="panel-right"/);
  // Preview sub-header should NOT duplicate toggle/expand buttons when titleBarSlot is active.
  const subHeader = toolbar.slice(toolbar.indexOf('className="chat-toolbar__previews"'), toolbar.indexOf('{agents && <Popover'));
  assert.match(subHeader, /!titleBarSlot && expanded/);

  const chat = read('src/screens/Chat.tsx');
  assert.match(chat, /sessionKey:\s*string/);
  assert.match(chat, /previewStore\.sessionKey === previewSessionKey \? previewStore\.items : \[\]/);
  const chatFiles = read('src/lib/chat-files.ts');
  assert.match(chatFiles, /p\.id\.startsWith\(`inline:\$\{sid\}:`\)/);
});

test('Problem 6: Performance decode chart renders one continuous connected curve and fill with zero gap breaks', async () => {
  const { plot } = await loadTs('src/components/ReplySpeedChart.tsx');
  const samples = [
    { ms: 1200, tps: 18 },
    { ms: 1600, tps: 34 },
    { ms: 5200, tps: 41, gap: true },
    { ms: 5600, tps: 39 },
    { ms: 11400, tps: 47, gap: true },
    { ms: 12000, tps: 44 },
  ];
  const g = plot(samples, 12000, 900);
  assert.ok(g, 'plot returns chart geometry');
  // Single continuous stroke path: exactly one 'M' move command (no disconnected slivers).
  const moveCommands = g.stroke.match(/M(?=[-\d.])/g) ?? [];
  assert.equal(moveCommands.length, 1, `expected 1 continuous stroke path, got ${moveCommands.length}: ${g.stroke}`);
  // Fill closes cleanly as a single polygon from first-token marker to last point.
  assert.equal((g.fill.match(/M(?=[-\d.])/g) ?? []).length, 1);
  assert.ok(g.fill.endsWith('Z'));
  assert.equal(g.marker, Math.round((900 / 12000) * 340 * 10) / 10);
});

test('Problem 7: Sidebar footer nav labels are optically vertically centered with their icons', () => {
  const navCss = read('src/styles/navigation.css');
  assert.match(navCss, /\.app \.nav__foot \.navitem\s*\{[^}]*line-height:\s*1\.2;/s);
  assert.match(navCss, /\.app \.nav__foot \.navitem \.navitem__text\s*\{[^}]*transform:\s*translateY\(1\.5px\);/s);
});
