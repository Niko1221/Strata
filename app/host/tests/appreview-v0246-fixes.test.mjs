/** Regression tests for all 12 v0.2.46 app-review UI/UX & Tauri window-chrome fixes. */
import './helpers/isolate-profile.mjs';
import test, { mock } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createAppUi } from '../server/app-ui.mjs';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { TurnProjector } from '../server/agent/events.mjs';

const read = (rel) => readFileSync(fileURLToPath(new URL(`../${rel}`, import.meta.url)), 'utf8').replace(/\r\n/g, '\n');

test('Problem 1: PerformancePanel removes Copy button, reorders Context directly below graph, and ReplySpeedChart uses headroom + Y-scale + prefill zone', () => {
  const panel = read('src/components/PerformancePanel.tsx');
  const chart = read('src/components/ReplySpeedChart.tsx');

  assert.doesNotMatch(panel, /CopyBenchmark|writeClipboardText|Copy performance summary/);
  const chartIdx = panel.indexOf('<ReplySpeedChart');
  const contextIdx = panel.indexOf('<Context ');
  const modelIdx = panel.indexOf('label="Model"');
  const inputIdx = panel.indexOf('label="Input tokens"');
  const outputIdx = panel.indexOf('label="Output tokens"');
  const detailsIdx = panel.indexOf('<ReplyDetails ');
  assert.ok(chartIdx > 0 && contextIdx > chartIdx && modelIdx > contextIdx && inputIdx > modelIdx && outputIdx > inputIdx && detailsIdx > outputIdx,
    'Order: graph -> Context -> Model -> Input tokens -> Output tokens -> Reply details');

  assert.match(chart, /speedScale\(peak \* 1\.3\)/);
  assert.match(chart, /className="perf-scale"/);
  assert.doesNotMatch(chart, /className="perf-prefill"/);
  assert.match(chart, /className="perf-guide"/);
});

test('Problem 1: live stats frames track rolling recent decode speed instead of flatlining at a 20-minute cumulative mean', () => {
  mock.timers.enable({ apis: ['Date'], now: 1_000_000 });
  try {
    const p = new TurnProjector({ startedAt: Date.now() });
    const emit = (text) => p.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a1', chunk: { type: 'text-delta', text } } });
    // Fast burst: 40 tokens over 1s (~40 tok/s)
    const fastRates = [];
    for (let i = 0; i < 40; i++) {
      mock.timers.tick(25);
      for (const f of emit('a')) if (f.type === 'stats') fastRates.push(f.tps);
    }
    // Slow phase: 10 tokens over 4s (~2.5 tok/s)
    const slowRates = [];
    for (let i = 0; i < 10; i++) {
      mock.timers.tick(400);
      for (const f of emit('b')) if (f.type === 'stats') slowRates.push(f.tps);
    }
    assert.ok(fastRates.length > 0 && slowRates.length > 0);
    assert.ok(fastRates.at(-1) >= 30, `expected fast window >= 30 tok/s, got ${fastRates.at(-1)}`);
    assert.ok(slowRates.at(-1) < 6, `expected slow window to drop < 6 tok/s instead of staying near cumulative mean, got ${slowRates.at(-1)}`);
  } finally {
    mock.timers.reset();
  }
});

test('Problems 2 & 9: inputs, dropdowns, and VersionPicker search drop harsh blue click outlines and overlapping double borders', () => {
  const liquid = read('src/styles/liquid.css');
  const appCss = read('src/styles/app.css');
  const vpCss = read('src/styles/model-version-picker.css');
  const vpTsx = read('src/components/VersionPicker.tsx');

  assert.match(liquid, /\.st-input:focus:not\(\.st-input--bare\)\s*\{[^}]*outline:\s*none;/);
  assert.doesNotMatch(liquid, /\.st-input:focus:not\(\.st-input--bare\)\s*\{[^}]*var\(--st-focus\)/);
  assert.doesNotMatch(appCss, /\.select__trigger\[aria-expanded='true'\]\s*\{[^}]*var\(--st-focus\)/);
  assert.match(vpTsx, /className="st-input st-input--bare"/);
  assert.doesNotMatch(vpCss, /\.version-search:focus-within\s*\{[^}]*var\(--st-focus\)/);
});

test('Problem 3: Sidebar removes hotkey hints, moves Search chats icon left of collapse, refines Update available without version, and adds What’s new modal buttons', () => {
  const sidebar = read('src/app/Sidebar.tsx');
  const updateCard = read('src/components/SidebarUpdateCard.tsx');
  const updateModal = read('src/components/AppUpdateReview.tsx');

  const navTop = sidebar.slice(sidebar.indexOf('<div className="nav__top">'), sidebar.indexOf('<div className="nav__scroll">'));
  const searchPos = navTop.indexOf('nav-search-open');
  const collapsePos = navTop.indexOf("tr('Hide sidebar')");
  assert.ok(searchPos > 0 && collapsePos > searchPos, 'Search chats icon sits immediately left of Hide sidebar in nav__top');

  const navScroll = sidebar.slice(sidebar.indexOf('<div className="nav__scroll">'), sidebar.indexOf('<div className="nav__foot">'));
  assert.doesNotMatch(navScroll, /<kbd/, 'no hotkey shortcut badges in sidebar scroll');
  assert.doesNotMatch(navScroll, /nav-search-open/, 'full-width Search chats row removed from nav__scroll');

  assert.doesNotMatch(updateCard, /nav-update-btn__ver|versionBadge/, 'version number removed from Update available card');
  assert.match(updateCard, /nav-update-btn__pulse/, 'animated pulse cue present');

  assert.match(updateModal, /What’s new/);
  assert.match(updateModal, /Go back/);
  assert.match(updateModal, /Later/);
  assert.match(updateModal, /Confirm update/);
});

test('Problem 4: Chat toolbar keeps clean tok/s pill in header and portals ... + sidebar toggle into unified desktop chrome', () => {
  const telemetry = read('src/components/TelemetryPopover.tsx');
  const toolbar = read('src/components/ChatToolbar.tsx');

  assert.doesNotMatch(telemetry, /<Icon name="panel"/, 'speed pill has no sidebar icon inside');
  assert.doesNotMatch(telemetry, /header-speed-last/, 'speed pill shows clean "281 tok/s" without "Last" prefix');

  const actionsDef = toolbar.slice(toolbar.indexOf('const chromeActions ='), toolbar.indexOf('return <header'));
  const menuIdx = actionsDef.indexOf('ref={menuRef}');
  const panelIdx = actionsDef.indexOf('chat-preview-toggle');
  assert.ok(menuIdx > 0 && panelIdx > menuIdx, 'Order: ... -> sidebar icon');
  const conv = toolbar.slice(toolbar.indexOf('className="chat-toolbar__conversation"'), toolbar.indexOf('previews ?'));
  assert.ok(conv.includes('<HeaderContextMeter'), 'tok/s pill stays in chat header');
  assert.ok(conv.includes('createPortal(chromeActions, titleBarSlot)'), 'portals ... and sidebar toggle into unified titlebar');
  assert.doesNotMatch(conv, /chat-files-button/, 'Files moved out of toolbar into ... dropdown');

  const menuBlock = toolbar.slice(toolbar.indexOf('<FloatingMenu anchor={menuRef.current}'), toolbar.indexOf('</FloatingMenu>'));
  assert.match(menuBlock, /Files/);
  assert.match(menuBlock, /Response settings/);
  assert.match(menuBlock, /Download session log/);
  for (const removed of ['Update available', 'Usage dashboard', 'Project folder', 'Use the default folder']) {
    assert.doesNotMatch(menuBlock, new RegExp(removed));
  }
});

test('Problem 5: Custom integrated top window chrome activates only in desktop window mode with STRATA_CUSTOM_CHROME=1 and validates actions', async () => {
  const actions = [];
  const winUi = createAppUi({
    env: { STRATA_UI_MODE: 'window', STRATA_CUSTOM_CHROME: '1', STRATA_UI_PLATFORM: 'win32' },
    createUpdater: () => ({
      windowState: async () => ({ available: true, maximized: false }),
      windowAction: async (action) => { actions.push(action); return { ok: true, maximized: action === 'toggle-maximize' }; },
    }),
  });
  assert.equal(winUi.state().customChrome, true);
  assert.equal(winUi.state().platform, 'win32');
  assert.deepEqual(await winUi.windowState(), { available: true, maximized: false });
  assert.equal((await winUi.windowAction('toggle-maximize')).maximized, true);
  assert.equal((await winUi.windowAction('drag')).ok, true);
  assert.equal((await winUi.windowAction('minimize')).ok, true);
  assert.equal((await winUi.windowAction('close')).ok, true);
  assert.equal((await winUi.windowAction('eval')).status, 400);
  assert.deepEqual(actions, ['toggle-maximize', 'drag', 'minimize', 'close']);

  const browserUi = createAppUi({ env: { STRATA_UI_MODE: 'browser', STRATA_CUSTOM_CHROME: '1' }, createUpdater: () => null });
  assert.ok(!browserUi.state().customChrome);
  const linuxUi = createAppUi({ env: { STRATA_UI_MODE: 'window', STRATA_UI_PLATFORM: 'linux' }, createUpdater: () => null });
  assert.ok(!linuxUi.state().customChrome);

  const mainRs = read('../desktop/src-tauri/src/main.rs');
  assert.match(mainRs, /decorations\(false\)\.shadow\(true\)/);
  assert.match(mainRs, /TitleBarStyle::Overlay\)\.hidden_title\(true\)/);
  assert.match(mainRs, /STRATA_CUSTOM_CHROME/);
  const titlebar = read('src/components/WindowTitleBar.tsx');
  assert.match(titlebar, /data-tauri-drag-region/);
  assert.match(titlebar, /toggle-maximize/);
});

test('Problem 6: Model switcher cleanly separates Local & Cloud models and collapses sections with > 2 items', () => {
  const picker = read('src/components/ChatModelPicker.tsx');
  assert.match(picker, /const COLLAPSE_THRESHOLD = 2;/);
  assert.match(picker, /label="Local models"[^>]*collapsible=\{localTotal > COLLAPSE_THRESHOLD\}/);
  assert.match(picker, /label="Cloud models"[^>]*collapsible=\{cloudModels\.length > COLLAPSE_THRESHOLD\}/);
  assert.doesNotMatch(picker, /Downloaded, not loaded\. Open Models to load it\./);
});

test('Problem 7: Monitor removes "Includes all apps on this device" and places All GPUs then Export diagnostics on the right', () => {
  const monitor = read('src/screens/Monitor.tsx');
  assert.doesNotMatch(monitor, /Includes all apps on this device/);
  const head = monitor.slice(monitor.indexOf('className="mon-row mon-system-head"'), monitor.indexOf('className="monitor-metrics"'));
  const gpuIdx = head.indexOf("tr('All GPUs ({0})'");
  const diagIdx = head.indexOf("tr('Export diagnostics')");
  assert.ok(gpuIdx > 0 && diagIdx > gpuIdx, 'All GPUs dropdown appears to the left of Export diagnostics button');
});

test('Problems 8 & 10: No raw CLI engine notice leaks, Hide dismiss works, and Discover never nags before a model is downloaded', async () => {
  const built = await build({ entryPoints: [fileURLToPath(new URL('../src/lib/model-pick.ts', import.meta.url))], bundle: true, write: false, platform: 'node', format: 'esm' });
  const { loadUnavailable } = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

  const msg = loadUnavailable('qwen-q4', {
    hardware: { engine_vendor: 'nvidia', gpus: [{ index: 0, name: 'RTX 5090', vendor: 'nvidia', backend: 'cuda', vram_gb: 32, usable: true }] },
    engine: { usable: false, notice: 'No engine for this PC was found in C:\\secret\\components: run strata update --want-engine' },
    installed: { models: [] },
  });
  assert.equal(msg, 'Install a compatible engine to load this model.');
  assert.doesNotMatch(msg, /strata update|C:\\/);

  const models = read('src/components/NativeModels.tsx');
  assert.match(models, /installed\?\.ready \? <EngineWarning/);
  assert.match(models, /view === 'library' && readyIds\.size > 0 \? <EngineWarning/);
  const updateCard = read('src/components/EngineUpdateCard.tsx');
  assert.match(updateCard, /tr\('Hide'\)/);
});

test('Problem 11: Engine library allows downloading an offered engine for an uninstalled family, and UI shows installed engines + past/available dropdown + delete/download', async () => {
  const sha = 'a'.repeat(64);
  let staged = null;
  const lib = createEngineLibrary({
    control: {
      engines: async () => ({ policy_version: 1, families: [{ family: 'shape:q4_lite', shape: 'q4_lite', title: null, engines: [{ version: '0.1.95', folder: '0.1.95-win-cuda', identity: 'b'.repeat(64), active: true, fits: true, backend: 'cuda', bytes: 500_000_000 }] }], total_bytes: 500_000_000, serving: false }),
      updateCheck: async () => ({ engine: { status: 'install', offered: { version: '0.1.96', manifest_sha256: sha }, download_bytes: 400_000_000 }, shape_engines: [] }),
    },
    native: {
      state: () => ({ instances: [], jobs: [], installed: { models: [] }, hardware: { gpus: [] } }),
      operation: async (kind, args) => { staged = { kind, args }; return { id: 'job-1', kind, state: 'running' }; },
    },
  });
  const checked = await lib.act('check', {});
  assert.equal(checked.status, 200);
  assert.equal(checked.body.offers.length, 1);
  assert.equal(checked.body.offers[0].family, 'qwen');

  const res = await lib.act('stage', { family: 'qwen', identity: sha });
  assert.equal(res.status, 200, 'can stage offered generic engine even when only a shape engine is installed');
  assert.deepEqual(staged, { kind: 'update-engine', args: { stageEngine: sha } });

  const page = read('src/components/SettingsEngine.tsx');
  assert.match(page, /engine-version-list/);
  assert.match(page, /engine-icon-btn/);
  assert.match(page, /Available to download/);
  assert.doesNotMatch(page, /openEngineReview/);
});

test('Problem 12: Chat removes external API destination banner and panel icon inside inline ReplyStats', () => {
  const chat = read('src/screens/Chat.tsx');
  assert.doesNotMatch(chat, /composer-destination|Messages and included files go to/);
  const stats = chat.slice(chat.indexOf('function ReplyStats('), chat.indexOf('function SentQuotes('));
  assert.doesNotMatch(stats, /<Icon name="panel"/, 'inline metrics summary has no sidebar icon');
});
