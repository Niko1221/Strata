/** Comprehensive regression tests for all 18 v0.2.46 appreview2 UI/UX & Host fixes. */
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { createEngineLibrary } from '../server/engine-library.mjs';
import { expertCatalogFor } from '../server/expert-catalog.mjs';
import { connectionReasoningEfforts, connectionReasoningFormat } from '../server/agent/profile.mjs';

const read = (rel) => readFileSync(fileURLToPath(new URL(`../${rel}`, import.meta.url)), 'utf8').replace(/\r\n/g, '\n');
const exists = (rel) => existsSync(fileURLToPath(new URL(`../${rel}`, import.meta.url)));

async function loadTs(rel) {
  const out = await build({
    entryPoints: [fileURLToPath(new URL(`../${rel}`, import.meta.url))],
    bundle: true,
    write: false,
    platform: 'node',
    format: 'esm',
    loader: { '.css': 'empty', '.json': 'json' },
  });
  return import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
}

test('Problem 1: My models removes Needs attention warning banner, places Load left of Model settings, and wires Download & Load modal', () => {
  const lib = read('src/components/ModelLibrary.tsx');
  const dialog = read('src/components/EngineRequiredDialog.tsx');
  const models = read('src/components/NativeModels.tsx');

  assert.doesNotMatch(lib, /<Icon name="warning"[^>]*\/>\{tr\('Needs attention'\)\}/);
  const needsIdx = lib.indexOf('needsEngine ? <>');
  assert.ok(needsIdx > 0);
  const branch = lib.slice(needsIdx, lib.indexOf(': action === \'locate\'', needsIdx));
  assert.ok(branch.indexOf("tr('Load')") > 0 && branch.indexOf("tr('Model settings')") > branch.indexOf("tr('Load')"),
    'Load button appears directly to the left of Model settings');

  assert.match(dialog, /Download & Load/);
  assert.match(dialog, /Engine required/);
  assert.match(models, /<EngineRequiredDialog/);
});

test('Problem 2: Manage models rows display ModelLogo, Model Name, and grey outline quant · size pill', () => {
  const lib = read('src/components/ModelLibrary.tsx');
  const css = read('src/styles/annotation-fixes.css');
  const managed = lib.slice(lib.indexOf('export function ManagedVersions'));
  assert.match(managed, /<ModelLogo /);
  assert.match(managed, /className="native-manage-pill"/);
  assert.match(css, /\.native-manage-pill\s*\{[^}]*border:\s*1px solid/);
});

test('Problem 3 & 13.2: Edit button inside provider card has no circular/pill inner svg background', () => {
  const liquid = read('src/styles/liquid.css');
  assert.doesNotMatch(liquid, /\.provider-card svg\s*\{/);
  assert.match(liquid, /\.provider-card > svg\s*\{/);
});

test('Problem 4 & 5: Edit connection Models in chat card structure & compact 2-line Custom model API card with clean spacing', () => {
  const tsx = read('src/components/SettingsModels.tsx');
  const css = read('src/styles/settings-connections.css');
  assert.match(tsx, /className="provider-selected-list"/);
  assert.match(tsx, /Connect a custom or local OpenAI\/Anthropic server URL\./);
  assert.match(css, /\.provider-selected-list\s*\{/);
  assert.match(css, /\.provider-choice__custom\s*\{[^}]*margin-bottom:/);
  assert.match(css, /\.provider-choice__custom small\s*\{[^}]*white-space:\s*nowrap/);
});

test('Problems 6, 7 & 8: Brand SVGs, formatted NVIDIA · CUDA13 · size · MM/DD/YYYY metadata, inline Engines page with state buttons and no modal popup', async () => {
  for (const icon of ['nvidia-color.svg', 'amd-color.svg', 'intel-color.svg', 'apple.svg', 'meta-color.svg']) {
    assert.ok(exists(`public/icons/models/${icon}`), `brand SVG present: ${icon}`);
  }
  const engineList = await loadTs('src/lib/engine-list.ts');
  assert.equal(engineList.engineVendorKey('cuda'), 'nvidia');
  assert.equal(engineList.engineVendorKey('hip'), 'amd');
  assert.equal(engineList.engineVendorKey('sycl'), 'intel');
  assert.equal(engineList.engineVendorKey('metal'), 'apple');
  assert.equal(
    engineList.formatEngineMeta({ backend: 'cuda', variant: 'cuda13', bytes: 861_000_000, released_at: '2026-04-12T10:00:00Z' }, 'en'),
    'NVIDIA · CUDA13 · 861 MB · 04/12/2026',
  );
  assert.equal(
    engineList.formatEngineMeta({ backend: 'hip', variant: '', bytes: 512_000_000, released_at: null }, 'en'),
    'AMD · ROCM · 512 MB',
  );

  const lib = createEngineLibrary({
    control: {
      engines: async () => ({
        policy_version: 1,
        families: [{
          family: 'qwen',
          title: 'Qwen and other models',
          engines: [{ version: '0.1.94', folder: '0.1.94-win-cuda', identity: 'a'.repeat(64), active: true, fits: true, backend: 'cuda', variant: 'cuda13', bytes: 861_000_000 }],
        }],
        total_bytes: 861_000_000,
        serving: false,
      }),
    },
    native: { state: () => ({ instances: [], jobs: [], installed: { models: [] }, hardware: { gpus: [] } }) },
    fetchReleases: async () => [{
      tag_name: 'v0.1.94',
      published_at: '2026-04-12T12:00:00Z',
      assets: [
        { name: 'strata-engine-0.1.96-windows-x86_64-cuda-cuda13.zip', size: 880_000_000 },
        { name: 'strata-engine-0.1.95-windows-x86_64-cuda-cuda13.zip', size: 870_000_000 },
      ],
    }],
  });
  const inv = await lib.inventory();
  assert.equal(inv.status, 200);
  assert.equal(inv.body.families[0].engines[0].released_at, '2026-04-12T12:00:00Z');
  assert.equal(inv.body.families[0].recent_versions.length, 2);

  const page = read('src/components/SettingsEngine.tsx');
  assert.doesNotMatch(page, /openEngineReview/);
  assert.match(page, /<ModelLogo /);
  assert.match(page, /formatEngineMeta\(/);
  assert.match(page, /engine-icon-btn--delete/);
});

test('Problem 9 & 12: Discover exact 9-model order, clean titles, Meta logo, no Reads pictures, single-line memory & 7GB fit bands, no sliders, no hardware bar, My models badge', async () => {
  const cat = await loadTs('src/lib/native-catalog.ts');
  assert.deepEqual(cat.DISCOVER_MODEL_ORDER, [
    'qwen4-35b-a3b', 'qwen3.8', 'nemochonk', 'hy4-flash', 'deepseek41', 'glimmer', 'ling-3.2-air', 'inkling-2-mini', 'qwen3.6',
  ]);
  assert.deepEqual(cat.DISCOVER_MODEL_ORDER.map(id => cat.displayModelTitle(id)), [
    'Qwen4 35B', 'Qwen3.8 Flash Next', 'Mistral 5 NemoChonk Nano', 'Hy4.1 Flash',
    'DeepSeek V4.1 Flash 1214', 'Muse Glimmer 1.5', 'Ling 3.2 Air', 'Inkling 2 Mini', 'Qwen3.6 35B',
  ]);

  const logo = read('src/components/ModelLogo.tsx');
  assert.match(logo, /glimmer.*meta-color/);

  const discoverSrc = read('src/components/ModelDiscover.tsx');
  assert.doesNotMatch(discoverSrc, /model-discover__computer/);
  assert.doesNotMatch(discoverSrc, /<IconBtn name="sliders"/);
  assert.doesNotMatch(discoverSrc, /current\.images && <> · \{tr\('Reads pictures'\)\}/);

  const tabsSrc = read('src/components/ModelTabs.tsx');
  assert.match(tabsSrc, /model-tabs__badge/);
  assert.match(read('src/components/NativeModels.tsx'), /downloadedCount=\{downloadedCount\}/);

  // Check exact 7 GB fit-band math:
  // Total = 11.9 VRAM + 63.1 RAM = 75.0 GB
  const discover = await loadTs('src/components/ModelDiscover.tsx');
  const hw = { vram_gb: 11.9, ram_gb: 63.1, shared: false };
  assert.equal(discover.discoverFitStatus(20.9, hw), 'fits');     // 54.1 GB headroom > 7
  assert.equal(discover.discoverFitStatus(68.7, hw), 'likely');   // 6.3 GB headroom in [0, 7]
  assert.equal(discover.discoverFitStatus(75.0, hw), 'likely');   // 0 GB headroom in [0, 7]
  assert.equal(discover.discoverFitStatus(82.0, hw), 'slower');   // exceeds VRAM + RAM
  assert.equal(discover.discoverFitStatus(50, { vram_gb: 32, ram_gb: 64, shared: true }), 'fits'); // UMA doesn't double-count VRAM
  assert.equal(discover.discoverFitStatus(60, { vram_gb: 32, ram_gb: 64, shared: true }), 'likely');
  assert.equal(discover.discoverFitStatus(70, { vram_gb: 32, ram_gb: 64, shared: true }), 'slower');
});

test('Problem 10: VersionPicker removes footer strip and resolves curated Top-3 picks with 1/2/3 rank icons for all 9 families', async () => {
  const pickerSrc = read('src/components/VersionPicker.tsx');
  assert.doesNotMatch(pickerSrc, /Choosing a version won’t load or download it/);
  assert.doesNotMatch(pickerSrc, /className="version-foot"/);
  assert.match(pickerSrc, /function RankIcon/);

  const qp = await loadTs('src/lib/quant-picker.ts');
  assert.equal(Object.keys(qp.CURATED_TOP_PICKS).length, 9);
  assert.deepEqual(qp.CURATED_TOP_PICKS['qwen4-35b-a3b'].map(x => x.model), ['GSQ-RCO-Q4_K_S', 'UD-Q6_K_XL', 'GSQ-RCO-IQ3_S']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['qwen3.8'].map(x => `${x.sourceFamily}:${x.model}`), ['qwen:IQ3_S', 'unsloth:UD-Q4_K_XL', 'gyro:Gyro-S']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['nemochonk'].map(x => x.model), ['GSQ-RCO-IQ3_S', 'Ultra', 'GSQ-RCO-IQ2_XS']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['hy4-flash'].map(x => x.model), ['GSQ-RCO-Q3_K_S', 'Q4_K_M', 'GSQ-RCO-IQ2_XXS']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['deepseek41'].map(x => x.model), ['GSQ-RCO-IQ1_S', 'GSQ-RCO-IQ1_M', 'GSQ-RCO-IQ2_XXS']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['glimmer'].map(x => x.model), ['GSQ-RCO-IQ3_S', 'UD-Q4_K_XL', 'GSQ-RCO-IQ2_XS']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['ling-3.2-air'].map(x => x.model), ['SQ-96']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['inkling-2-mini'].map(x => x.model), ['UD-Q4_K_XL', 'SQ-20', 'GSQ-RCO-IQ3_S']);
  assert.deepEqual(qp.CURATED_TOP_PICKS['qwen3.6'].map(x => `${x.sourceFamily}:${x.model}`), ['qwen36:UD-Q4_K_XL', 'qwen36:Q8_0', 'ornith:Q6_K']);
});

test('Problem 11: Model settings segmented tabs have proper 36px height and Expert mode exposes full STRATA_ opt-ins + CLI args', () => {
  const css = read('src/styles/model-library.css');
  assert.match(css, /\.model-config-tabs \.st-btn--ghost\.st-btn--sm\s*\{[^}]*min-height:\s*36px/);

  const qwen4Cuda = expertCatalogFor({ arch: 'qwen4exp_q4_lite', model: 'qwen4-35b-a3b-gsq-rco-q4_k_s', backend: 'cuda' });
  assert.ok(qwen4Cuda.length > 100, `expected >100 real tunable flags for Qwen4 CUDA, got ${qwen4Cuda.length}`);
  assert.ok(qwen4Cuda.some(f => f.status === 'opt-in'));
  assert.ok(qwen4Cuda.some(f => f.status === 'default'));

  const settingsTsx = read('src/components/NativeSettings.tsx');
  assert.match(settingsTsx, /Engine flags/);
  assert.match(settingsTsx, /Extra engine arguments/);
  assert.match(settingsTsx, /Custom environment flag/);
});

test('Problem 13.1 & 18: Sidebar bottom-left model pill always opens Models page, and More menu Settings omits ellipsis and Ctrl , shortcut', () => {
  const sidebar = read('src/app/Sidebar.tsx');
  assert.doesNotMatch(sidebar, /if \(remoteChoice\) \{ setSettingsSection\('Models'\); go\('settings'\); \}/);
  assert.match(sidebar, /className="enginechip"[^>]*onClick=\{\(\) => go\('models'\)\}/);
  assert.doesNotMatch(sidebar, /\{tr\("Settings"\)\}…/);
  assert.doesNotMatch(sidebar, /more-shortcut/);
});

test('Problem 14: External API thinking mode selector is never locked and wires Anthropic/DeepSeek/OpenAI/Gemini cleanly', () => {
  const composer = read('src/components/ComposerControls.tsx');
  assert.doesNotMatch(composer, /disabled=\{apiOnlyDefault\}/);
  assert.match(composer, /remoteModel \? \['Default', \.\.\.baseEfforts\]/);

  assert.equal(connectionReasoningFormat({ protocol: 'anthropic' }), 'anthropic');
  assert.equal(connectionReasoningFormat({ protocol: 'openai-chat', provider: 'deepseek' }), 'deepseek');
  assert.equal(connectionReasoningFormat({ protocol: 'openai-chat', provider: 'google' }), 'google');
  assert.ok(connectionReasoningEfforts({ protocol: 'anthropic', kind: 'provider' }, { id: 'claude-sonnet-4' }, { explicit: true }));
  assert.ok(connectionReasoningEfforts({ protocol: 'openai-chat', provider: 'deepseek', kind: 'provider' }, { id: 'deepseek-chat' }, { explicit: true }));
  assert.ok(connectionReasoningEfforts({ protocol: 'openai-chat', provider: 'google', kind: 'provider' }, { id: 'gemini-2.5-pro' }, { explicit: true }));
  assert.equal(connectionReasoningEfforts({ protocol: 'openai-chat' }, { id: 'plain', reasoning: false }, { explicit: true }), null);
});

test('Problem 15: Blue focus outlines are replaced with neutral monochrome focus tokens', () => {
  const tokens = read('src/styles/kit/tokens.css');
  const liquid = read('src/styles/liquid.css');
  assert.doesNotMatch(tokens, /--st-focus:#405de6|--st-focus:#7b93ff/);
  assert.doesNotMatch(liquid, /--st-focus:\s*color-mix\(in srgb,\s*var\(--st-info\)/);
  assert.match(read('src/styles/annotation-fixes.css'), /button:focus:not\(:focus-visible\)/);
});

test('Problem 16: patchAssistant preserves updatedAt while streaming and bumps updatedAt only when a turn finishes', () => {
  const store = read('src/lib/store.ts');
  const start = store.indexOf('const patchAssistant =');
  const fn = store.slice(start, store.indexOf('const started =', start));
  assert.match(fn, /const finished = Boolean\(prev\.streaming\) && reply\.streaming === false;/);
  assert.match(fn, /return finished \? \{ \.\.\.s, updatedAt: isoNow\(\), messages \} : \{ \.\.\.s, messages \};/);
});

test('Problem 17: Unified borderless desktop chrome hosts brand + search + sidebar toggle top-left and portals chat ... + sidebar toggle left of Windows controls', () => {
  const titlebar = read('src/components/WindowTitleBar.tsx');
  const navCss = read('src/styles/navigation.css');
  assert.match(titlebar, /TitleBarChatSlot/);
  assert.match(titlebar, /window-titlebar__left/);
  assert.match(titlebar, /Search chats/);
  assert.match(titlebar, /window-titlebar__chat-actions/);
  assert.match(navCss, /-webkit-app-region:\s*drag/);
  assert.match(navCss, /-webkit-app-region:\s*no-drag/);
  assert.match(navCss, /\.app\[data-custom-chrome='true'\]\[data-layout='desktop'\] > \.nav > \.nav__top\s*\{\s*display:\s*none;/);
});
