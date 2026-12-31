import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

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

const CATALOG_FAMILIES = [
  {
    family: 'qwen4-35b-a3b',
    title: 'Qwen4-35B-A3B',
    about: '',
    experimental: false,
    images: true,
    sizes: [
      { id: 'qwen4-35b-a3b-compact', model: 'Compact', about: '', download_gb: 21.4, ram_needed_gb: 22, experts_gb: 18, on_this_pc: null, installed: true },
      { id: 'qwen4-35b-a3b-balanced', model: 'Balanced', about: '', download_gb: 26.8, ram_needed_gb: 28, experts_gb: 22, on_this_pc: null, installed: false },
    ],
  },
  {
    family: 'hy4-flash',
    title: 'Hy4.1-Flash',
    about: '',
    experimental: false,
    images: true,
    sizes: [
      { id: 'hy4-gsq-rco-q2_k_xl', model: 'GSQ-RCO-Q2_K_XL', about: '', download_gb: 58.9, ram_needed_gb: 60, experts_gb: 50, on_this_pc: null, installed: true },
    ],
  },
  {
    family: 'qwen',
    title: 'Qwen3.8-Flash-Next',
    about: '',
    experimental: false,
    images: true,
    sizes: [
      { id: 'iq3_s', model: 'IQ3_S', about: '', download_gb: 18.0, ram_needed_gb: 20, experts_gb: 15, on_this_pc: null, installed: true },
    ],
  },
];

test('Problem 1a: Local models are deduplicated by model ID and label, and display clean canonical names without raw quant/slug noise', async () => {
  const { pickerNativeModels } = await loadTs('src/lib/model-picker.ts');
  const { chatLocalModelDisplay } = await loadTs('src/lib/chat-model-display.ts');

  // Repro of img_01.png: instance label is "Qwen Qwen4-35B-A3B Compact", installed row is "qwen4-35b-a3b-compact"
  const installed = [
    { model: 'qwen4-35b-a3b-compact', model_name: 'qwen4-35b-a3b-compact', ready: true },
    { model: 'hy4-gsq-rco-q2_k_xl', model_name: 'hy4-gsq-rco-q2_k_xl', ready: true },
  ];
  const instances = [
    { id: 'inst-1', model: 'qwen4-35b-a3b-compact', apiModelId: 'qwen4-35b-a3b-compact', label: 'Qwen Qwen4-35B-A3B Compact', status: 'ready' },
  ];

  // Loaded model MUST NOT appear a second time in downloaded list.
  const unloaded = pickerNativeModels(installed, instances);
  assert.deepEqual(unloaded.map(m => m.model), ['hy4-gsq-rco-q2_k_xl']);

  // Error instances do NOT hide a downloaded model from switching.
  const withErrored = pickerNativeModels(installed, [{ ...instances[0], status: 'error' }]);
  assert.deepEqual(withErrored.map(m => m.model), ['qwen4-35b-a3b-compact', 'hy4-gsq-rco-q2_k_xl']);

  // Single quant of Qwen4 35B -> clean "Qwen4 35B" with NO quant subtitle.
  const singleDisplay = chatLocalModelDisplay(instances[0], CATALOG_FAMILIES, [...instances, ...unloaded]);
  assert.equal(singleDisplay.title, 'Qwen4 35B');
  assert.equal(singleDisplay.subtitle, null);

  // Even without catalog loaded, ugly raw label/slug resolves cleanly to "Qwen4 35B".
  const offlineDisplay = chatLocalModelDisplay({ model: 'qwen4-35b-a3b-compact', label: 'Qwen Qwen4-35B-A3B Compact' }, null, null);
  assert.equal(offlineDisplay.title, 'Qwen4 35B');
  assert.equal(offlineDisplay.subtitle, null);

  // When >1 quant of the same family is downloaded, quiet secondary quant subtitle appears.
  const multiLocal = [
    { model: 'qwen4-35b-a3b-compact', label: 'Qwen Qwen4-35B-A3B Compact' },
    { model: 'qwen4-35b-a3b-balanced', model_name: 'qwen4-35b-a3b-balanced' },
  ];
  const multiCompact = chatLocalModelDisplay(multiLocal[0], CATALOG_FAMILIES, multiLocal);
  const multiBalanced = chatLocalModelDisplay(multiLocal[1], CATALOG_FAMILIES, multiLocal);
  assert.equal(multiCompact.title, 'Qwen4 35B');
  assert.equal(multiCompact.subtitle, 'Compact');
  assert.equal(multiBalanced.title, 'Qwen4 35B');
  assert.equal(multiBalanced.subtitle, 'Balanced');

  // Hy4.1 Flash and Qwen3.8 Flash Next display clean canonical family names.
  assert.equal(chatLocalModelDisplay(installed[1], CATALOG_FAMILIES, installed).title, 'Hy4.1 Flash');
  assert.equal(chatLocalModelDisplay({ model: 'iq3_s', label: 'Qwen3.8-Flash-Next IQ3_S' }, CATALOG_FAMILIES, [{ model: 'iq3_s' }]).title, 'Qwen3.8 Flash Next');

  // Custom model keeps its user-given display_name.
  const custom = chatLocalModelDisplay({ model: 'custom-1', custom: true, display_name: 'My Fine-Tune' }, CATALOG_FAMILIES, []);
  assert.equal(custom.title, 'My Fine-Tune');
  assert.equal(custom.subtitle, null);

  // ChatModelPicker uses chooseDownloaded in-place (never unconditionally throwing user out to Models page).
  const pickerSrc = read('src/components/ChatModelPicker.tsx');
  assert.doesNotMatch(pickerSrc, /installedNative\.map\([\s\S]*?go\('models', m\.model\)/);
  assert.match(pickerSrc, /chooseDownloaded\(m, display\.title\)/);
  assert.match(pickerSrc, /chatLocalModelDisplay/);
});

test('Problem 1b: Live prefill progress and queued-behind-model state extract cleanly from Serve /metrics and feed Chat, Monitor & PerformancePanel', async () => {
  const { extractNativePrefill } = await loadTs('src/lib/live-prefill.ts');
  const { nativeMonitorData } = await loadTs('src/lib/native-monitor.ts');
  const now = 200_000;

  const readingInstance = {
    id: 'inst-q4',
    model: 'qwen4-35b-a3b-compact',
    label: 'Qwen Qwen4-35B-A3B Compact',
    status: 'ready',
    phase: 'reading',
    gpus: [0],
    context: 131072,
    loadedAt: new Date(now - 60_000).toISOString(),
    metrics: {
      time: now / 1000,
      live: {
        state: 'reading',
        prompt_tokens: 70144,
        prompt_read: 18432,
        prompt_total: 70144,
        prefill_tok_s_mean: 485.2,
        reused: 0,
        elapsed_s: 38.0,
        running: 2,
        waiting: 1,
        queued: 0,
        outside_slots: 1,
        slots: [{ slot: 0, state: 'reading', prompt_tokens: 70144, prompt_read: 18432, generated: 0 }],
      },
      engine: { max_context: 131072 },
      requests: [],
      totals: { requests: 0, prompt_tokens: 0, reused: 0, output_tokens: 0 },
    },
  };
  const native = { defaultId: 'inst-q4', instances: [readingInstance] };

  const chat1 = {
    id: 'chat-1',
    messages: [{ id: 'm1', role: 'assistant', content: '', at: new Date(now - 60_000).toISOString(), streaming: true, remoteModel: false }],
  };
  const chat2 = {
    id: 'chat-2',
    messages: [{ id: 'm2', role: 'assistant', content: '', at: new Date(now - 49_000).toISOString(), streaming: true, remoteModel: false }],
  };

  // Chat 1 (actively prefilling 70K prompt) gets live token counts, percentage, and prefill tok/s.
  const prefill1 = extractNativePrefill(native, chat1, [chat1, chat2], now);
  assert.equal(prefill1.kind, 'reading');
  assert.equal(prefill1.done, 18432);
  assert.equal(prefill1.total, 70144);
  assert.equal(prefill1.pct, 26);
  assert.equal(prefill1.tokPerSec, 485.2);

  // Chat 2 (opened while chat 1 is still prefilling) is cleanly detected as queued, NOT stalled.
  const prefill2 = extractNativePrefill(native, chat2, [chat1, chat2], now);
  assert.equal(prefill2.kind, 'queued');

  // Slot-only fallback: even if top-level prompt_read / prefill_tok_s_mean are null, slot_live + elapsed_s supply live feedback.
  const slotOnlyInstance = structuredClone(readingInstance);
  slotOnlyInstance.metrics.live.prompt_read = null;
  slotOnlyInstance.metrics.live.prompt_total = null;
  slotOnlyInstance.metrics.live.prefill_tok_s_mean = null;
  const fallbackPrefill = extractNativePrefill({ defaultId: 'inst-q4', instances: [slotOnlyInstance] }, chat1, [chat1], now);
  assert.equal(fallbackPrefill.kind, 'reading');
  assert.equal(fallbackPrefill.done, 18432);
  assert.equal(fallbackPrefill.total, 70144);
  assert.equal(fallbackPrefill.pct, 26);
  assert.ok(fallbackPrefill.tokPerSec > 400 && fallbackPrefill.tokPerSec < 550, `computed fallback prefill rate: ${fallbackPrefill.tokPerSec}`);

  // Monitor projection populates live prompt reading counts, percentage, and promptTps from slot fallback too.
  const mon = nativeMonitorData({ instances: [slotOnlyInstance], hardware: { gpus: [{ index: 0 }] } }, { memory: { totalGb: 64 }, gpus: [{ id: 'gpu0', index: 0, vramGb: 32 }] });
  assert.equal(mon.phase, 'reading');
  assert.equal(mon.prompt.done, 18432);
  assert.equal(mon.prompt.total, 70144);
  assert.ok(mon.prompt.pct > 25 && mon.prompt.pct < 27);
  assert.ok(mon.promptTps > 400);

  // TelemetryPopover reserves stall alert ONLY for genuine >90s mid-generation freezes after output started.
  const teleSrc = read('src/components/TelemetryPopover.tsx');
  assert.match(teleSrc, /hasReceivedOutput && !toolRunning && !prefillActive && silent >= 90/);
  assert.match(teleSrc, /Queued · waiting for model…/);
  const statusSrc = read('src/components/StatusLine.tsx');
  assert.match(statusSrc, /live-status__bar/);
  assert.match(statusSrc, /Queued · waiting for model…/);
  const perfSrc = read('src/components/PerformancePanel.tsx');
  assert.match(perfSrc, /perf-prefill-live/);
});

test('Problem 2: StageChecklist lives cleanly in-document (never floating over composer), formats concise single-line tool steps, and typography/inline code are refined', async () => {
  const { deriveStages, stageHeading, cleanStepTarget } = await loadTs('src/lib/stage-checklist.ts');

  // Clean step target strips full Windows/POSIX paths and URL protocols.
  assert.deepEqual(
    cleanStepTarget('C:\\Users\\AI-Server\\Downloads\\BlackwellDocumentation\\04-VERIFICATION-AND-BENCHMARK-GATES.md', 'file'),
    {
      display: '04-VERIFICATION-AND-BENCHMARK-GATES.md',
      full: 'C:\\Users\\AI-Server\\Downloads\\BlackwellDocumentation\\04-VERIFICATION-AND-BENCHMARK-GATES.md',
    },
  );
  assert.deepEqual(
    cleanStepTarget('https://ankit1057.github.io/sipllm-docs/j-q4k.html', 'url'),
    {
      display: 'ankit1057.github.io/sipllm-docs/j-q4k.html',
      full: 'https://ankit1057.github.io/sipllm-docs/j-q4k.html',
    },
  );

  // Multi-tool turn formats concise verbs + basenames + diff stats and calm "Worked for 1m 29s · 4 steps" heading.
  const tools = [
    { id: 't1', name: 'read', verb: 'Read a file', target: 'C:\\Users\\AI-Server\\Downloads\\BlackwellDocumentation\\04-VERIFICATION-AND-BENCHMARK-GATES.md', state: 'done', durationMs: 1200 },
    { id: 't2', name: 'grep', verb: 'Searched inside files', target: '3-tier|super-chunk|kSplit', state: 'done', durationMs: 800 },
    { id: 't3', name: 'web_fetch', verb: 'Opened a web page', target: 'https://ankit1057.github.io/sipllm-docs/j-q4k.html', state: 'done', durationMs: 7000 },
    { id: 't4', name: 'edit', verb: 'Edited a file', target: 'C:\\work\\ice-cathedral-ship.html', args: { old_string: 'a\nb', new_string: 'a\nb\nc\nd' }, state: 'done', durationMs: 3000 },
  ];
  const summary = deriveStages(tools, false);
  assert.equal(summary.items.length, 4);
  assert.equal(summary.items[0].verb, 'Read');
  assert.equal(summary.items[0].target, '04-VERIFICATION-AND-BENCHMARK-GATES.md');
  assert.equal(summary.items[0].fullTarget, 'C:\\Users\\AI-Server\\Downloads\\BlackwellDocumentation\\04-VERIFICATION-AND-BENCHMARK-GATES.md');
  assert.equal(summary.items[1].verb, 'Searched');
  assert.equal(summary.items[2].verb, 'Opened');
  assert.equal(summary.items[2].target, 'ankit1057.github.io/sipllm-docs/j-q4k.html');
  assert.equal(summary.items[3].verb, 'Edited');
  assert.equal(summary.items[3].target, 'ice-cathedral-ship.html');
  assert.equal(summary.items[3].added, 4);
  assert.equal(summary.items[3].removed, 2);

  assert.equal(stageHeading(summary, { streaming: false, durationMs: 89_000 }), 'Worked for 1m 29s · 4 steps');

  // StageChecklist is NO LONGER rendered inside composer__context (fixes img_07.png overlap bug).
  const chatSrc = read('src/screens/Chat.tsx');
  const composerCtxStart = chatSrc.indexOf('<div className="composer__context">');
  const composerCtxEnd = chatSrc.indexOf('<div className="st-composer"', composerCtxStart);
  assert.ok(composerCtxStart > 0 && composerCtxEnd > composerCtxStart);
  assert.doesNotMatch(chatSrc.slice(composerCtxStart, composerCtxEnd), /<StageChecklist\b/, 'StageChecklist must not float inside composer__context');

  // StageChecklist has no numbered "1. 2. 3." clutter and renders structured verb + target rows.
  const stageSrc = read('src/components/StageChecklist.tsx');
  assert.doesNotMatch(stageSrc, /stage-card__num/);
  assert.match(stageSrc, /stage-card__verb/);
  assert.match(stageSrc, /stage-card__target/);

  // Refined inline code and reading rhythm in chat-redesign.css.
  const chatCss = read('src/styles/chat-redesign.css');
  assert.match(chatCss, /--chat-width:\s*780px;/);
  assert.match(chatCss, /\.chatcol \.st-msg \.md-code\s*\{[^}]*border:\s*0;/s);
});
