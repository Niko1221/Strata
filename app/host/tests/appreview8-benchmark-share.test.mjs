import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { transform } from 'esbuild';
import {
  BENCHMARK_STAGES,
  DEFAULT_WRITE_BUDGET_MS,
  benchmarkFilename,
  cleanModelName,
  filler,
  normalizeBenchmarkReport,
  prefillText,
  resolveActiveHardware,
  runFourStageBenchmark,
  sanitizeBenchmarkForCard,
  stagePayload,
} from '../server/benchmark.mjs';
import { detect as detectHostHardware } from '../server/hardware.mjs';
import { findCardsBinary, renderBenchmarkCard } from '../server/benchmark-cards.mjs';
import { saveSnapshot, sanitizeSnapshotFilename } from '../server/snapshot.mjs';
import { createNativeControl } from '../server/native-control.mjs';
import { controlEnvironment, createControl, readDownloadSourceConfig } from '../server/control-runtime.mjs';
import { checkInstallConsent, existingResumeBytes, installReview } from '../server/install-review.mjs';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';
import {
  CONTROL_AND_ENGINE_UPDATED,
  CONTROL_UPDATED,
  CONTROL_UPDATED_DOWNLOADING_ENGINE,
  CONTROL_UPDATED_ENGINE_PENDING,
} from '../server/update-messages.mjs';

const ROOT = mkdtempSync(join(tmpdir(), 'strata-appreview8-'));
process.on('exit', () => { try { rmSync(ROOT, { recursive: true, force: true }); } catch { /* best effort */ } });

const readSrc = rel => readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8');

function sseStream(events, delayMs = 0) {
  const encoder = new TextEncoder();
  return new ReadableStream({
    async start(controller) {
      for (const ev of events) {
        if (delayMs > 0) await new Promise(r => setTimeout(r, delayMs));
        const chunk = typeof ev === 'string' ? ev : `data: ${JSON.stringify(ev)}\n\n`;
        controller.enqueue(encoder.encode(chunk));
      }
      controller.enqueue(encoder.encode('data: [DONE]\n\n'));
      controller.close();
    },
  });
}

// ---------------------------------------------------------------------------
// Part 1: Monitor Share Snapshot Redesign
// ---------------------------------------------------------------------------

test('Part 1: SnapshotDialog removes Copy summary, Copy image, Open draft on image snapshots and exposes Save Image, Share to X, Share to Reddit', () => {
  const src = readSrc('src/components/SnapshotDialog.tsx');
  assert.doesNotMatch(src, /Copy summary/);
  assert.doesNotMatch(src, /Copy image/);
  assert.doesNotMatch(src, /Open draft/);
  assert.doesNotMatch(src, /Save PNG/);
  assert.match(src, /tr\('Save Image'\)/);
  assert.match(src, /tr\('Share to X'\)/);
  assert.match(src, /tr\('Share to Reddit'\)/);
  assert.match(src, /icon=\{copied === 'x' \? 'check' : 'social-x'\}/);
  assert.match(src, /icon=\{copied === 'reddit' \? 'check' : 'reddit'\}/);
  // Diagnostics mode stays intact
  assert.match(src, /tr\('Copy text'\)/);
  assert.match(src, /tr\('Save text'\)/);
});

test('Part 1: social-share copies PNG to clipboard, opens X/Reddit compose URLs, and falls back to saving on clipboard failure', async () => {
  const raw = readSrc('src/lib/social-share.ts')
    .replace("import { tr } from './i18n';", 'const tr = (s: string) => s;')
    .replace("import { openExternal } from './open-external';", 'const openExternal = async () => {};');
  const { code } = await transform(raw, { loader: 'ts', format: 'esm' });
  const mod = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

  assert.equal(mod.buildXShareUrl('hello world'), 'https://x.com/intent/tweet?text=hello%20world');
  assert.equal(mod.buildRedditShareUrl('Strata 345 tok/s'), 'https://www.reddit.com/submit?type=IMAGE&title=Strata%20345%20tok%2Fs');

  const blob = new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' });
  const opened = [];
  const resX = await mod.shareImageToSocial({
    target: 'x',
    blob,
    text: 'Strata · 345 tok/s',
    title: 'Strata',
    saveFallback: async () => false,
    copyBlob: async () => true,
    openUrl: async u => { opened.push(u); },
  });
  assert.equal(resX.copied, true);
  assert.equal(resX.notice, 'Image copied — press Ctrl+V (⌘V on Mac) to attach it in X');
  assert.equal(opened.length, 1);
  assert.match(opened[0], /^https:\/\/x\.com\/intent\/tweet\?text=/);

  const resReddit = await mod.shareImageToSocial({
    target: 'reddit',
    blob,
    text: 'Strata · 345 tok/s',
    title: 'Strata Benchmark',
    saveFallback: async () => false,
    copyBlob: async () => true,
    openUrl: async u => { opened.push(u); },
  });
  assert.equal(resReddit.copied, true);
  assert.equal(resReddit.notice, 'Image copied — press Ctrl+V (⌘V on Mac) to attach it in Reddit');
  assert.match(opened[1], /^https:\/\/www\.reddit\.com\/submit\?type=IMAGE&title=/);

  // Fallback to saving when clipboard image write fails
  let savedCount = 0;
  const fallback = await mod.shareImageToSocial({
    target: 'x',
    blob,
    text: 'Strata',
    title: 'Strata',
    saveFallback: async () => { savedCount++; return true; },
    copyBlob: async () => false,
    openUrl: async u => { opened.push(u); },
  });
  assert.equal(fallback.copied, false);
  assert.equal(fallback.saved, true);
  assert.equal(savedCount, 1);
  assert.equal(fallback.notice, 'Image saved — attach it in X');
});

test('Part 1 & 2: snapshot.mjs supports custom benchmark filenames without Monitor and blocks path traversal', async () => {
  assert.equal(sanitizeSnapshotFilename('Strata-Benchmark-Qwen4-2026-12-28.png'), 'Strata-Benchmark-Qwen4-2026-12-28.png');
  assert.doesNotMatch(sanitizeSnapshotFilename('../../evil.png'), /evil|\.\./);
  const minimalPng = Buffer.from([
    137, 80, 78, 71, 13, 10, 26, 10,
    0, 0, 0, 13, 73, 72, 68, 82,
    0, 0, 0, 1, 0, 0, 0, 1,
  ]);
  const dataUrl = 'data:image/png;base64,' + minimalPng.toString('base64');
  let capturedCmd = '';
  const saved = await saveSnapshot(dataUrl, {
    filename: 'Strata-Benchmark-Qwen4-2026-12-28.png',
    title: 'Save Benchmark card',
    platform: 'linux',
    run: async (cmd, args) => {
      capturedCmd = `${cmd} ${args.join(' ')}`;
      return { stdout: '/tmp/Strata-Benchmark-Qwen4-2026-12-28.png\n' };
    },
    write: async () => {},
  });
  assert.equal(saved.saved, true);
  assert.equal(saved.name, 'Strata-Benchmark-Qwen4-2026-12-28.png');
  assert.match(capturedCmd, /Save Benchmark card/);
  assert.match(capturedCmd, /Strata-Benchmark-Qwen4-2026-12-28\.png/);
  assert.doesNotMatch(capturedCmd, /Monitor/);
});

// ---------------------------------------------------------------------------
// Part 2: Benchmark 4-Stage Streaming, Prompts, Filler SHA-256, Cards Renderer
// ---------------------------------------------------------------------------

test('Part 2: filler() matches bench.rs exactly (32,700 chars and exact SHA-256)', () => {
  const text = filler();
  assert.equal(text.length, 32_700);
  const sha = createHash('sha256').update(text).digest('hex');
  assert.equal(sha, 'ce2ee52182e24b6a7297421ba346f74c7f40194f36ac7e016ecbadac2811cef3');
});

test('Part 2: stagePayload turns thinking OFF per model family, uses exact settings, and shortens prefill on small context', () => {
  assert.deepEqual(BENCHMARK_STAGES.map(s => s.id), ['conv', 'struct', 'prose', 'prefill']);
  // Default has NO mid-stream abort so strata-serve always returns exact engine timings.
  assert.equal(DEFAULT_WRITE_BUDGET_MS, 0);

  const qwen = stagePayload('struct', { apiModelId: 'qwen4', arch: 'qwen4_35b' });
  assert.equal(qwen.payload.max_tokens, 2048);
  assert.equal(qwen.payload.temperature, 0);
  assert.equal(qwen.payload.presence_penalty, 0);
  assert.equal(qwen.payload.stream, true);
  assert.equal(qwen.payload.enable_thinking, false);
  assert.equal(qwen.payload.reasoning_effort, 'none');
  assert.deepEqual(qwen.payload.chat_template_kwargs, { enable_thinking: false });
  // Structured JSON prompt must be drafter-friendly (no id*7 arithmetic or alternating logic)
  const structPrompt = qwen.payload.messages[0].content;
  assert.match(structPrompt, /JSON array of 200 objects/);
  assert.match(structPrompt, /"status"/);
  assert.match(structPrompt, /"region"/);
  assert.match(structPrompt, /"enabled"/);
  assert.doesNotMatch(structPrompt, /id\*7|even|cycle alpha/i);

  // Real Qwen4 instance uses reasoning_effort: 'off' + enable_thinking: false
  const qwen4Real = stagePayload('struct', { model: 'qwen4-35b-a3b-compact', apiModelId: 'Qwen4-35B-A3B', arch: 'qwen4exp_q4_lite' });
  assert.equal(qwen4Real.payload.reasoning_effort, 'off');
  assert.equal(qwen4Real.payload.enable_thinking, false);
  assert.deepEqual(qwen4Real.payload.chat_template_kwargs, { enable_thinking: false });

  const glimmer = stagePayload('conv', { apiModelId: 'muse-glimmer-1.5-30b', arch: 'muse-glimmer' });
  assert.equal(glimmer.payload.reasoning_effort, 'low');
  assert.equal(glimmer.payload.max_tokens, 1200);
  assert.equal(glimmer.payload.temperature, 0.6);

  const dsv41 = stagePayload('prose', { apiModelId: 'deepseek-v4.1-flash', arch: 'deepseek41' });
  assert.equal(dsv41.payload.reasoning_effort, 'none');
  assert.equal(dsv41.payload.max_tokens, 1200);

  const hy4 = stagePayload('prefill', { apiModelId: 'hy4.1-flash', arch: 'hy4-flash' }, { maxContext: 4096, now: () => 1700000001234 });
  assert.equal(hy4.payload.reasoning_effort, 'none');
  assert.equal(hy4.payload.max_tokens, 32);
  assert.equal(hy4.shortened, true);
  assert.ok(hy4.estimatedPromptTokens < 4096 && hy4.estimatedPromptTokens >= 512);
  assert.match(hy4.payload.messages[0].content, /^Document 1700000001234:\n/);

  const fullPrefill = prefillText(131072, () => 1700000009999);
  assert.equal(fullPrefill.shortened, false);
  assert.ok(fullPrefill.prompt.includes(filler()));
});

test('Part 2: 4-stage streaming benchmark handles fast engine timings, slow (~4 tok/s) time-cap, missing timings, small context, and Stop without clobbering last good result', async () => {
  const instance = {
    id: 'inst-1',
    model: 'qwen4-35b-a3b-compact',
    apiModelId: 'Qwen4-35B-A3B',
    label: 'Qwen4 35B',
    arch: 'qwen4_35b',
    port: 18500,
    key: 'secret-token-should-never-appear',
    gpus: [0],
    context: 131072,
    engineVersion: '0.2.46',
  };
  const nativeHardware = {
    ram_gb: 96,
    gpus: [
      { index: 0, name: 'NVIDIA GeForce RTX 5090', vram_gb: 32, usable: true },
      { index: 1, name: 'NVIDIA GeForce RTX 4060', vram_gb: 8, usable: true },
    ],
  };
  const hostHardware = {
    cpu: { model: 'AMD Ryzen 9 9950X 16-Core Processor' },
    memory: { totalGb: 96 },
  };

  // 1) Fast run with engine timings (only GPU 0 used!)
  let callIndex = 0;
  const speeds = [133.4, 344.9, 63.6, 2417];
  const progressEvents = [];
  const fast = await runFourStageBenchmark({
    instance,
    nativeHardware,
    hostHardware,
    onProgress: p => progressEvents.push(p),
    fetcher: async () => {
      const idx = callIndex++;
      const isPrefill = idx === 3;
      const body = sseStream([
        { choices: [{ index: 0, delta: { content: 'Hello ' } }] },
        { choices: [{ index: 0, delta: { content: 'world' }, finish_reason: 'stop' }] },
        {
          usage: { prompt_tokens: isPrefill ? 16210 : 40, completion_tokens: isPrefill ? 20 : 200 },
          timings: isPrefill
            ? { prompt_n: 16210, prompt_per_second: speeds[idx], predicted_n: 20, predicted_per_second: 110 }
            : { prompt_n: 40, prompt_per_second: 1800, predicted_n: 200, predicted_per_second: speeds[idx] },
        },
      ]);
      return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } });
    },
  });
  assert.equal(fast.rows.conv.tps, 133.4);
  assert.equal(fast.rows.struct.tps, 344.9);
  assert.equal(fast.rows.prose.tps, 63.6);
  assert.equal(fast.rows.prefill.tps, 2417);
  assert.equal(fast.rows.prefill.n, 16210);
  assert.equal(fast.rows.conv.est, undefined);
  assert.equal(fast.gpu, 'NVIDIA GeForce RTX 5090');
  assert.equal(fast.memory, '32 GB');
  assert.equal(fast.ram, '96 GB');
  assert.equal(fast.build, 'v0.2.46');
  assert.ok(fast.seed > 0);
  assert.ok(progressEvents.length >= 4);
  assert.ok(!JSON.stringify(fast).includes('secret-token'));

  // 2) Slow (~4 tok/s) time-capped writing stages + missing timings -> est: true, finishes quickly
  const t0 = Date.now();
  const slow = await runFourStageBenchmark({
    instance: { ...instance, context: 4096 },
    nativeHardware,
    hostHardware,
    stageBudgetMs: 140,
    fetcher: async (_url, opts) => {
      const stream = new ReadableStream({
        async start(controller) {
          const enc = new TextEncoder();
          for (let i = 0; i < 40; i++) {
            if (opts.signal?.aborted) break;
            controller.enqueue(enc.encode(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: 'tok ' } }] })}\n\n`));
            await new Promise(r => setTimeout(r, 25));
          }
          if (!opts.signal?.aborted) {
            controller.enqueue(enc.encode('data: [DONE]\n\n'));
            try { controller.close(); } catch { /* aborted */ }
          }
        },
      });
      return new Response(stream, { status: 200, headers: { 'content-type': 'text/event-stream' } });
    },
  });
  assert.ok(Date.now() - t0 < 5000, 'time-capped slow benchmark finishes rapidly');
  assert.equal(slow.rows.conv.est, true);
  assert.ok(slow.rows.conv.tps > 0);
  assert.equal(slow.rows.struct.est, true);
  assert.equal(slow.rows.prose.est, true);
  assert.ok(slow.rows.prefill.n > 0 && slow.rows.prefill.n < 4096, `small context prefill.n=${slow.rows.prefill.n}`);
  assert.equal(slow.rows.prefill.est, true);

  // 3) Stop mid-benchmark via AbortController -> rejects cleanly as cancelled
  const ac = new AbortController();
  await assert.rejects(() => runFourStageBenchmark({
    instance,
    signal: ac.signal,
    fetcher: async (_url, opts) => {
      setTimeout(() => ac.abort(), 30);
      return new Response(new ReadableStream({
        start() {
          opts.signal.addEventListener('abort', () => {});
        },
      }), { status: 200, headers: { 'content-type': 'text/event-stream' } });
    },
  }), err => err.cancelled === true || err.name === 'AbortError');
});

test('Part 2: native-control benchmark() preserves last good result on Stop, refuses busy model, keeps legacy format, and keeps quick 200-token tune benchmark intact', async () => {
  // 1) Legacy native-benchmark.json normalizes cleanly
  const legacyDir = mkdtempSync(join(ROOT, 'nc-legacy-'));
  writeFileSync(join(legacyDir, 'native-benchmark.json'), JSON.stringify({
    summary: 'Measured benchmark complete.',
    at: '2026-12-20T00:00:00.000Z',
    model: 'OldModel',
    outputTps: 88.5,
    promptTps: 1200,
  }));
  const legacyNorm = normalizeBenchmarkReport(JSON.parse(readFileSync(join(legacyDir, 'native-benchmark.json'), 'utf8')));
  assert.equal(legacyNorm.legacy, true);
  assert.equal(legacyNorm.rows.conv.tps, 88.5);
  assert.equal(legacyNorm.rows.prefill.tps, 1200);

  // 2) Full nativeFixture lifecycle: load -> 4-stage benchmark -> busy refusal -> Stop preserves previous good result -> quick 200-token mode
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const loadJob = await finishJob(f.control, f.control.operation('load', { model: 'iq2_xs', gpus: [0] }).id);
    assert.equal(loadJob.state, 'done', loadJob.error);
    const instanceId = loadJob.result.instanceId;

    // 4-stage benchmark succeeds and persists native-benchmark.json (fixture returns 41 decode / 1000 prefill)
    const benchJob = await finishJob(f.control, f.control.operation('benchmark', { instanceId }).id);
    assert.equal(benchJob.state, 'done', benchJob.error);
    const savedGood = f.control.benchmarkReport();
    assert.equal(savedGood.rows.conv.tps, 41);
    assert.equal(savedGood.rows.struct.tps, 41);
    assert.equal(savedGood.rows.prose.tps, 41);
    assert.equal(savedGood.rows.prefill.tps, 1000);
    assert.equal(savedGood.gpu, 'NVIDIA RTX 4090');
    assert.equal(savedGood.memory, '24 GB');
    const goodAt = savedGood.at;

    // Busy refusal while another request is running
    f.requests.push({ instanceId, state: 'generating' });
    const busyJob = await finishJob(f.control, f.control.operation('benchmark', { instanceId }).id);
    assert.equal(busyJob.state, 'error');
    assert.match(busyJob.error, /Wait for this model to finish/);
    f.requests.length = 0;

    // Stop mid-benchmark preserves previous good native-benchmark.json
    f.setBenchmarkWait(true);
    const stoppedStart = f.control.operation('benchmark', { instanceId });
    await new Promise(r => setTimeout(r, 40));
    await f.control.cancel(stoppedStart.id);
    const stoppedJob = await finishJob(f.control, stoppedStart.id);
    assert.equal(stoppedJob.state, 'cancelled');
    assert.equal(f.control.benchmarkReport().at, goodAt, 'Stop must preserve the previous good result');
    assert.equal(f.control.benchmarkReport().rows.struct.tps, 41);

    // Quick 200-token benchmark ("tune and load") remains 100% intact
    f.setBenchmarkWait(false);
    const quickJob = await finishJob(f.control, f.control.operation('benchmark', { instanceId, quick: true }).id);
    assert.equal(quickJob.state, 'done', quickJob.error);
    assert.equal(quickJob.result.outputTps, 41);
    assert.equal(quickJob.result.settings, 'Greedy · thinking off · up to 200 output tokens');
  } finally {
    await f.cleanup();
  }
});

test('Part 2: strata-cards renders real 2400x1260 rank & standard PNGs, scrubs privacy fields, and degrades cleanly when missing', async () => {
  const sample = {
    at: 1798456073159,
    seed: 12345,
    model: 'C:\\Users\\owner\\secret-folder\\Qwen4-35B-A3B-Compact.strata',
    quant: 'Compact',
    gpu: 'NVIDIA GeForce RTX 5090',
    memory: '32 GB',
    cpu: 'AMD Ryzen 9 9950X 16-Core Processor',
    ram: '96 GB',
    build: '0.2.46',
    rows: {
      conv: { tps: 133.4 },
      struct: { tps: 344.9 },
      prose: { tps: 63.6 },
      prefill: { tps: 2417, n: 16210 },
    },
  };

  // Privacy scrubbing
  const scrubbed = sanitizeBenchmarkForCard(sample, { showGpu: false, showCpu: false, showRam: false });
  assert.equal(scrubbed.model, 'Qwen4-35B-A3B-Compact');
  assert.doesNotMatch(scrubbed.model, /Users|secret-folder|:\\|\.strata/);
  assert.equal(scrubbed.gpu, '');
  assert.equal(scrubbed.memory, '');
  assert.equal(scrubbed.cpu, '');
  assert.equal(scrubbed.ram, '');
  assert.equal(scrubbed.build, 'v0.2.46');

  const filename = benchmarkFilename(scrubbed);
  assert.match(filename, /^Strata-Benchmark-Qwen4-35B-A3B-Compact-\d{4}-\d{2}-\d{2}\.png$/);
  assert.doesNotMatch(filename, /Monitor/);
  assert.equal(cleanModelName('/home/alice/weights/my-model-00001-of-00005.gguf'), 'my-model');

  // Graceful fallback when binary is missing
  await assert.rejects(
    () => renderBenchmarkCard(sample, { helper: join(ROOT, 'missing-strata-cards'), style: 'rank' }),
    err => err.code === 'renderer_unavailable',
  );

  // Real binary render test (2400x1260 PNG)
  const bin = findCardsBinary();
  assert.ok(bin && existsSync(bin), `expected built strata-cards binary, got: ${bin}`);
  for (const style of ['rank', 'standard']) {
    const out = await renderBenchmarkCard(sample, { helper: bin, style, showGpu: true, showCpu: true, showRam: true });
    assert.equal(out.width, 2400);
    assert.equal(out.height, 1260);
    assert.equal(out.buffer.readUInt32BE(16), 2400);
    assert.equal(out.buffer.readUInt32BE(20), 1260);
    assert.match(out.dataUrl, /^data:image\/png;base64,/);
  }
});

test('Part 2: UI places Benchmark left of Load/Unload in ModelLibrary, next to Share snapshot in Monitor, and BenchmarkDialog has no video button', () => {
  const lib = readSrc('src/components/ModelLibrary.tsx');
  const benchPos = lib.indexOf("icon=\"bench\"");
  const unloadPos = lib.indexOf("tr('Unload')");
  const loadPos = lib.indexOf("tr('Load')");
  assert.ok(benchPos > 0 && benchPos < unloadPos && benchPos < loadPos, 'Benchmark button sits left of Unload and Load');

  const mon = readSrc('src/screens/Monitor.tsx');
  assert.match(mon, /icon="bench"[\s\S]{0,260}tr\('Benchmark'\)[\s\S]{0,200}tr\('Share snapshot'\)/);

  const dlg = readSrc('src/components/BenchmarkDialog.tsx');
  assert.match(dlg, /useState<CardStyle>\('standard'\)/, 'Standard card is the primary default style');
  const stdPos = dlg.indexOf("tr('Standard card')");
  const rankPos = dlg.indexOf("tr('Rank card')");
  assert.ok(stdPos > 0 && rankPos > stdPos, 'Segmented toggle places Standard card first, Rank card second');
  assert.match(dlg, /tr\('Load & Benchmark'\)/);
  assert.match(dlg, /tr\('Save Image'\)/);
  assert.match(dlg, /tr\('Share to X'\)/);
  assert.match(dlg, /tr\('Share to Reddit'\)/);
  assert.doesNotMatch(dlg, /tr\('Estimated'\)/, 'No Estimated badge in BenchmarkDialog');
  assert.match(dlg, /bench-hero/);
  assert.match(dlg, /bench-flow/);
  assert.match(dlg, /bench-plan__grid/);
  assert.doesNotMatch(dlg, /video\.mp4|Download video|Save video/i);
});

test('Part 2: resolveActiveHardware filters by active backend vendor and excludes integrated display GPUs before applying device indices', async () => {
  // 1) Classic dual-GPU bug: Control nativeHardware restarts index at 0 per vendor (NVIDIA idx 0 + AMD Ryzen iGPU idx 0).
  const dualNative = {
    engine_vendor: 'nvidia',
    ram_gb: 64,
    gpus: [
      { index: 0, vendor: 'nvidia', name: 'NVIDIA GeForce RTX 5070', vram_gb: 11.9, usable: true, id: 'nvidia:0' },
      { index: 0, vendor: 'amd', name: 'AMD Radeon(TM) Graphics', vram_gb: 0.5, uma: true, usable: false, id: 'amd:0' },
    ],
  };
  const resolvedDual = resolveActiveHardware({
    instance: { gpus: [0], backend: 'cuda' },
    nativeHardware: dualNative,
    hostHardware: { cpu: { model: 'AMD Ryzen 5 7600 6-Core Processor' }, memory: { totalGb: 63.1 } },
  });
  assert.equal(resolvedDual.gpu, 'NVIDIA GeForce RTX 5070');
  assert.equal(resolvedDual.memory, '12 GB');
  assert.doesNotMatch(resolvedDual.gpu, /Radeon/i);

  // 2) Reversed global indices in hostHardware (iGPU at index 0, discrete NVIDIA RTX 5070 at index 1) with CUDA instance.gpus = [0].
  const reversedHost = {
    cpu: { model: 'AMD Ryzen 5 7600 6-Core Processor' },
    memory: { totalGb: 63.1 },
    accelerator: { backend: 'cuda' },
    gpus: [
      { index: 0, vendor: 'amd', name: 'AMD Radeon(TM) Graphics', vramGb: 0.4, unified: false, backend: 'vulkan' },
      { index: 1, sensorIndex: 0, vendor: 'nvidia', name: 'NVIDIA GeForce RTX 5070', vramGb: 11.9, unified: false, backend: 'cuda' },
    ],
  };
  const resolvedHost = resolveActiveHardware({
    instance: { gpus: [0], backend: 'cuda' },
    nativeHardware: null,
    hostHardware: reversedHost,
  });
  assert.equal(resolvedHost.gpu, 'NVIDIA GeForce RTX 5070');
  assert.equal(resolvedHost.memory, '12 GB');

  // 3) Discrete AMD GPU + tiny Ryzen iGPU on HIP -> picks discrete R9700, excludes 0.5 GB Radeon(TM) Graphics.
  const amdDiscrete = resolveActiveHardware({
    instance: { gpus: [0], backend: 'hip' },
    nativeHardware: {
      engine_vendor: 'amd',
      ram_gb: 128,
      gpus: [
        { index: 0, vendor: 'amd', name: 'AMD Radeon(TM) Graphics', vram_gb: 0.5, uma: true, usable: false },
        { index: 0, vendor: 'amd', name: 'AMD Radeon AI PRO R9700', vram_gb: 32, usable: true },
      ],
    },
    hostHardware: null,
  });
  assert.equal(amdDiscrete.gpu, 'AMD Radeon AI PRO R9700');
  assert.equal(amdDiscrete.memory, '32 GB');

  // 4) Strix Halo APU (large UMA, no discrete GPU) on HIP -> keeps the APU cleanly.
  const strixHalo = resolveActiveHardware({
    instance: { gpus: [0], backend: 'hip' },
    nativeHardware: {
      engine_vendor: 'amd',
      ram_gb: 128,
      gpus: [
        { index: 0, vendor: 'amd', name: 'AMD Radeon 8060S Graphics', arch: 'gfx1151', uma: true, unified_gb: 96, usable: true },
      ],
    },
    hostHardware: null,
  });
  assert.equal(strixHalo.gpu, 'AMD Radeon 8060S Graphics');
  assert.equal(strixHalo.memory, '96 GB');

  // 5) Intel Arc discrete + tiny Intel UHD iGPU on SYCL -> picks Arc Pro B70.
  const intelArc = resolveActiveHardware({
    instance: { gpus: [0], backend: 'sycl' },
    nativeHardware: {
      engine_vendor: 'intel',
      ram_gb: 128,
      gpus: [
        { index: 0, vendor: 'intel', name: 'Intel(R) UHD Graphics 770', vram_gb: 0.5, integrated: true, usable: false },
        { index: 0, vendor: 'intel', name: 'Intel Arc Pro B70', vram_gb: 32, usable: true },
      ],
    },
    hostHardware: null,
  });
  assert.equal(intelArc.gpu, 'Intel Arc Pro B70');
  assert.equal(intelArc.memory, '32 GB');

  // 6) Engine-reported named GPUs win directly when they carry real name + memory.
  const reportedWin = resolveActiveHardware({
    instance: {
      gpus: [0],
      backend: 'cuda',
      metrics: { hardware: { gpus: [{ index: 0, name: 'NVIDIA GeForce RTX 5090', vram_gb: 32 }] } },
    },
    nativeHardware: dualNative,
    hostHardware: reversedHost,
  });
  assert.equal(reportedWin.gpu, 'NVIDIA GeForce RTX 5090');
  assert.equal(reportedWin.memory, '32 GB');

  // 7) Live check against real server/hardware.mjs detect() on this host (never picks tiny iGPU when discrete GPU exists).
  const liveHost = await detectHostHardware({ force: true });
  const hasDiscreteNvidia = liveHost.gpus.some(g => g.vendor === 'nvidia' && g.vramGb > 2);
  if (hasDiscreteNvidia) {
    const liveResolved = resolveActiveHardware({
      instance: { gpus: [0], backend: 'cuda' },
      nativeHardware: null,
      hostHardware: liveHost,
    });
    assert.match(liveResolved.gpu, /NVIDIA|RTX|GeForce/i);
    assert.doesNotMatch(liveResolved.gpu, /Radeon\(TM\) Graphics|Microsoft Basic/i);
    assert.match(liveResolved.memory, /^\d+ GB$/);
  }
});

// ---------------------------------------------------------------------------
// Part 3: #12098 & #12131 App-side Download/Update Polish
// ---------------------------------------------------------------------------

test('Part 3 (#12098): two-step Control+Engine updates never say "Strata is updated" while engine is pending or failed', async () => {
  const makeFixture = ({ engineUpdateImpl, updateAvailable = null }) => {
    const root = mkdtempSync(join(ROOT, 'upd12098-'));
    const install = join(root, 'install'), data = join(root, 'data');
    mkdirSync(install, { recursive: true });
    process.env.STRATA_INSTALL_DIR = install;
    const stepsSeen = [];
    const control = {
      control: { dir: join(root, 'control') },
      version: '0.2.45',
      async installedModels() { return { install_dir: install, models: [] }; },
      async engine() {
        return {
          usable: true, backend: 'cuda', components_dir: join(root, 'c'),
          engine: { version: '0.2.45' },
          ...(updateAvailable ? { update_available: updateAvailable } : {}),
        };
      },
      async saveProfile() { return {}; },
      async start() { return { ok: true, state: 'ready' }; },
      async stop() { return { ok: true }; },
      async update(opts) {
        if (opts.control && !opts.engine) {
          stepsSeen.push('control');
          return { ok: true, results: [{ component: 'control', status: 'updated' }] };
        }
        stepsSeen.push('engine');
        if (engineUpdateImpl) return engineUpdateImpl(opts);
        return { ok: true, results: [{ component: 'engine', status: 'updated' }] };
      },
    };
    const native = createNativeControl({
      control, directory: data,
      spawnProcess: () => { throw new Error('no process'); },
      fetcher: async () => Response.json({}),
      requests: () => [],
    });
    return { native, stepsSeen };
  };
  const finish = async (native, id) => {
    for (let i = 0; i < 400; i++) {
      const job = native.state().jobs.find(j => j.id === id);
      if (job.state !== 'running') return job;
      await new Promise(r => setTimeout(r, 10));
    }
    throw new Error('job timed out');
  };

  // Case A: Control updated while engineWaiting=true -> must NOT say "Strata is updated"
  const f1 = makeFixture({});
  try {
    await f1.native.refresh(true);
    const job = await finish(f1.native, f1.native.operation('update-strata', { engineWaiting: true }).id);
    assert.equal(job.state, 'done');
    assert.equal(job.summary, CONTROL_UPDATED_ENGINE_PENDING);
    assert.doesNotMatch(job.summary, /^Strata is updated/);
    assert.equal(job.result.result.enginePending, true);
  } finally { await f1.native.close(); }

  // Case B: Combined Control + Engine (withEngine: true) -> intermediate pending progress + final combined success
  let sawDownloadingEngine = false;
  const f2 = makeFixture({
    engineUpdateImpl: async () => {
      const running = f2.native.state().jobs.find(j => j.state === 'running');
      if (running?.summary === CONTROL_UPDATED_DOWNLOADING_ENGINE) sawDownloadingEngine = true;
      return { ok: true, results: [{ component: 'engine', status: 'updated' }] };
    },
  });
  try {
    await f2.native.refresh(true);
    const job = await finish(f2.native, f2.native.operation('update-strata', { withEngine: true }).id);
    assert.equal(job.state, 'done');
    assert.equal(sawDownloadingEngine, true);
    assert.equal(job.summary, CONTROL_AND_ENGINE_UPDATED);
    assert.deepEqual(f2.stepsSeen, ['control', 'engine']);
  } finally { await f2.native.close(); }

  // Case C: Combined Control + Engine where Engine fails -> truthful partial failure naming engine retry
  const f3 = makeFixture({
    engineUpdateImpl: async () => { throw new Error('Could not reach update server (502)'); },
  });
  try {
    await f3.native.refresh(true);
    const job = await finish(f3.native, f3.native.operation('update-strata', { withEngine: true }).id);
    assert.equal(job.state, 'error');
    assert.match(job.error, /Control was updated, but the engine update didn't finish/);
    assert.match(job.error, /retry just the engine/i);
    assert.equal(job.result?.failedComponent, 'engine');
    assert.equal(job.result?.controlUpdated, true);
  } finally { await f3.native.close(); }

  // Case D: Control-only with NO pending engine stays CONTROL_UPDATED
  const f4 = makeFixture({});
  try {
    await f4.native.refresh(true);
    const job = await finish(f4.native, f4.native.operation('update-strata', {}).id);
    assert.equal(job.state, 'done');
    assert.equal(job.summary, CONTROL_UPDATED);
  } finally { await f4.native.close(); }
});

test('Part 3 (#12098): Download source supports hf-mirror & custom update feed and forwards both to Control updates', async () => {
  const root = mkdtempSync(join(ROOT, 'dlsource-'));
  const settingsFile = join(root, 'app-settings.json');
  const prevSettingsEnv = process.env.STRATA_SETTINGS_FILE;
  process.env.STRATA_SETTINGS_FILE = settingsFile;
  const data = join(root, 'data');
  mkdirSync(data, { recursive: true });
  const native = createNativeControl({
    directory: data,
    spawnProcess: () => { throw new Error('no process'); },
    fetcher: async () => Response.json({}),
    requests: () => [],
  });
  try {
    const initial = native.downloadSource();
    assert.equal(initial.source, 'auto');
    assert.deepEqual(initial.choices, ['auto', 'huggingface', 'modelscope', 'hf-mirror']);
    assert.equal(initial.updateFeed, '');

    const saved = native.saveDownloadSource({ source: 'hf-mirror', updateFeed: 'https://mirror.example.cn/strata/feed.json' });
    assert.equal(saved.source, 'hf-mirror');
    assert.equal(saved.updateFeed, 'https://mirror.example.cn/strata/feed.json');
    assert.throws(() => native.saveDownloadSource({ source: 'auto', updateFeed: 'ftp://bad.example.com/feed' }), /http:\/\/ or https:\/\//);

    const readCfg = readDownloadSourceConfig({ env: { STRATA_SETTINGS_FILE: settingsFile } });
    assert.deepEqual(readCfg, { source: 'hf-mirror', updateFeed: 'https://mirror.example.cn/strata/feed.json' });

    const env = controlEnvironment({ dir: join(root, 'control') }, { env: { STRATA_SETTINGS_FILE: settingsFile }, components: join(root, 'components') });
    assert.equal(env.STRATA_DOWNLOAD_SOURCE, 'hf-mirror');
    assert.equal(env.HF_ENDPOINT, 'https://hf-mirror.com');
    assert.equal(env.STRATA_UPDATE_FEED, 'https://mirror.example.cn/strata/feed.json');

    // Control updateCheck & update automatically forward --feed from download-source.json
    const seenArgs = [];
    const ctl = createControl({
      control: { dir: join(root, 'control'), python: 'python', cli: 'strata.py', bundle: { version: '0.2.46' } },
      env: { STRATA_SETTINGS_FILE: settingsFile },
      run: async args => { seenArgs.push(args); return { code: 0, json: { ok: true, results: [] }, text: '', stderr: '' }; },
    });
    await ctl.updateCheck();
    await ctl.update({ engine: true, control: false });
    assert.ok(seenArgs[0].includes('--feed') && seenArgs[0].includes('https://mirror.example.cn/strata/feed.json'));
    assert.ok(seenArgs[1].includes('--feed') && seenArgs[1].includes('https://mirror.example.cn/strata/feed.json'));
  } finally {
    if (prevSettingsEnv === undefined) delete process.env.STRATA_SETTINGS_FILE;
    else process.env.STRATA_SETTINGS_FILE = prevSettingsEnv;
    await native.close();
  }
});

test('Part 3 (#12131): installReview accounts for already-downloaded shards and .part files on disk when resuming', () => {
  const dir = mkdtempSync(join(ROOT, 'resume12131-'));
  const modelDir = join(dir, 'models', 'deepseek41');
  mkdirSync(modelDir, { recursive: true });
  const shard1 = 'model-00001-of-00002.gguf';
  const shard2 = 'model-00002-of-00002.gguf';
  // Simulate 5 MB already complete shard1 + 3 MB partial shard2.part on disk
  writeFileSync(join(modelDir, shard1), Buffer.alloc(5_000_000));
  writeFileSync(join(modelDir, shard2 + '.part'), Buffer.alloc(3_000_000));

  const plan = {
    family: 'deepseek41',
    model: 'GSQ-RCO-IQ1_S',
    data_folder: dir,
    model_folder: modelDir,
    install_names: [shard1, shard2],
    download_gb: 0.01,        // 10 MB total
    disk_required_gb: 0.01,   // 10 MB total reported without subtracting resumed bytes
    disk_short: 'Not enough storage',
  };
  assert.equal(existingResumeBytes(modelDir, plan), 8_000_000);

  // Only 3 MB free on disk — would fail for 10 MB total, MUST PASS for 2 MB remaining!
  const reviewed = installReview(
    { family: 'deepseek41', model: 'GSQ-RCO-IQ1_S', confirm: false },
    { plan },
    { pickedFolder: false, freeOn: () => 3_000_000 },
  );
  assert.equal(reviewed.plan.download_left_gb, 0.002);
  assert.equal(reviewed.plan.disk_short, null);
  assert.doesNotThrow(() => checkInstallConsent(reviewed.review.key, reviewed));

  // If only 0.5 MB free and 2 MB left (12 MB total - 8 MB on disk = 4 MB left), MUST still refuse!
  const bigger = installReview(
    { family: 'deepseek41', model: 'GSQ-RCO-IQ1_S', confirm: false },
    { plan: { ...plan, download_gb: 0.012, disk_required_gb: 0.012 } },
    { pickedFolder: false, freeOn: () => 500_000 },
  );
  assert.throws(() => checkInstallConsent(bigger.review.key, bigger), /Not enough storage/);
});
