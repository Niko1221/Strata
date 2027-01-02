import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const read = rel => readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');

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

const LANGS = ['en', 'de', 'es', 'fr', 'he', 'ja', 'ko', 'pt', 'ru', 'zh'];

test('Problem 1: Workspace folder moves into composer footer bar next to + and welcome card formats canonical model names with local+cloud dropdown switcher', async () => {
  const chat = read('src/screens/Chat.tsx');
  const controls = read('src/components/ComposerControls.tsx');
  const folderChip = read('src/components/FolderChip.tsx');
  const welcome = read('src/components/ChatWelcome.tsx');
  const welcomeCss = read('src/styles/chat-welcome.css');
  const redesignCss = read('src/styles/chat-redesign.css');

  // 1.1: Floating FolderChip is removed from above welcome card (only missing-folder alert remains in composer__context).
  const ctxStart = chat.indexOf('<div className="composer__context">');
  const ctxEnd = chat.indexOf('<div className="st-composer"', ctxStart);
  assert.ok(ctxStart > 0 && ctxEnd > ctxStart);
  const ctxBlock = chat.slice(ctxStart, ctxEnd);
  assert.match(ctxBlock, /<FolderChip onlyMissing\b/);
  assert.doesNotMatch(ctxBlock, /onlySelected=\{blank && welcome\}/);

  // FolderChip lives inside ComposerControls footer bar right after '+' button.
  const addIdx = controls.indexOf('className="composer-add"');
  const folderIdx = controls.indexOf('<FolderChip placement="bar"');
  const effortIdx = controls.indexOf('className="composer-choice composer-effort"');
  assert.ok(addIdx > 0 && folderIdx > addIdx && effortIdx > folderIdx, 'composer bar order: + -> FolderChip -> effort -> mode');
  assert.match(folderChip, /folderchip--bar/);
  assert.match(redesignCss, /\.chatcol \.composer \.folderchip--bar/);

  // 1.2: ChatWelcome formats downloaded model using chatLocalModelDisplay (e.g. "Qwen4 35B" + "Compact · On this computer")
  // and exposes a quick FloatingMenu switcher for ALL local downloaded models + configured cloud API models.
  assert.match(welcome, /chatLocalModelDisplay/);
  assert.match(welcome, /className="welcome-model__picker"/);
  assert.match(welcome, /aria-haspopup="menu"/);
  assert.match(welcome, /<FloatingMenu\b/);
  assert.match(welcome, /tr\('Local models'\)/);
  assert.match(welcome, /tr\('Cloud models'\)/);
  assert.match(welcome, /selectRemoteModel\(\{ connectionId: c\.id, modelId: m\.id \}\)/);
  assert.match(welcome, /currentDisplay\?\.quantLabel\s*\?\s*`\$\{currentDisplay\.quantLabel\} · \$\{tr\('On this computer'\)\}`/);
  assert.match(welcomeCss, /\.welcome-model__picker\s*\{/);
  assert.match(welcomeCss, /\.welcome-model__chev\s*\{/);

  // Verify canonical formatting matches expected clean output (never raw qwen4-35b-a3b-compact).
  const { chatLocalModelDisplay } = await loadTs('src/lib/chat-model-display.ts');
  const disp = chatLocalModelDisplay(
    { model: 'qwen4-35b-a3b-compact', model_name: 'qwen4-35b-a3b-compact' },
    null,
    [{ model: 'qwen4-35b-a3b-compact', model_name: 'qwen4-35b-a3b-compact' }],
  );
  assert.equal(disp.title, 'Qwen4 35B');
  assert.equal(disp.quantLabel, 'Compact');
});

test('Problem 2: Long user prompts clamp cleanly to ~6 lines with bottom fade and Show more / Show less toggle, leaving short prompts untouched', async () => {
  const { isLikelyLongPrompt, shouldCollapseHeight, PROMPT_COLLAPSE_LINES } = await loadTs('src/lib/collapsible-prompt.ts');
  const comp = read('src/components/CollapsiblePrompt.tsx');
  const chat = read('src/screens/Chat.tsx');
  const css = read('src/styles/chat-redesign.css');

  assert.equal(PROMPT_COLLAPSE_LINES, 6);
  // Short prompts <= 6 lines stay untouched.
  assert.equal(isLikelyLongPrompt('Hello there!'), false);
  assert.equal(isLikelyLongPrompt('Line 1\nLine 2\nLine 3\nLine 4\nLine 5'), false);
  assert.equal(shouldCollapseHeight(140, 25.8, 6), false);

  // Multi-paragraph / long prompts exceed 6 lines and collapse cleanly.
  const longPrompt = Array.from({ length: 14 }, (_, i) => `Requirement ${i + 1}: Add convincing lighting, water, sky, clouds, fog, reflections, and smooth motion.`).join('\n');
  assert.equal(isLikelyLongPrompt(longPrompt), true);
  assert.equal(isLikelyLongPrompt('Word '.repeat(120)), true);
  assert.equal(shouldCollapseHeight(480, 25.8, 6), true);

  // Component wires click-to-expand on faded body + Show more / Show less toggle, and Chat wraps user prompts.
  assert.match(comp, /className="st-prompt-body"/);
  assert.match(comp, /className="st-prompt-body__content"/);
  assert.match(comp, /className="st-prompt-toggle"/);
  assert.match(comp, /tr\(expanded \? 'Show less' : 'Show more'\)/);
  assert.match(comp, /window\.getSelection\(\)\?\.toString\(\)\.trim\(\)/, 'text selection does not hijack expand click');
  assert.match(chat, /<CollapsiblePrompt text=\{displayText\}>/);

  // CSS clamps to 6 lines with seamless mask fade and chevron rotation.
  assert.match(css, /\.chatcol \.st-prompt-body\[data-collapsible='true'\]:not\(\[data-expanded='true'\]\) \.st-prompt-body__content/);
  assert.match(css, /max-height:\s*calc\(6 \* 1\.52em\)/);
  assert.match(css, /mask-image:\s*linear-gradient/);
  assert.match(css, /\.chatcol \.st-prompt-toggle\[aria-expanded='true'\] \.st-prompt-toggle__chev/);
});

test('Problem 3: Performance chart removes blue TTFT rectangle and preserves Prompt reading ppts & live Context count across decode', async () => {
  const chartSrc = read('src/components/ReplySpeedChart.tsx');
  const perfCss = read('src/styles/performance.css');
  const perfPanel = read('src/components/PerformancePanel.tsx');
  const teleSrc = read('src/components/TelemetryPopover.tsx');

  // Blue shaded TTFT rectangle is completely removed; subtle dashed vertical guide remains.
  assert.doesNotMatch(chartSrc, /perf-prefill/);
  assert.doesNotMatch(chartSrc, /<rect\b/);
  assert.doesNotMatch(perfCss, /\.perf-prefill\s*\{/);
  assert.match(chartSrc, /className="perf-guide"/);

  // Live prefill extraction preserves prompt reading ppts and live context tokens once decode starts.
  const { extractNativePrefill, clearTurnPrefillMemory } = await loadTs('src/lib/live-prefill.ts');
  const { chatMetrics } = await loadTs('src/lib/chat-metrics.ts');
  const { replyPerformance } = await loadTs('src/lib/reply-performance.ts');
  clearTurnPrefillMemory();

  const now = 500_000;
  const session = {
    id: 'chat-p3',
    messages: [{
      id: 'reply-p3',
      role: 'assistant',
      at: new Date(now - 20_000).toISOString(),
      content: '',
      reasoning: 'Thinking through the physics...',
      streaming: true,
      remoteModel: false,
      tokens: 340,
      promptTps: 612.4,
      promptSpeedAt: now - 15_000, // 15s ago — must NOT expire to null!
    }],
  };

  // Phase 1: reading prompt (0s -> 15.7s) records prefill rate and prompt tokens.
  const readingNative = {
    defaultId: 'inst-q4',
    instances: [{
      id: 'inst-q4',
      status: 'ready',
      phase: 'reading',
      context: 131072,
      metrics: {
        time: now / 1000,
        live: { state: 'reading', running: 1, prompt_tokens: 4200, prompt_total: 4200, prompt_read: 2100, prefill_tok_s_mean: 612.4 },
        engine: { max_context: 131072 },
        requests: [],
      },
    }],
  };
  const duringRead = extractNativePrefill(readingNative, session, [session], now);
  assert.equal(duringRead.kind, 'reading');
  assert.equal(duringRead.tokPerSec, 612.4);
  assert.equal(duringRead.contextUsed, 4540); // 4200 prompt + 340 tokens

  // Phase 2: decode begins (`state: 'generating'`), Serve drops prefill_tok_s_mean to null -> preserved!
  const decodeNative = {
    defaultId: 'inst-q4',
    instances: [{
      id: 'inst-q4',
      status: 'ready',
      phase: 'generating',
      context: 131072,
      metrics: {
        time: (now + 30_000) / 1000,
        live: { state: 'generating', running: 1, tok_s: 88.8, prompt_tokens: 4200, generated: 920, prefill_tok_s_mean: null },
        engine: { max_context: 131072 },
        requests: [],
      },
    }],
  };
  const duringDecode = extractNativePrefill(decodeNative, session, [session], now + 30_000);
  assert.equal(duringDecode.kind, 'busy');
  assert.equal(duringDecode.tokPerSec, 612.4, 'prompt reading ppts preserved into decode phase');
  assert.equal(duringDecode.promptTokens, 4200);
  assert.equal(duringDecode.contextUsed, 5120, 'live context tracks prompt_tokens + generated tokens');

  // Even 45 seconds after prefill ended, chatMetrics & replyPerformance keep promptSpeed instead of wiping to null.
  assert.equal(chatMetrics(session, null, 131072, now + 45_000).promptSpeed, 612.4);
  assert.equal(replyPerformance(session.messages[0], now + 45_000).promptSpeed, 612.4);

  // PerformancePanel & TelemetryPopover feed preserved promptSpeed & live contextUsed during decode.
  assert.match(perfPanel, /prefill\?\.tokPerSec \?\? m\.promptSpeed/);
  assert.match(teleSrc, /prefill\.contextUsed !== null && prefill\.contextUsed > 0/);
});

test('Problem 4: Thinking header is rock-solid fixed width with right-pinned timer/chevron and extracts clean human-readable stepwise milestones (filtering raw GLSL/code)', async () => {
  const { isCodeLikeReasoningLine, extractReasoningSteps, lastReasoningLine } = await loadTs('src/lib/reasoning.ts');
  const rzSrc = read('src/components/ReasoningBlock.tsx');
  const liquidCss = read('src/styles/liquid.css');

  // Exact GLSL fragment from img_04.png and similar code lines MUST be filtered out.
  assert.equal(isCodeLikeReasoningLine('col+=vec3(1.,0.9,0.7)pow(s,32.'), true);
  assert.equal(isCodeLikeReasoningLine('float cov = smoothstep(0.52,0.78,c)*smoothstep(0.0,0.12,d.y);'), true);
  assert.equal(isCodeLikeReasoningLine('const wake = Math.sin(t * 2.0);'), true);
  assert.equal(isCodeLikeReasoningLine('<div class="hud">FPS: 60</div>'), true);
  assert.equal(isCodeLikeReasoningLine('background: rgba(0, 0, 0, 0.5);'), true);

  // Human-readable reasoning milestones pass cleanly.
  assert.equal(isCodeLikeReasoningLine('Designing ocean waves, reflections, and sky lighting'), false);
  assert.equal(isCodeLikeReasoningLine('Building ship hull geometry and rudder controls'), false);

  const longThink = [
    '### Planning self-contained HTML architecture',
    'Let me structure the single-file WebGL ocean scene with clean controls and 30+ FPS performance.',
    '```glsl',
    'vec3 col = vec3(0.0);',
    'col+=vec3(1.,0.9,0.7)pow(s,32.',
    '```',
    '**Wave & wake physics**: Compute Gerstner ocean heightfield and phase-locked V-shaped stern wake.',
    'float c = fbm(cuv);',
    'col+=vec3(1.,0.9,0.7)pow(s,32.',
    '**Ship hull geometry & controls**: Add smooth rudder turning relative to hull heading and touch/arrow inputs.',
    'col+=vec3(1.,0.9,0.7)pow(s,32.',
  ].join('\n');

  const progress = extractReasoningSteps(longThink);
  assert.ok(progress.steps.length >= 3, `expected >= 3 clean milestones, got: ${JSON.stringify(progress.steps)}`);
  assert.equal(progress.current, 'Ship hull geometry & controls');
  for (const step of progress.steps) {
    assert.doesNotMatch(step, /vec3|smoothstep|fbm|col\+=/i, 'no raw code leaks into milestones');
  }
  assert.doesNotMatch(lastReasoningLine(longThink), /vec3|col\+=/i);

  // Fixed-width non-jumping header structure & CSS.
  assert.match(rzSrc, /className="rz-wrap"/);
  assert.match(rzSrc, /className="rz__head"/);
  assert.match(rzSrc, /className="rz__main"/);
  assert.match(rzSrc, /className="rz__right"/);
  assert.match(rzSrc, /className="rz__live-preview"/);
  assert.match(rzSrc, /tr\('Thinking · \{0\}', \[progress\.current\]\)/);
  assert.match(liquidCss, /\.rz > summary,\s*\.rz__head\s*\{[^}]*display:\s*flex;[^}]*justify-content:\s*space-between;[^}]*width:\s*100%;/s);
  assert.match(liquidCss, /\.rz__main\s*\{[^}]*flex:\s*1 1 0;[^}]*min-width:\s*0;[^}]*overflow:\s*hidden;/s);
  assert.match(liquidCss, /\.rz__right\s*\{[^}]*flex:\s*0 0 auto;/s);
});

test('appreview9: Thinking preview shows only calm major structural milestones and never duplicates the live top headline or grabs tiny fragments', async () => {
  const { extractReasoningSteps } = await loadTs('src/lib/reasoning.ts');
  const rzSrc = read('src/components/ReasoningBlock.tsx');

  // Exact appreview9/img_1.png scenario: casual bullets & sentences only -> top bar stays live, ZERO redundant bottom points!
  const img1Think = [
    '- OrbitControls from CDN.',
    'Write file to workspace: lighthouse-island.html or voxel-lighthouse.html.',
    'Let me write the whole HTML',
  ].join('\n');
  const p1 = extractReasoningSteps(img1Think);
  assert.equal(p1.current, 'Let me write the whole HTML');
  assert.deepEqual(p1.majorSteps, []);
  assert.deepEqual(p1.previewSteps, []);

  // Major structural headings + live sub-thought below -> top bar updates live, bottom shows ONLY distinct major milestones (<= 3, zero duplicates)!
  const structuredThink = [
    '## 1. Island terrain & voxel cliffs',
    '- OrbitControls from CDN.',
    'Write file to workspace: lighthouse-island.html.',
    '**Lighthouse tower & rotating beam**: Build layered stone tiers and warm volumetric beam.',
    'Now adding subtle fog falloff along the horizon.',
    'Step 3: Ocean waves & coastal foam reflections',
    'Let me write the whole HTML',
  ].join('\n');
  const p2 = extractReasoningSteps(structuredThink);
  assert.equal(p2.current, 'Let me write the whole HTML');
  assert.deepEqual(p2.majorSteps, [
    'Island terrain & voxel cliffs',
    'Lighthouse tower & rotating beam',
    'Step 3: Ocean waves & coastal foam reflections',
  ]);
  assert.deepEqual(p2.previewSteps, p2.majorSteps);
  assert.equal(p2.previewHasActive, true);
  assert.ok(!p2.previewSteps.some(s => /OrbitControls|Write file|Let me write/i.test(s)));

  // When current headline IS the latest major milestone -> omit it from bottom preview so top & bottom NEVER duplicate!
  const onHeading = [
    '## Architecture & layout',
    'Choosing a single self-contained HTML file.',
    '## Shader & lighting pass',
  ].join('\n');
  const p3 = extractReasoningSteps(onHeading);
  assert.equal(p3.current, 'Shader & lighting pass');
  assert.deepEqual(p3.previewSteps, ['Architecture & layout']);
  assert.equal(p3.previewHasActive, false);
  assert.ok(!p3.previewSteps.includes(p3.current), 'bottom preview never duplicates top bar');

  // Only 1 heading so far (matching current) -> zero redundant bottom points!
  const singleHeading = '## Planning the scene geometry';
  const p4 = extractReasoningSteps(singleHeading);
  assert.equal(p4.current, 'Planning the scene geometry');
  assert.deepEqual(p4.previewSteps, []);

  // Cap at 3 distinct major milestones even when reasoning has 5 major sections.
  const fiveSections = [
    '## Phase One Setup',
    '## Phase Two Geometry',
    '## Phase Three Materials',
    '## Phase Four Lighting',
    '## Phase Five Animation',
    'Let me refine the final animation loop timing.',
  ].join('\n');
  const p5 = extractReasoningSteps(fiveSections);
  assert.equal(p5.current, 'Let me refine the final animation loop timing.');
  assert.equal(p5.previewSteps.length, 3);
  assert.deepEqual(p5.previewSteps, ['Phase Three Materials', 'Phase Four Lighting', 'Phase Five Animation']);

  // ReasoningBlock wires progress.previewSteps and progress.previewHasActive.
  assert.match(rzSrc, /progress\.previewSteps/);
  assert.match(rzSrc, /progress\.previewHasActive/);
});

test('Problem 5: No duplicate live tok/s in chat StatusLine, boilerplate activity filtered from step counts, and smooth live->done layout without WorkingFiles/finishedWork flash-hide jank', async () => {
  const statusSrc = read('src/components/StatusLine.tsx');
  const chatSrc = read('src/screens/Chat.tsx');
  const { summarizeWorkLog, meaningfulWorkSteps, hasMeaningfulWorkSteps } = await loadTs('src/lib/work-log.ts');

  // 5.1: StatusLine NEVER formats or renders live tok/s speed (top-right header owns live speed).
  const statusCode = statusSrc.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');
  assert.doesNotMatch(statusCode, /tok\/s/);
  assert.doesNotMatch(statusCode, /formatSpeed|formatPrompt|live-status__speed/);
  assert.match(statusSrc, /live-status__time/);
  assert.match(statusSrc, /formatTurnElapsed/);

  // 5.2a: Boilerplate waiting/working heartbeats never inflate ReasoningBlock into fake "9 steps".
  const noisy = summarizeWorkLog([
    { text: 'Starting...', at: 1000 },
    { text: 'Read your message', at: 1200 },
    { text: 'Reading prompt...', at: 2000 },
    { text: 'Thinking... 240 tokens', at: 10_000 },
    { text: 'Waiting for the model...', at: 189_000 },
    { text: 'Generating next step...', at: 190_000 },
    { text: 'Working...', at: 191_000 },
  ], true);
  assert.equal(meaningfulWorkSteps(noisy.steps).length, 0);
  assert.equal(hasMeaningfulWorkSteps(noisy.steps), false);

  // 5.2b: Chat.tsx uses one consistent stage block partition across streaming & done (no `finishedWork` boundary flip
  // and no live WorkingFiles -> hide -> ResultFiles swap).
  assert.doesNotMatch(chatSrc, /\bfinishedWork\b/);
  assert.doesNotMatch(chatSrc, /<WorkingFiles\b/);
  assert.match(chatSrc, /const hasStage = !!stageSummary && !planCard && !m\.timeSkipId;/);
  assert.match(chatSrc, /const \{ stage: stagePriorBlocks, answer: stageAnswerBlocks \} = grouped \? partitionStageBlocks\(m, hasStage\) : \{ stage: \[\], answer: \[\] \};/);
  assert.match(chatSrc, /hasStageChecklist=\{hasStage\}/);
});

test('All 10 locale files contain synchronized apprev5 keys', () => {
  const en = JSON.parse(read('src/locales/live-en.json'));
  assert.equal(en.apprev501, 'Thinking · {0}');
  assert.equal(en.apprev502, 'Choose a local or cloud model');
  for (const lang of LANGS) {
    const data = JSON.parse(read(`src/locales/live-${lang}.json`));
    assert.ok(data.apprev501 && data.apprev501.includes('{0}'), `${lang} missing apprev501 with {0}`);
    assert.ok(data.apprev502 && data.apprev502.trim().length > 0, `${lang} missing apprev502`);
    assert.deepEqual(Object.keys(data), Object.keys(en), `${lang} keys match en`);
  }
});
