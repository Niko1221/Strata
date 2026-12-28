/** Liquid Glass × Unsloth Studio redesign regression contracts. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
const here = (path) => fileURLToPath(new URL(path, import.meta.url));

/** Find CSS rule bodies whose selector list includes `target` (outside comments). */
function ruleBodiesFor(css, target) {
  const stripped = css.replace(/\/\*[\s\S]*?\*\//g, '');
  const bodies = [];
  for (const [, sel, body] of stripped.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectors = sel.split(',').map((s) => s.trim());
    if (selectors.some((s) => s === target)) bodies.push(body);
  }
  return bodies;
}

let storeLoads = 0;

/** Load a fresh copy of src/lib/store.ts in Node without touching real storage. */
async function loadStore() {
  const memory = new Map();
  globalThis.window ??= globalThis;
  globalThis.document = {
    addEventListener() {},
    visibilityState: 'visible',
    querySelector: () => null,
    querySelectorAll: () => [],
    documentElement: {
      dataset: {},
      style: { setProperty() {}, removeProperty() {} },
      classList: { toggle() {}, add() {}, remove() {} },
    },
  };
  globalThis.localStorage = {
    getItem: (k) => memory.get(k) ?? null,
    setItem: (k, v) => void memory.set(k, v),
    removeItem: (k) => void memory.delete(k),
  };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({
    matches: false,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
  });
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js',
        contents: `export class ApiError extends Error {}
          const reject = async () => { throw new Error('offline'); };
          export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
          export function onEvent() { return () => {}; }
          export async function streamPost() {}`,
      }));
    },
  };
  const result = await build({
    entryPoints: [here('../src/lib/store.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') },
    loader: { '.json': 'json' },
    plugins: [mockClient],
  });
  const salted = `${result.outputFiles[0].text}\n/* liquid-overhaul-store ${++storeLoads} */\n`;
  return import(`data:text/javascript;base64,${Buffer.from(salted).toString('base64')}`);
}

test('liquid.css defines Liquid Glass × Studio tokens, concentric radii, scrollbar suppression, capsule caret, and shared helpers', () => {
  const css = read('src/styles/liquid.css');
  const stripped = css.replace(/\/\*[\s\S]*?\*\//g, '');

  for (const token of ['--st-card-edge', '--st-btn-wash', '--st-trace-ink']) {
    assert.match(stripped, new RegExp(`${token}\\s*:`), `${token} is defined in liquid.css`);
  }

  for (const selector of ['.composer .st-composer', '.dialog-surface']) {
    const bodies = ruleBodiesFor(css, selector);
    assert.ok(
      bodies.some((body) => /border-radius:\s*var\(--st-r-xl\)/.test(body)),
      `${selector} uses concentric var(--st-r-xl) radius`,
    );
  }

  assert.match(
    stripped,
    /::-webkit-scrollbar-button\s*\{[^}]*display:\s*none/,
    'native scrollbar arrow buttons are hidden',
  );

  const caretBodies = ruleBodiesFor(css, '.caret');
  assert.ok(
    caretBodies.some((body) => /width:\s*2(?:\.5)?px/.test(body) && /border-radius:\s*var\(--st-r-pill\)/.test(body)),
    '.caret is a sleek 2px capsule with pill border-radius',
  );

  for (const helperClass of [
    '.first-chat-starter',
    '.composer__hint-action',
    '.error-detail__head',
    '.status-notice',
    '.native-api-link',
  ]) {
    assert.match(
      stripped,
      new RegExp(`\\${helperClass}(?=[\\s,{.:\\[])`),
      `${helperClass} is defined in liquid.css`,
    );
  }
});

test('Chat.tsx collapses Work log by default and keeps composer__hint-action on the no-model hint', () => {
  const chat = read('src/screens/Chat.tsx');
  assert.match(chat, /<details\s+className="activity-history">/, 'activity-history renders as a collapsed <details>');
  assert.doesNotMatch(
    chat,
    /<details\s+className="activity-history"[^>]*\bopen=/,
    'activity-history must not force open={m.streaming}',
  );

  assert.match(chat, /showNoModelHint\([\s\S]*?<ModelRecovery compact/, 'the composer uses the inline recovery action');
  const recovery = chat.slice(chat.indexOf('function ModelRecovery('), chat.indexOf('function ChatStart('));
  assert.match(recovery, /composer__busy-hint" role="status"/, 'recovery is announced politely');
  assert.match(recovery, /className="composer__hint-action" onClick=\{recover\}/);
  assert.match(recovery, /refreshModelProviders\(\)/);
  assert.match(recovery, /refreshNative\(true\)/);
  assert.match(recovery, /go\('models'\)/);
});

test('App.tsx delays connecting state in ConnectionBar via 1800ms grace timeout while offline stays immediate', () => {
  const app = read('src/app/App.tsx');
  const start = app.indexOf('function ConnectionBar()');
  const end = app.indexOf('function FocusBar()');
  assert.ok(start !== -1 && end > start, 'ConnectionBar section found');
  const block = app.slice(start, end);

  assert.match(block, /1800/, '1800ms grace delay is configured');
  assert.match(block, /setTimeout\(/, 'uses a timeout for the connecting grace window');
  assert.match(block, /<div\s+className="connbar"\s+data-state=\{connection\}\s+role="status">/);
  assert.match(block, /offline\s*&&\s*hostSeemsStopped\(failedRetries\)\s*\?\s*<p\s+className="connbar__stopped"\s+role="alert">/);
});

test('store.ts deduplicates active identical toasts in pushToast', async () => {
  const store = await loadStore();
  const id1 = store.pushToast('warn', 'Engine busy', 'Try again in a moment.');
  const id2 = store.pushToast('warn', 'Engine busy', 'Try again in a moment.');
  assert.equal(id2, id1, 'identical active toast reuses existing toast id');
  assert.equal(store.getState().toasts.length, 1, 'identical active toast is not stacked twice');

  const id3 = store.pushToast('info', 'Different notice', 'Other body');
  assert.notEqual(id3, id1);
  assert.equal(store.getState().toasts.length, 2);

  // Once a toast is dismissed (leaving), pushing the same toast again creates a fresh toast.
  store.dismissToast(id1);
  const id4 = store.pushToast('warn', 'Engine busy', 'Try again in a moment.');
  assert.notEqual(id4, id1, 'leaving toast does not block a new identical toast');

  store.dismissToast(id3);
  store.dismissToast(id4);
});

test('ui.tsx ErrorNotice supports onDismiss and copyable technical details', () => {
  const ui = read('src/components/ui.tsx');
  const start = ui.indexOf('export function ErrorNotice(');
  assert.ok(start !== -1, 'ErrorNotice exported');
  const block = ui.slice(start, ui.indexOf('export function PreviewBadge', start));

  assert.match(block, /onDismiss\??\s*:/, 'ErrorNotice accepts onDismiss');
  assert.match(block, /onDismiss\s*(?:\?|&&)/, 'ErrorNotice renders dismiss control when onDismiss is provided');
  assert.match(block, /<details\s+className="error-detail">/, 'technical details disclosure exists');
  assert.match(block, /error-detail__head/, 'technical details header with copy control exists');
  assert.match(block, /Copy/, 'copy action is provided for technical details');
});

test('NativeModels.tsx, Serving.tsx, and Skills.tsx wire dismissible errors and NativeModels removes the lonely API card', () => {
  const models = read('src/components/NativeModels.tsx');
  const serving = read('src/screens/Serving.tsx');
  const skills = read('src/screens/Skills.tsx');

  // NativeModels: Model files card intact, Connect an API model in .native-api-link outside .st-card
  const asideStart = models.indexOf('<aside');
  const asideEnd = models.indexOf('</aside>', asideStart);
  assert.ok(asideStart !== -1 && asideEnd > asideStart);
  const aside = models.slice(asideStart, asideEnd);
  assert.match(aside, /<\/section><div className="native-api-link"><Btn[\s\S]*?>\{tr\("Connect an API model"\)\}<\/Btn><\/div><\/>\}$/);
  assert.doesNotMatch(aside, /<section className="st-card">[^<]*<div className="model-files__actions">[^<]*Connect an API model/);

  // NativeModels clears loadedError on family/version switch and passes onDismiss
  const familyPick = models.match(/<FamilySwitch[\s\S]*?onPick=\{([\s\S]*?)\}\/>/);
  assert.ok(familyPick && familyPick[1].includes("setLoadedError('')"), 'FamilySwitch onPick clears loadedError');
  const versionPick = models.match(/<VersionPicker[\s\S]*?onSelect=\{([\s\S]*?)\}\s+onOwnGguf/);
  assert.ok(versionPick && versionPick[1].includes('pinVersion(id)') && models.slice(models.indexOf('function pinVersion'), models.indexOf('function configure(version')).includes("setLoadedError('')"), 'VersionPicker onSelect clears loadedError');
  assert.match(models, /<ModelActionError message=\{loadedError\}[^\n]*onDismiss=\{\(\) => setLoadedError\(''\)\}\/>/);
  assert.match(models, /<ModelActionError message=\{error\}[^\n]*onDismiss=\{\(\) => setError\(''\)\}\/>/);

  assert.match(read('src/components/ModelFeedback.tsx'), /<ErrorNotice \{\.\.\.props\}/, 'the scrolled notice forwards dismiss and retry controls');

  // The host load notice is persistent. Dismiss controls belong to transient action errors.
  for (const [source, areas] of [
    [serving, ['overview and sharing dialogs']],
    [read('src/components/ServingRequests.tsx'), ['cancellation']],
    [skills, ['row switch', 'folder review', 'removal', 'editor']],
  ]) {
    const notices = source.match(/<ErrorNotice\s+message=\{(?:error|toggleError)\}[\s\S]*?\/>/g) ?? [];
    assert.equal(notices.length, areas.length, areas.join(', '));
    notices.forEach((notice, index) => assert.match(notice, /onDismiss=\{\(\) => setError\(''\)\}/, areas[index]));
  }
});

test('True Liquid Glass shell, floating chat chrome, glass ReasoningBlock, and Studio CodeFenceBlock contracts hold', () => {
  const css = read('src/styles/liquid.css');
  const stripped = css.replace(/\/\*[\s\S]*?\*\//g, '');
  const chat = read('src/screens/Chat.tsx');
  const rz = read('src/components/ReasoningBlock.tsx');
  const md = read('src/components/Markdown.tsx');
  const copy = read('src/components/CopyBtn.tsx');
  const lang = read('src/lib/code-language.ts');

  for (const token of ['--st-stage-bg', '--st-nav-material', '--st-glass-bar', '--st-glass-composer', '--st-glass-sheet']) {
    assert.match(stripped, new RegExp(`${token}\\s*:`), `${token} glass material token exists`);
  }

  // Composer wrapper resets backdrop-filter so only the floating .st-composer capsule blurs (zero nested glass)
  const composerBodies = ruleBodiesFor(css, '.composer');
  assert.ok(composerBodies.some((b) => /backdrop-filter:\s*none/.test(b)), '.composer wrapper resets backdrop-filter');
  const capsuleBodies = ruleBodiesFor(css, '.composer .st-composer');
  assert.ok(capsuleBodies.some((b) => /backdrop-filter:\s*var\(--st-material-regular\)/.test(b)), '.st-composer capsule applies frosted glass');
  const toolbarBodies = ruleBodiesFor(css, '.chat-toolbar');
  assert.ok(toolbarBodies.some((b) => /backdrop-filter:\s*var\(--st-material-regular\)/.test(b)), '.chat-toolbar applies frosted glass');

  // Chat tracks floating composer height into --st-composer-clearance
  assert.match(chat, /--st-composer-clearance/);

  // Interactive glass ReasoningBlock
  assert.match(rz, /className="rz__icon"/);
  assert.match(rz, /className="rz__time"/);
  assert.match(rz, /className="rz__panel"/);
  assert.match(rz, /className="rz__para"/);

  // Studio CodeFenceBlock with human language badge, wrap toggle, line numbers, and labeled source copying
  assert.match(lang, /export function codeLanguageLabel/);
  assert.match(md, /className="st-code__lang"/);
  assert.match(md, /st-code__wrap/);
  assert.match(md, /<CopyBtn[^>]*title="Copy code"/);
  assert.match(md, /<CopyBtn text=\{code\}[^>]*\bshowLabel\b/, 'code control labels the copied source');
  assert.match(md, /<SyntaxCode text=\{code\}[^>]*lineNumbers=\{multiLine\} wrap=\{wrap\}/);
  assert.match(copy, /showLabel\s*\?\s*'st-code__copy'\s*:\s*'st-btn--icon'/);
});

test('Work log coalesces spammy progressive status frames into clean timed timeline steps', async () => {
  const result = await build({
    entryPoints: [here('../src/lib/work-log.ts')],
    bundle: true,
    format: 'esm',
    platform: 'node',
    write: false,
    logLevel: 'silent',
  });
  const code = result.outputFiles[0].text;
  const workLogMod = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

  const rawEntries = [
    { text: 'Starting...', at: 1000 },
    { text: 'Read your message', at: 1050 },
    ...Array.from({ length: 15 }, (_, i) => ({
      text: `Thinking... ${i === 0 ? 1 : i * 40} tokens`,
      at: 1200 + i * 1500,
    })),
    { text: 'Reading · src/App.tsx', at: 24200 },
    { text: 'Wrote answer', at: 25000 },
  ];

  const summary = workLogMod.summarizeWorkLog(rawEntries, false);
  assert.equal(summary.rawCount, 19);
  assert.equal(summary.steps.length, 5, '15 Thinking frames collapse into 1 step');
  assert.equal(summary.steps[0].title, 'Started');
  assert.equal(summary.steps[1].title, 'Read your message');
  assert.equal(summary.steps[2].kind, 'think');
  assert.equal(summary.steps[2].title, 'Thought');
  assert.equal(summary.steps[2].badge, '560 tokens');
  assert.equal(summary.steps[2].durationMs, 23000);
  assert.equal(workLogMod.formatStepDuration(summary.steps[2].durationMs), '23s');
  assert.equal(summary.steps[3].title, 'Reading');
  assert.equal(summary.steps[3].badge, 'src/App.tsx');
  assert.equal(summary.steps[4].kind, 'done');
  assert.equal(summary.steps[4].title, 'Wrote answer');
  assert.equal(summary.totalDurationMs, 24000);

  const liveSummary = workLogMod.summarizeWorkLog(
    [
      { text: 'Starting...', at: 1000 },
      { text: 'Thinking... 1 tokens', at: 1200 },
    ],
    true,
  );
  assert.equal(liveSummary.steps.at(-1).title, 'Thinking…');
  assert.equal(liveSummary.steps.at(-1).badge, '1 token');
  assert.equal(liveSummary.steps.at(-1).live, true);

  // Boilerplate chat turns without tools do not surface redundant Work log rows
  const chatOnly = workLogMod.summarizeWorkLog(
    [
      { text: 'Starting...', at: 1000 },
      { text: 'Read your message', at: 1050 },
      { text: 'Thinking... 120 tokens', at: 3000 },
      { text: 'Wrote answer', at: 4000 },
    ],
    false,
  );
  assert.equal(workLogMod.hasMeaningfulWorkSteps(chatOnly.steps), false);
  assert.equal(workLogMod.hasMeaningfulWorkSteps(summary.steps), true, 'file/tool step makes Work log meaningful');
});

test('Preview sidebar subbar, HTML Preview/Code toggle, header context meter, unseen preview cue, and responsive split threshold hold', () => {
  const panel = read('src/components/ArtifactPanel.tsx');
  const toolbar = read('src/components/ChatToolbar.tsx');
  const telemetry = read('src/components/TelemetryPopover.tsx');
  const resize = read('src/components/PreviewResizeHandle.tsx');
  const deliver = read('src/components/Deliverables.tsx');
  const chat = read('src/screens/Chat.tsx');
  const tasks = read('src/screens/Tasks.tsx');

  assert.match(panel, /className="artifact-subbar"/);
  assert.match(panel, /className="artifact-kind-badge"/);
  assert.match(panel, /label:\s*'Preview'[\s\S]*?label:\s*'Code'/);
  assert.match(panel, /label:\s*'Read'[\s\S]*?label:\s*'Source'/);
  assert.match(toolbar, /<HeaderContextMeter session=\{session\} open=\{performance.open\}[^>]*onToggle=\{performance.toggle\}[^>]*pinned=\{performance.pinned\}/);
  assert.match(chat,/PerformancePanel session=\{session\} replyId=\{performance.replyId\}/);
  assert.match(toolbar, /openFiles[\s\S]*?onSelect\(FILES_ID\);[\s\S]*?Files[\s\S]*?\{fileCount\}/, 'Files lives inside the chat options dropdown, opens the conversation index, and reports its count');
  assert.match(telemetry, /liveDecodeTps[\s\S]*?tok\/s/);
  assert.match(toolbar, /className="st-btn st-btn--icon chat-preview-toggle"/);
  assert.match(toolbar, /data-unseen=\{unseenPreview \|\| undefined\}/);
  assert.doesNotMatch(toolbar, /chat-preview-toggle__label/, 'preview toggle uses clean icon without text');
  assert.match(telemetry, /export function HeaderContextMeter/);
  assert.match(telemetry, /className="header-context-meter"/);
  assert.match(telemetry, /className="header-speed-group"/);
  assert.match(telemetry, /ppts/);
  assert.match(resize, /className="preview-resize-handle__grip"/);
  assert.match(deliver, /className="fcard__preview"/);
  assert.match(chat, /splitWidth >= \(selectedRun \|\| planShown \|\| browserShown \? 760 : 840\)/);
  assert.doesNotMatch(chat, /<ChatTelemetry\b/, 'bottom telemetry strip moved to header');
  assert.match(chat, /!m\.reasoning && workLog && hasMeaningfulWorkSteps\(workLog\.steps\)/, 'Work log never stacks below ReasoningBlock');
  assert.match(tasks, /className="task-cadence-badge"/);
});

test('Markdown file/path split coloring, nested step lists, hidden FolderChip after initial choice, and minimal composer controls hold', async () => {
  const mdSrc = read('src/components/Markdown.tsx');
  const folderSrc = read('src/components/FolderChip.tsx');
  const toolbarSrc = read('src/components/ChatToolbar.tsx');
  const usageSrc = read('src/components/UsageDashboard.tsx');
  const controlsSrc = read('src/components/ComposerControls.tsx');
  const chatSrc = read('src/screens/Chat.tsx');

  assert.match(mdSrc, /export function parseInlineFileRef/);
  assert.match(mdSrc, /className="md-code md-code--file"/);
  assert.match(mdSrc, /className="md-file__dir"/);
  assert.match(mdSrc, /className="md-file__name"/);
  assert.match(mdSrc, /className="md-file__loc"/);
  assert.match(mdSrc, /function parseList\(/);

  // FolderChip shows on every new chat before messages exist, then tucks away; changing folders lives in ChatToolbar's 3-dots menu
  assert.match(folderSrc, /if \(!missing && hasMessages\) return null;/);
  assert.match(toolbarSrc, /chooseChatFolder\(/);
  assert.doesNotMatch(controlsSrc, /chooseChatFolder\(/);

  assert.match(chatSrc, /<h2 id="chat-invitation" tabIndex=\{-1\}>\{tr\("What are we working on\?"\)\}<\/h2>/);
  assert.match(chatSrc, /<ChatStart ready=\{canChat\} drafting=\{drafting\}/);
  assert.doesNotMatch(chatSrc, /<UsageDashboard/);
  assert.doesNotMatch(toolbarSrc, /Usage dashboard/, 'chat options dropdown stays minimal: Files, Response settings, and Download session log');
  assert.match(usageSrc, /usage-heatmap/);

  // Composer order: + -> thinking effort -> mode -> spacer -> DictationControl, and conditional icon-only Send
  const addIdx = controlsSrc.indexOf('className="composer-add"');
  const effortIdx = controlsSrc.indexOf('className="composer-choice composer-effort"');
  const modeIdx = controlsSrc.indexOf('className="composer-choice composer-mode"');
  const micIdx = controlsSrc.indexOf('<DictationControl');
  assert.ok(addIdx > 0 && effortIdx > addIdx && modeIdx > effortIdx && micIdx > modeIdx, 'composer controls follow + -> thinking -> mode -> mic');
  assert.match(chatSrc, /className="composer-send"/);
  assert.match(chatSrc, /className="composer-stop"/);

  // Direct Quote + named Branch dialog without 3-dots MessageMenu, interactive file/folder buttons, and wider measure
  assert.doesNotMatch(chatSrc, /function MessageMenu/);
  assert.match(chatSrc, /name="quote"/);
  assert.match(chatSrc, /id="branch-chat-name"/);
  assert.match(mdSrc, /className="md-file__dir md-file__dir--btn"/);
  assert.match(mdSrc, /className="md-file__name md-file__name--btn"/);
  assert.doesNotMatch(read('src/styles/liquid.css'), /--st-measure:\s*88ch;/);
});



