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
    '.first-chat-starter__icon',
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

  const hintLine = chat
    .split('\n')
    .find((line) => line.includes('showNoModelHint('));
  assert.ok(hintLine, 'showNoModelHint status line exists');
  assert.match(hintLine, /role="status"/);
  assert.match(hintLine, /className="composer__hint-action"/);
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
  assert.match(aside, /<\/section><div className="native-api-link"><Btn[\s\S]*?>\{tr\("Connect an API model"\)\}<\/Btn><\/div>$/);
  assert.doesNotMatch(aside, /<section className="st-card">[^<]*<div className="model-files__actions">[^<]*Connect an API model/);

  // NativeModels clears loadedError on family/version switch and passes onDismiss
  const familyPick = models.match(/<FamilySwitch[\s\S]*?onPick=\{([\s\S]*?)\}\/>/);
  assert.ok(familyPick && familyPick[1].includes("setLoadedError('')"), 'FamilySwitch onPick clears loadedError');
  const versionPick = models.match(/<VersionPicker[\s\S]*?onSelect=\{([\s\S]*?)\}\s+onOwnGguf/);
  assert.ok(versionPick && versionPick[1].includes("setLoadedError('')"), 'VersionPicker onSelect clears loadedError');
  assert.match(models, /<ErrorNotice message=\{loadedError\}[^\n]*onDismiss=\{\(\) => setLoadedError\(''\)\}\/>/);
  assert.match(models, /<ErrorNotice message=\{error\}[^\n]*onDismiss=\{\(\) => setError\(''\)\}\/>/);

  // Serving & Skills wire onDismiss={() => setError('')}
  const servingDismisses = serving.match(/<ErrorNotice message=\{error\}[^\n]*onDismiss=\{\(\) => setError\(''\)\}\/>/g) ?? [];
  assert.equal(servingDismisses.length, 5, 'all 5 transient ErrorNotice instances in Serving.tsx support dismiss');
  const skillsDismisses = skills.match(/<ErrorNotice message=\{error\}[^\n]*onDismiss=\{\(\) => setError\(''\)\}\/>/g) ?? [];
  assert.equal(skillsDismisses.length, 2, 'both ErrorNotice instances in Skills.tsx support dismiss');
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

  // Studio CodeFenceBlock with human language badge, wrap toggle, line numbers, and labelled CopyBtn
  assert.match(lang, /export function codeLanguageLabel/);
  assert.match(md, /className="st-code__lang"/);
  assert.match(md, /st-code__wrap/);
  assert.match(md, /<CopyBtn[^>]*\bshowLabel\b/);
  assert.match(copy, /showLabel\s*\?\s*'st-code__copy'\s*:\s*'st-btn--icon'/);
});

