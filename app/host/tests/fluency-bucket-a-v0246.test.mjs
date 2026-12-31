/**
 * Bucket A (A1–A12) Chat Fluency & Visual Fidelity regression suite (v0.2.46).
 * Covers scroll physics, StageChecklist width, ReasoningBlock deduplication,
 * C++/CUDA/Metal/systems previews & attachments, code-fence CLS stability,
 * Markdown <hr>/<h1>/<del>, typography & user bubble layout, code copy stability
 * & Light contrast, table polish, error icon alignment, split-panel toast clearance,
 * quote markdown stripping, and clean ready attachment chips.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { build, transform } from 'esbuild';
import { fileType } from '../server/agent/deliverables.mjs';
import { previewFile } from '../server/chat-files.mjs';

const ROOT = resolve(import.meta.dirname, '..');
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

const mdBundle = await build({
  stdin: {
    contents: [
      "import React from 'react';",
      "import { renderToStaticMarkup } from 'react-dom/server';",
      "import { Markdown, continuesParagraph } from './src/components/Markdown.tsx';",
      "export { continuesParagraph };",
      "export const renderMd = text => renderToStaticMarkup(React.createElement(Markdown, { text }));",
    ].join('\n'),
    resolveDir: ROOT,
    loader: 'ts',
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  jsx: 'automatic',
  external: ['katex', 'katex/dist/katex.min.css'],
  plugins: [{
    name: 'stub-ui',
    setup(b) {
      b.onResolve({ filter: /^\.\/ui$/ }, () => ({ path: 'ui', namespace: 'stub' }));
      b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
        contents: 'export const Dialog = () => null; export const IconBtn = () => null; export const Btn = () => null; export const Icon = () => null;',
      }));
    },
  }],
});
const mdMod = { exports: {} };
new Function('require', 'module', 'exports', mdBundle.outputFiles[0].text)(createRequire(import.meta.url), mdMod, mdMod.exports);
const { renderMd, continuesParagraph } = mdMod.exports;

test('A1: gentle upward scroll (-16px) detaches cleanly during streaming and Jump-to-Latest pill shows at > 64px', async () => {
  const f = await loadTs('src/lib/follow-scroll.ts');
  assert.equal(f.PILL_DISTANCE, 64);
  assert.equal(f.DETACH_DISTANCE, 400);
  // -16px upward trackpad wheel sets wasFollowing=false with msSinceInput<=INPUT_WINDOW_MS and distance<=FOLLOW_SLACK
  assert.equal(f.followAfterScroll(16, false, 12, true), false);
  assert.equal(f.followAfterScroll(f.FOLLOW_SLACK, false, f.INPUT_WINDOW_MS, true), false);
  // Active streaming growth under a following reader stays pinned (below DETACH_DISTANCE)
  assert.equal(f.followAfterScroll(80, true, 5_000, true), true);
  assert.equal(f.followAfterScroll(f.DETACH_DISTANCE + 1, true, 5_000, true), false);
  // Non-streaming scroll back to bottom resumes following
  assert.equal(f.followAfterScroll(0, false, 5_000, false), true);

  const chat = read('src/screens/Chat.tsx');
  assert.match(chat, /if \(pinned\.current\)\s*el\.scrollTop = el\.scrollHeight;\s*else\s*setAwayFromBottom\(page\.newer \|\| distanceFromBottom\(el\) > PILL_DISTANCE\);/);
  assert.match(chat, /else if \(e\.deltaY > 0 && distanceFromBottom\(e\.currentTarget\) <= FOLLOW_SLACK\) pinned\.current = true;/);
});

test('A2: collapsed StageChecklist moves -8px inset off .stage-card__head onto .stage-card:not([open]) so heading never self-truncates', () => {
  const css = read('src/styles/chat-live.css');
  assert.match(css, /\.chatcol \.stage-card \.stage-card__head\s*\{[^}]*margin-inline-start:\s*0;/s);
  assert.match(css, /\.chatcol \.st-msg \.stage-card:not\(\[open\]\)\s*\{[^}]*width:\s*fit-content;[^}]*max-width:\s*calc\(100% \+ 8px\);[^}]*margin-inline-start:\s*-8px;/s);
});

test('A3: ReasoningBlock omits duplicate workSteps whenever stageSummary is present', () => {
  const chat = read('src/screens/Chat.tsx');
  assert.match(chat, /<ReasoningBlock message=\{m\} workSteps=\{stageSummary \? undefined : workLog\?\.steps\} hasStageChecklist=\{hasStage\}\/>/);
});

test('A4: C++/CUDA/Metal/systems file extensions work in deliverables, sidebar preview, composer attachments, and language detection', async () => {
  const systemsExts = ['hpp', 'cuh', 'cu', 'cc', 'cxx', 'hxx', 'hh', 'c', 'h', 'cpp', 'cs', 'java', 'ps1', 'cmake', 'metal', 'hlsl', 'glsl', 'wgsl', 'zig', 'lua', 'scss', 'vue', 'svelte', 'graphql'];
  for (const ext of systemsExts) {
    assert.equal(fileType(`src/kernel.${ext}`), 'code', `.${ext} classified as code`);
  }
  for (const special of ['Dockerfile', 'Makefile', 'CMakeLists.txt']) {
    assert.equal(fileType(`proj/${special}`), 'code', `${special} classified as code`);
  }
  assert.equal(fileType('archive.zip'), 'other');

  // Preview server supports C++/CUDA/Metal AND falls back to UTF-8 text check for unknown plain-text extensions while rejecting binaries.
  const dir = mkdtempSync(join(tmpdir(), 'strata-a4-'));
  try {
    const root = join(dir, 'ws');
    mkdirSync(root);
    writeFileSync(join(root, 'q4_radix_arena.hpp'), '#pragma once\nstruct RadixBlockHeader { int ref_count; };\n');
    writeFileSync(join(root, 'q4_qsa_two_pass.cuh'), '__global__ void qsa_pass() {}\n');
    writeFileSync(join(root, 'kernel.metal'), 'kernel void k() {}\n');
    writeFileSync(join(root, 'CMakeLists.txt'), 'cmake_minimum_required(VERSION 3.24)\n');
    writeFileSync(join(root, 'trace.ptx'), '.version 8.0\n.target sm_90\n');
    writeFileSync(join(root, 'bundle.zip'), Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x00]));
    writeFileSync(join(root, 'raw.custombin'), Buffer.from([0x01, 0x00, 0x02, 0x03]));

    const hpp = previewFile(root, 'q4_radix_arena.hpp', 's1');
    assert.equal(hpp.kind, 'code');
    assert.match(hpp.text, /RadixBlockHeader/);
    assert.equal(hpp.note, undefined);

    const cuh = previewFile(root, 'q4_qsa_two_pass.cuh', 's1');
    assert.equal(cuh.kind, 'code');
    assert.match(cuh.text, /qsa_pass/);

    const metal = previewFile(root, 'kernel.metal', 's1');
    assert.equal(metal.kind, 'code');

    const cmake = previewFile(root, 'CMakeLists.txt', 's1');
    assert.equal(cmake.kind, 'code');

    const ptx = previewFile(root, 'trace.ptx', 's1');
    assert.equal(ptx.kind, 'text');
    assert.match(ptx.text, /\.version 8\.0/);

    assert.match(previewFile(root, 'bundle.zip', 's1').note, /no preview/);
    assert.match(previewFile(root, 'raw.custombin', 's1').note, /no preview/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }

  // Composer draft attachment whitelist accepts C++/CUDA/Metal/systems files without "Unsupported file type."
  const draft = await loadTs('src/lib/draft-files.ts');
  const testFiles = [
    new File(['#pragma once\n'], 'q4_radix_arena.hpp', { type: '' }),
    new File(['__global__ void f() {}\n'], 'q4_qsa_two_pass.cuh', { type: '' }),
    new File(['int main(){}\n'], 'main.cpp', { type: '' }),
    new File(['kernel void k(){}\n'], 'shader.metal', { type: '' }),
    new File(['Write-Host ok\n'], 'bench.ps1', { type: '' }),
    new File(['project(strata)\n'], 'CMakeLists.txt', { type: '' }),
  ];
  await draft.addDraftFiles('a4-owner', testFiles, { ok: false });
  const state = draft.draftFiles('a4-owner');
  assert.equal(state.issues.length, 0, `unexpected issues: ${JSON.stringify(state.issues)}`);
  assert.equal(state.files.length, testFiles.length);
  assert.ok(state.files.every(f => f.state === 'ready'));
  draft.clearDraftFiles('a4-owner');

  const attachCode = await transform(read('src/lib/chat-attach-file.ts'), { loader: 'ts', format: 'esm' });
  const { FILE_ACCEPT } = await import(`data:text/javascript;base64,${Buffer.from(attachCode.code).toString('base64')}`);
  for (const ext of ['.hpp', '.cuh', '.cu', '.cpp', '.c', '.h', '.cs', '.java', '.ps1', '.cmake', '.metal']) {
    assert.ok(FILE_ACCEPT.split(',').includes(ext), `FILE_ACCEPT includes ${ext}`);
  }

  const lang = await loadTs('src/lib/code-language.ts');
  assert.equal(lang.codeLanguage('q4_radix_arena.hpp', true), 'cpp');
  assert.equal(lang.codeLanguage('q4_qsa_two_pass.cuh', true), 'cpp');
  assert.equal(lang.codeLanguage('shader.metal', true), 'cpp');
  assert.equal(lang.codeLanguageLabel('cuh'), 'CUDA');
  assert.equal(lang.codeLanguageLabel('metal'), 'Metal');
});

test('A5: incomplete multi-line code fences render .code-preview + .syntax-gutter consistently with closed fences to eliminate CLS jump', () => {
  const lines = Array.from({ length: 8 }, (_, i) => `const v${i} = ${i};`).join('\n');
  const openHtml = renderMd('```ts\n' + lines);
  const closedHtml = renderMd('```ts\n' + lines + '\n```');

  assert.match(openHtml, /class="st-code__partial"/);
  assert.match(openHtml, /class="syntax-code code-preview\s*"/);
  assert.equal((openHtml.match(/class="syntax-gutter"/g) ?? []).length, 8, 'incomplete >=6-line fence renders 8 gutter cells');
  assert.equal((closedHtml.match(/class="syntax-gutter"/g) ?? []).length, 8, 'closed >=6-line fence renders 8 gutter cells');
  assert.match(closedHtml, /class="syntax-code code-preview\s*"/);

  const css = read('src/styles/chat-redesign.css');
  assert.match(css, /\.chatcol \.st-code pre\.syntax-code\.code-preview[\s\S]*?padding:\s*14px 0;/);
});

test('A6: Markdown renders real <hr>, real <h1>, and ~~strikethrough~~ <del>', async () => {
  const sample = [
    '# Title Level One',
    '',
    '## Section Level Two',
    '',
    '---',
    '',
    '***',
    '',
    '___',
    '',
    'Replaced ~~legacy static split tables~~ and kept `~~raw code~~` intact.',
  ].join('\n');
  const out = renderMd(sample);

  assert.match(out, /<h1>Title Level One<\/h1>/);
  assert.match(out, /<h2>Section Level Two<\/h2>/);
  assert.equal((out.match(/<hr class="md-hr"\/>/g) ?? []).length, 3);
  assert.doesNotMatch(out, /<p>---<\/p>/);
  assert.match(out, /<del>legacy static split tables<\/del>/);
  assert.match(out, /<code class="md-code">~~raw code~~<\/code>/);

  assert.equal(continuesParagraph(['Paragraph line', '---'], 1), false);
  assert.equal(continuesParagraph(['Paragraph line', '***'], 1), false);
  assert.equal(continuesParagraph(['Paragraph line', '___'], 1), false);

  const autolink = await loadTs('src/lib/autolink.ts');
  assert.ok(autolink.inlineParts('a ~~strike~~ b').includes('~~strike~~'));
});

test('A7: assistant prose tightens line-height to 1.62 and desktop user bubbles drop the 222px left reservation', () => {
  const css = read('src/styles/chat-redesign.css');
  assert.match(css, /\.chatcol \.st-msg--assistant > \.st-bubble\s*\{[^}]*line-height:\s*1\.62;/s);
  assert.doesNotMatch(css, /max-width:\s*calc\(100% - 222px\)/);
  assert.doesNotMatch(css, /flex-direction:\s*row-reverse/);
  assert.match(css, /\.chatcol \.st-msg--user \.st-msg__meta\s*\{[^}]*justify-content:\s*flex-end;/s);
});

test('A8–A11: copy button width lock, Light code surface/tokens, table polish, error alignment, and split-panel toast clearance', () => {
  const redesign = read('src/styles/chat-redesign.css');
  const liquid = read('src/styles/liquid.css');

  // A8: non-shifting Copy code button + Light #f4f6f9 code surface + ~13.5px scale
  assert.match(redesign, /\.chatcol \.st-code__actions > \.st-code__copy[\s\S]*?min-width:\s*6\.4rem;\s*justify-content:\s*center;/);
  assert.match(redesign, /:root:not\(\[data-theme='dark'\]\) \.chatcol \.st-code\s*\{\s*background:\s*#f4f6f9;/);
  assert.match(redesign, /font:\s*max\(13px,\s*\.84em\)\/1\.58 var\(--st-font-mono\);/);

  // A9: table th/code nowrap, 5% th tint + weight 600, hover-only Copy table
  assert.match(redesign, /\.chat-table \.md-table :is\(th, td \.md-code\)\s*\{\s*white-space:\s*nowrap;/);
  assert.match(redesign, /\.chat-table \.md-table th\s*\{[^}]*color:\s*var\(--st-ink\);[^}]*font-weight:\s*600;[^}]*background:\s*color-mix\(in srgb, var\(--st-ink\) 5%, transparent\);/s);
  assert.match(redesign, /\.chat-table > \.st-code__copy\s*\{[^}]*opacity:\s*0;/s);
  assert.match(redesign, /\.chat-table:is\(:hover, :focus-within\) > \.st-code__copy/);

  // A10: .error-notice icon top-aligned
  assert.match(liquid, /\.error-notice\s*\{\s*align-items:\s*flex-start;/);
  assert.match(liquid, /\.error-notice > svg\s*\{\s*flex:\s*none;\s*margin-top:\s*2px;/);

  // A11: .st-toasts shifted below split-panel subbar when preview is open
  assert.match(liquid, /\.app:has\(\.chatsplit\[data-preview='true'\]\) \.st-toasts\s*\{\s*top:\s*112px;/);
});

test('A12: cleanQuotePreview strips raw markdown delimiters and ready attachment chips omit green check icon', () => {
  const chatSrc = read('src/screens/Chat.tsx');
  const fnMatch = chatSrc.match(/export function cleanQuotePreview\(raw: string\): string \{[\s\S]*?\n\}/);
  assert.ok(fnMatch, 'cleanQuotePreview exported in Chat.tsx');
  const cleanQuotePreview = new Function('raw', fnMatch[0].replace(/^export function cleanQuotePreview\(raw: string\): string \{/, '').replace(/\}$/, ''));

  assert.equal(
    cleanQuotePreview('**single active tail block** (`< 64` tokens, ~~old renderer~~, see [spec](https://example.com))'),
    'single active tail block (< 64 tokens, old renderer, see spec)',
  );
  assert.equal(
    cleanQuotePreview('## Heading\n> quoted *italic* & __bold__\n---\n```ts\nconst x = 1;\n```\n| Col A | Col B |\n| --- | --- |\n| 1 | 2 |'),
    'Heading quoted italic & bold const x = 1; Col A · Col B 1 · 2',
  );

  const draftAtt = read('src/components/DraftAttachments.tsx');
  const btnBlock = draftAtt.slice(draftAtt.indexOf('className="composer-att__btn"'), draftAtt.indexOf('</button>', draftAtt.indexOf('className="composer-att__btn"')));
  assert.doesNotMatch(btnBlock, /name="check"/, 'ready attachment chip drops redundant green check icon');

  const draftCss = read('src/styles/draft-files.css');
  assert.doesNotMatch(draftCss, /\.composer-att__btn > svg:last-child\s*\{\s*color:\s*var\(--st-accent-text\)/);
});
