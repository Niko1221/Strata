/** Tests for Unicode-safe Markdown conversation export. */
import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');

async function loadExportModule() {
  const bundle = await build({
    stdin: {
      contents: "export * from './src/lib/session-export.ts';",
      resolveDir: root,
      loader: 'ts',
    },
    bundle: true,
    write: false,
    platform: 'node',
    format: 'cjs',
  });
  const mod = { exports: {} };
  new Function('require', 'module', 'exports', bundle.outputFiles[0].text)(
    createRequire(import.meta.url),
    mod,
    mod.exports,
  );
  return mod.exports;
}

const lib = await loadExportModule();

test('markdownFilename preserves Unicode letters and strips invalid filename chars', () => {
  assert.equal(lib.markdownFilename('测试对话: A/B*?'), '测试对话-A-B.md');
  assert.equal(lib.markdownFilename('***'), 'chat.md');
  assert.equal(lib.markdownFilename('école'), 'école.md');
  assert.equal(lib.markdownFilename('e\u0301cole'), 'école.md');
  assert.equal(lib.markdownFilename('नमस्ते'), 'नमस्ते.md');
  const astral = lib.markdownFilename('a' + '𠀀'.repeat(40));
  assert.equal(astral.isWellFormed(), true);
  assert.equal(astral, 'a' + '𠀀'.repeat(40) + '.md');
  const longAstral = lib.markdownFilename('𠀀'.repeat(90));
  assert.equal(longAstral.isWellFormed(), true);
  assert.equal(Array.from(longAstral.slice(0, -3)).length, 80);
});

test('sessionMarkdown preserves reasoning details blocks, role headings, and errors', () => {
  const md = lib.sessionMarkdown({
    id: 's1',
    title: 'Architecture Notes',
    createdAt: '2026-12-30T00:00:00Z',
    updatedAt: '2026-12-30T00:01:00Z',
    workspace: 'default',
    tokensIn: 10,
    tokensOut: 20,
    messages: [
      { id: 'm1', role: 'user', content: 'Draw a flow', at: '2026-12-30T00:00:00Z' },
      { id: 'm2', role: 'assistant', reasoning: 'Step 1', content: 'Done.', at: '2026-12-30T00:00:05Z' },
      { id: 'm3', role: 'assistant', local: true, content: 'Saved snapshot.', at: '2026-12-30T00:00:06Z' },
      { id: 'm4', role: 'assistant', content: '', error: 'Timed out', at: '2026-12-30T00:00:07Z' },
    ],
  });
  assert.match(md, /^# Architecture Notes/m);
  assert.match(md, /## User\n\nDraw a flow/);
  assert.match(md, /<details>\n<summary>Reasoning<\/summary>\n\nStep 1\n\n<\/details>/);
  assert.match(md, /## Note\n\nSaved snapshot\./);
  assert.match(md, /> Timed out/);

  const toolbar = readFileSync(resolve(root, 'src/components/ChatToolbar.tsx'), 'utf8');
  assert.match(toolbar, /exportConversation/);
  assert.match(toolbar, /tr\("Export as Markdown"\)/);
});
