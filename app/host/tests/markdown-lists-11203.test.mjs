import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');
const built = await build({
  stdin: {
    contents: [
      "import React from 'react';",
      "import { renderToStaticMarkup } from 'react-dom/server';",
      "import { Markdown } from './src/components/Markdown.tsx';",
      "export const render = (text) => renderToStaticMarkup(React.createElement(Markdown, { text }));",
    ].join('\n'),
    resolveDir: root,
    loader: 'ts',
  },
  bundle: true,
  write: false,
  platform: 'node',
  format: 'cjs',
  jsx: 'automatic',
  external: ['katex', 'katex/dist/katex.min.css'],
  plugins: [{ name: 'stub', setup(b) {
    b.onResolve({ filter: /^\.\/ui$/ }, () => ({ path: 'ui', namespace: 'test-stub' }));
    b.onLoad({ filter: /.*/, namespace: 'test-stub' }, () => ({ contents: 'export const Dialog = () => null; export const IconBtn = () => null; export const Btn = () => null; export const Icon = () => null;' }));
  } }],
});
const mod = { exports: {} };
new Function('require', 'module', 'exports', built.outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
const { render } = mod.exports;
const ols = text => render(text).match(/<ol[^>]*>/g);

test('#11203: desktop Markdown preserves explicit start numbers and continues blank-line-separated 1., 1., 1. lists', () => {
  assert.deepEqual(ols('1. First\n\n1. Second\n\n\n1. Third'), ['<ol>', '<ol start="2">', '<ol start="3">']);
  assert.deepEqual(ols('1. First\n\n2. Second\n\n3. Third'), ['<ol>', '<ol start="2">', '<ol start="3">']);
  assert.deepEqual(ols('4. Fourth\n5. Fifth'), ['<ol start="4">']);
  assert.deepEqual(ols('1. First\n2. Second\n\n1. New list'), ['<ol>', '<ol>']);
  assert.deepEqual(ols('1. First\n\nParagraph break\n\n1. New list'), ['<ol>', '<ol>']);
  assert.deepEqual(ols('1. First\n\n1) Separate style\n2) Next'), ['<ol>', '<ol>']);
});
