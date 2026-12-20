import assert from 'node:assert/strict';
import test from 'node:test';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');
const source = `
  import React from 'react';
  import { renderToStaticMarkup } from 'react-dom/server';
  import { Markdown, splitMarkdownSegments } from './src/components/Markdown.tsx';
  export { splitMarkdownSegments };
  export { splitPreview } from './src/lib/preview-render.ts';
  export const render = text => renderToStaticMarkup(React.createElement(Markdown, { text }));
`;
const bundle = await build({
  stdin: { contents: source, resolveDir: root, loader: 'ts' },
  bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic', loader: { '.css': 'empty' },
});
const mod = { exports: {} };
new Function('require', 'module', 'exports', bundle.outputFiles[0].text)(createRequire(import.meta.url), mod, mod.exports);
const { render, splitMarkdownSegments, splitPreview } = mod.exports;

const backticks = length => '`'.repeat(length);
const triple = backticks(3);
const four = backticks(4);

test('a same-line triple-backtick span leaves the following answer as prose', () => {
  const html = render(['Before.', '', triple + 'text' + triple, '', 'AFTER-1234'].join('\n'));
  assert.doesNotMatch(html, /class="st-code"/);
  assert.match(html, /<p><code class="md-code">text<\/code><\/p><p>AFTER-1234<\/p>/);
});

test('a shorter or annotated delimiter does not close a longer block', () => {
  const html = render([four, triple, 'inside', triple, four + ' still inside', four, 'AFTER-1234'].join('\n'));
  assert.equal((html.match(/class="st-code"/g) ?? []).length, 1);
  assert.match(html, /<pre[\s\S]*inside[\s\S]*still inside[\s\S]*<\/pre><\/div><p>AFTER-1234<\/p>/);
});

test('a longer tilde fence closes a tilde block while a backtick fence stays in its body', () => {
  const html = render(['~~~text', triple, 'inside', '~~~~  ', 'AFTER-1234'].join('\r\n'));
  assert.equal((html.match(/class="st-code"/g) ?? []).length, 1);
  assert.match(html, /<pre[\s\S]*inside[\s\S]*<\/pre><\/div><p>AFTER-1234<\/p>/);
});

const splitters = {
  streaming: splitMarkdownSegments,
  preview: text => splitPreview(text, 100).map(s => s.text),
};
for (const [name, split] of Object.entries(splitters)) {
  test(`the ${name} split keeps the whole fence together`, () => {
    const padding = Array.from({ length: 10 }, (_, i) => 'lead ' + i).join('\n');
    const inside = [
      four + 'text', 'begin specimen', triple, 'long body ' + 'x'.repeat(650),
      '', 'middle specimen', triple, 'end specimen', four,
    ].join('\n');
    const input = [padding, inside, '', 'outside specimen'].join('\n');
    const pieces = split(input);
    assert.ok(pieces.length >= 2);
    const piece = pieces.find(part => part.includes('begin specimen'));
    assert.ok(piece?.includes(inside));
    assert.ok(!piece.includes('outside specimen'));
  });
}

test('a fence indented inside a list item is still a code block (#9422: models indent fences by 4 or more spaces)', () => {
  const html = render(['1. Run this:', '', '    ' + triple + 'bash', '    echo hi', '    ' + triple, '', 'AFTER-1234'].join('\n'));
  assert.equal((html.match(/class="st-code"/g) ?? []).length, 1);
  assert.match(html, /echo hi[\s\S]*<\/pre>[\s\S]*AFTER-1234/);
});
