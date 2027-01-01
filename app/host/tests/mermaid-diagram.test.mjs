import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ensureSvgStandalone,
  isMermaidLanguage,
  mermaidThemeFor,
  sanitizeMermaidSvg,
  streamingMermaidCandidates,
} from '../src/lib/mermaid-diagram.ts';

test('G-25 (#12477): isMermaidLanguage recognizes mermaid & mmd fences and rejects other languages', () => {
  assert.equal(isMermaidLanguage('mermaid'), true);
  assert.equal(isMermaidLanguage('MERMAID'), true);
  assert.equal(isMermaidLanguage('mermaid title="Flow"'), true);
  assert.equal(isMermaidLanguage('mmd'), true);
  assert.equal(isMermaidLanguage('typescript'), false);
  assert.equal(isMermaidLanguage('mermaid-js'), false);
  assert.equal(isMermaidLanguage(''), false);
  assert.equal(isMermaidLanguage(null), false);
});

test('G-25 (#12477): streamingMermaidCandidates trims incomplete trailing lines while streaming, strict when closed', () => {
  const partial = 'flowchart TD\n  A[Start] --> B[Build]\n  B --> C[Te';
  const streaming = streamingMermaidCandidates(partial, true);
  assert.ok(streaming.length >= 2, 'streaming mode yields trimmed fallback candidates');
  assert.equal(streaming[0], partial);
  assert.equal(streaming[1], 'flowchart TD\n  A[Start] --> B[Build]');

  const closed = streamingMermaidCandidates(partial, false);
  assert.deepEqual(closed, [partial], 'closed fence must be strict and never silently drop broken lines');
});

test('G-25 (#12477): sanitizeMermaidSvg strips XSS vectors (script, img, image, on* handlers, javascript: URLs)', () => {
  const hostile = `<svg viewBox="0 0 100 100" onload="alert(1)"><script>alert(2)</script><img src="https://evil.example/x.png"/><image href="https://evil.example/y.png"/><a xlink:href="javascript:alert(3)"><rect onclick="alert(4)" width="10" height="10"/></a></svg>`;
  const clean = sanitizeMermaidSvg(hostile);
  assert.ok(clean.startsWith('<svg'));
  assert.equal(/<script/i.test(clean), false);
  assert.equal(/<img/i.test(clean), false);
  assert.equal(/<image/i.test(clean), false);
  assert.equal(/\bon(?:load|click)\s*=/i.test(clean), false);
  assert.equal(/javascript:/i.test(clean), false);
  assert.ok(clean.includes('<rect'));
});

test('G-25 (#12477): mermaidThemeFor and ensureSvgStandalone', () => {
  assert.equal(mermaidThemeFor('dark', false), 'dark');
  assert.equal(mermaidThemeFor('light', true), 'default');
  assert.equal(mermaidThemeFor('system', true), 'dark');
  assert.equal(mermaidThemeFor(null, false), 'default');

  const standalone = ensureSvgStandalone('<svg viewBox="0 0 10 10"><a xlink:href="#ok"/></svg>');
  assert.ok(standalone.startsWith('<?xml version="1.0" encoding="UTF-8"?>'));
  assert.ok(standalone.includes('xmlns="http://www.w3.org/2000/svg"'));
  assert.ok(standalone.includes('xmlns:xlink="http://www.w3.org/1999/xlink"'));
});
