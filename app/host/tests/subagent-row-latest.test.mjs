/** Tests for helper latest-step preview and pending-steer badge (#9908). */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const root = resolve(import.meta.dirname, '..');

async function loadSubagentRow() {
  const out = await build({
    entryPoints: [resolve(root, 'src/components/SubagentRow.tsx')],
    bundle: true, write: false, platform: 'node', format: 'cjs', jsx: 'automatic',
    external: ['react', 'react-dom', 'react/jsx-runtime'],
    loader: { '.json': 'json' },
    plugins: [{
      name: 'stubs',
      setup(b) {
        b.onResolve({ filter: /^\.\/ui$/ }, () => ({ path: 'ui', namespace: 'stub' }));
        b.onLoad({ filter: /.*/, namespace: 'stub' }, () => ({
          contents: 'export const Btn = ({ children, ...p }) => null; export const Dialog = () => null;',
          loader: 'js',
        }));
      },
    }],
  });
  const require = createRequire(resolve(root, 'package.json'));
  const mod = { exports: {} };
  new Function('module', 'exports', 'require', out.outputFiles[0].text)(mod, mod.exports, require);
  return { mod: mod.exports, require };
}

const { mod, require } = await loadSubagentRow();
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');

test('SubagentRow renders latest step preview on non-panel rows and truncates long steps cleanly (#9908)', () => {
  const longSaid = 'A'.repeat(20) + 'B'.repeat(170);
  const agent = {
    id: 'h1',
    name: 'Researcher',
    description: 'Inspecting workspace',
    status: 'working',
    tokens: 420,
    durationMs: 1200,
    steps: [
      { verb: 'Read', target: 'foo.ts' },
      { said: longSaid },
    ],
  };
  const rowHtml = renderToStaticMarkup(React.createElement(mod.SubagentRow, { agent, sessionId: 's1' }));
  assert.match(rowHtml, /subagent-row__latest/);
  assert.ok(rowHtml.includes('…' + longSaid.slice(-159)));

  const panelHtml = renderToStaticMarkup(React.createElement(mod.SubagentRow, { agent, sessionId: 's1', panel: true }));
  assert.doesNotMatch(panelHtml, /subagent-row__latest/);
});

test('SubagentRow marks unsaved sent messages as waiting for the next step and skips local state when historySaved is false', () => {
  const src = readFileSync(resolve(root, 'src/components/SubagentRow.tsx'), 'utf8');
  assert.match(src, /if \(result\.historySaved !== false\) setSentMessages/);
  assert.match(src, /Waiting for the next step/);
  assert.match(src, /pendingIds\.has\(item\.id\)/);
});
