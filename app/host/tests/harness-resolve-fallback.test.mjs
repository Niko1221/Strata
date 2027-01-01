import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

function makeHarness(dir, { withModules = true, badManifest = false } = {}) {
  mkdirSync(join(dir, 'lib'), { recursive: true });
  writeFileSync(join(dir, 'lib', 'bin.js'), '// stub\n');
  writeFileSync(join(dir, 'package.json'), JSON.stringify({ name: 'test-harness', version: '0.2.1-alpha.3' }));
  if (withModules) mkdirSync(join(dir, 'node_modules'), { recursive: true });
  if (badManifest) writeFileSync(join(dir, 'BUNDLE.json'), '{not-valid-json');
}

test('#12731: resolveHarness falls through a broken or incomplete earlier candidate to an intact later candidate', t => {
  const root = mkdtempSync(join(tmpdir(), 'strata-harness-fallback-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  // Candidate 1 (bundledDir): has lib/bin.js but missing node_modules (partial in-place update).
  const broken = join(root, 'broken');
  makeHarness(broken, { withModules: false });

  // Candidate 2 (componentsDir/harness): intact Harness.
  const components = join(root, 'components');
  const intact = join(components, 'harness');
  makeHarness(intact, { withModules: true });

  const resolved = resolveHarness({ env: {}, bundledDir: broken, componentsDir: components });
  assert.equal(resolved.ok, true, JSON.stringify(resolved));
  assert.equal(resolved.dir, intact);
  assert.equal(resolved.version, '0.2.1-alpha.3');

  // If the earlier candidate has a damaged strata-component.json, still falls through to intact candidate.
  const damaged = join(root, 'damaged');
  makeHarness(damaged, { withModules: true, badManifest: true });
  const resolved2 = resolveHarness({ env: {}, bundledDir: damaged, componentsDir: components });
  assert.equal(resolved2.ok, true, JSON.stringify(resolved2));
  assert.equal(resolved2.dir, intact);

  // If NO candidate is intact, returns the specific failure reason from the first broken candidate.
  const failed = resolveHarness({ env: {}, bundledDir: broken, componentsDir: join(root, 'empty-components') });
  assert.equal(failed.ok, false);
  assert.match(failed.reason, /no installed dependencies/i);
});

test('#12731: host emits agent-unavailable notice even when standalone visual browser handles a web prompt', () => {
  const indexSrc = readFileSync(fileURLToPath(new URL('../server/index.mjs', import.meta.url)), 'utf8');
  const noticeAt = indexSrc.indexOf("code: 'agent-unavailable'");
  const visualAt = indexSrc.indexOf('runVisualBrowserTurn({');
  assert.ok(noticeAt > 0 && visualAt > 0, 'both markers exist in index.mjs');
  assert.ok(noticeAt < visualAt, 'agent-unavailable notice must be emitted before standalone visual browser fallback');
});
