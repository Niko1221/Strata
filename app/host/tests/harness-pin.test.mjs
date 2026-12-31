// The Harness every installer ships (app/desktop/harness-pin.json): one commit and one list of patches on Windows, Linux and macOS. 0.2.23 and 0.2.24 shipped
// three different bundles (the Windows installer had commit null and one of the three patches, so #5964 and #6014, both Windows reports, never reached it).
// tools/packaging/check_harness_bundle.py checks a finished installer against the pin; this file checks that the pin is what the staging code produces.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { HARNESS_BUDGET_PATCH, patchStagedHarnessBudget } from '../../desktop/scripts/harness-budget.mjs';
import { HARNESS_SEARCH_PATCH, patchStagedHarnessSearch } from '../../desktop/scripts/harness-search-partial.mjs';
import { HARNESS_MCP_SESSION_PATCH, patchStagedHarnessMcpSession } from '../../desktop/scripts/harness-mcp-session.mjs';
import { HARNESS_SHELL_PATCH, patchStagedHarnessShell } from '../../desktop/scripts/harness-shell-command.mjs';
import { HARNESS_SESSION_LINK_PATCH, patchStagedHarnessSessionLink } from '../../desktop/scripts/harness-session-link.mjs';
import { HARNESS_LINE_ENDS_PATCH, patchStagedHarnessLineEnds } from '../../desktop/scripts/harness-line-ends.mjs';
import { HARNESS_WEB_FETCH_PATCH, patchStagedHarnessWebFetch } from '../../desktop/scripts/harness-web-fetch.mjs';
import { HARNESS_WEB_PAGE_PATCH, patchStagedHarnessWebPage } from '../../desktop/scripts/harness-web-page.mjs';
import { HARNESS_PROTOCOL_PATCHES } from '../../desktop/scripts/harness-model-protocols.mjs';

import { HARNESS_USAGE_PATCHES } from '../../desktop/scripts/harness-usage.mjs';
import { HARNESS_START_PATCHES } from '../../desktop/scripts/harness-start.mjs';
const pin = JSON.parse(readFileSync(new URL('../../desktop/harness-pin.json', import.meta.url), 'utf8'));
const stageScript = fileURLToPath(new URL('../../desktop/scripts/stage-harness.mjs', import.meta.url));
const fixture = name => readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const cases = [
  [HARNESS_BUDGET_PATCH, patchStagedHarnessBudget, 'pi-ai-1.1.0-simple-options.js.fixture'],
  [HARNESS_SEARCH_PATCH, patchStagedHarnessSearch, 'dsh-tool-fs-search-0.2.1-alpha.3-index.js.fixture'],
  [HARNESS_MCP_SESSION_PATCH, patchStagedHarnessMcpSession, 'dsh-mcp-client-0.2.1-alpha.3-index.js.fixture'],
  [HARNESS_SHELL_PATCH, patchStagedHarnessShell, 'dsh-pwsh-local-0.2.1-alpha.3-index.js.fixture'],
  [HARNESS_SESSION_LINK_PATCH, patchStagedHarnessSessionLink, 'dsh-session-persistence-jsonl-0.2.1-alpha.3-index.js.fixture'],
  [HARNESS_LINE_ENDS_PATCH, patchStagedHarnessLineEnds, 'dsh-fs-local-0.2.1-alpha.3-index.js.fixture'],
  [HARNESS_WEB_FETCH_PATCH, patchStagedHarnessWebFetch, 'dsh-web-fetch-http-0.2.1-alpha.3-index.js.fixture'],
  [HARNESS_WEB_PAGE_PATCH, patchStagedHarnessWebPage, 'dsh-tool-web-0.2.1-alpha.3-index.js.fixture'],
];

test('the pin names a full commit, the Harness version and all patches in staging order', () => {
  assert.match(pin.commit, /^[0-9a-f]{40}$/);
  assert.equal(pin.version, '0.2.1-alpha.3');
  assert.deepEqual(pin.patches.map(p => p.id), [...cases.map(([patch]) => patch.id), ...HARNESS_START_PATCHES.map(p => p.id), ...HARNESS_PROTOCOL_PATCHES.map(p => p.id), ...HARNESS_USAGE_PATCHES.map(p => p.id)]);
  assert.equal(new Set(pin.patches.map(p => p.file)).size, pin.patches.length, 'one patch for each file');
});

for (const [patch, apply, fixtureName] of cases) {
  test(`staging ${patch.id} on the pinned dependency gives exactly the pinned package, file and bytes`, t => {
    const root = mkdtempSync(join(tmpdir(), 'strata-harness-pin-'));
    t.after(() => rmSync(root, { recursive: true, force: true }));
    const file = join(root, patch.file);
    mkdirSync(join(file, '..'), { recursive: true });
    writeFileSync(file, fixture(fixtureName));
    writeFileSync(join(root, 'node_modules', ...patch.package.split('/'), 'package.json'), JSON.stringify({ name: patch.package, version: patch.version }));
    const provenance = apply(root);
    const pinned = pin.patches.find(p => p.id === patch.id);
    assert.ok(pinned, `${patch.id} is in the pin`);
    assert.equal(provenance.package, pinned.package);
    assert.equal(provenance.file, pinned.file);
    assert.equal(provenance.afterSha256, pinned.afterSha256, 'the pin is out of date: the patch now produces other bytes');
  });
}

function checkout(t, { empty = false } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-harness-pin-src-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  mkdirSync(join(dir, 'apps', 'cli', 'lib'), { recursive: true });
  writeFileSync(join(dir, 'apps', 'cli', 'lib', 'bin.js'), '// not a Harness\n');
  const git = (...a) => spawnSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid', ...a], { cwd: dir, encoding: 'utf8' });
  if (!empty) { git('init', '-q'); git('add', '-A'); git('commit', '-q', '-m', 'x'); }
  return { dir, head: empty ? null : git('rev-parse', 'HEAD').stdout.trim() };
}
const stage = (src, out, env = {}, ...more) => spawnSync(process.execPath, [stageScript, '--src', src, '--out', out, ...more], { encoding: 'utf8', env: { ...process.env, STRATA_HARNESS_COMMIT: '', ...env } });

test('staging refuses a checkout that is not at the pinned commit, before anything is built', t => {
  const { dir, head } = checkout(t);
  const out = join(dir, 'out');
  const r = stage(dir, out);
  assert.equal(r.status, 3, r.stderr);
  assert.match(r.stderr, new RegExp(`Harness ${head} is not the pinned ${pin.commit}`));
  assert.throws(() => readFileSync(join(out, 'BUNDLE.json')), 'nothing was staged');
});

test('staging refuses a STRATA_HARNESS_COMMIT that is not the checkout HEAD, even when it is the pinned one', t => {
  const { dir, head } = checkout(t);
  const r = stage(dir, join(dir, 'out'), { STRATA_HARNESS_COMMIT: pin.commit });
  assert.equal(r.status, 3, r.stderr);
  assert.match(r.stderr, new RegExp(`STRATA_HARNESS_COMMIT ${pin.commit} is not the checkout's HEAD ${head}`));
});

test('staging without a git checkout takes the commit from STRATA_HARNESS_COMMIT and still enforces the pin', t => {
  const { dir } = checkout(t, { empty: true });
  const r = stage(dir, join(dir, 'out'), { STRATA_HARNESS_COMMIT: 'b'.repeat(40) });
  assert.equal(r.status, 3, r.stderr);
  assert.match(r.stderr, /is not the pinned/);
  const none = stage(dir, join(dir, 'out'));
  assert.equal(none.status, 3, none.stderr);
  assert.match(none.stderr, /commit is unknown/);
});
