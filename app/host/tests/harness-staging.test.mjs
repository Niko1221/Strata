/**
 * The staged Harness keeps every package its plugins import (tester report 2026-10-17: Linux and Mac agent chats failed with
 * "session/create ... waiting for workflowEngine" because the other-OS prune removed @deepseek-ai/dsh-win32-process).
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, sep } from 'node:path';
import { isHarnessCodePackage, isOtherOsBinaryFolder, lostPackages, missingHarnessImports, pruneStaged, stagedPackages } from '../../desktop/scripts/harness-prune.mjs';
import { UNUSED_PACKAGES } from '../../desktop/scripts/harness-unused-packages.mjs';
import { mkdtempSync as tempDir, mkdirSync as makeDir, readdirSync as listDir, rmSync as removeDir, writeFileSync as put } from 'node:fs';
import { tmpdir as tempRoot } from 'node:os';
import { dirname as parentOf, join as path } from 'node:path';

const nm = (...p) => ['harness', 'node_modules', ...p].join(sep);

test('the Harness own code packages are never pruned, on any platform', () => {
  for (const platform of ['linux', 'darwin', 'win32']) {
    for (const name of ['dsh-win32-process', 'dsh-darwin-thing', 'dsh-linux-thing', 'dsh-sandbox-windows-acl']) {
      assert.equal(isOtherOsBinaryFolder(platform, name, nm('@deepseek-ai', name)), false, `${platform}: ${name}`);
    }
  }
  assert.equal(isHarnessCodePackage(nm('@deepseek-ai', 'dsh-win32-process')), true);
  assert.equal(isHarnessCodePackage(nm('@deepseek-ai', 'dsh-win32-process', 'lib')), false);
});

test('other systems prebuilt binaries are still dropped', () => {
  assert.equal(isOtherOsBinaryFolder('linux', 'sharp-win32-x64', nm('@img', 'sharp-win32-x64')), true);
  assert.equal(isOtherOsBinaryFolder('linux', 'musl', nm('@deepseek-ai', 'node-addon-system-linux-x64', 'bin', 'musl')), true);
  assert.equal(isOtherOsBinaryFolder('darwin', 'win32-x64', nm('node-pty', 'prebuilds', 'win32-x64')), true);
  assert.equal(isOtherOsBinaryFolder('win32', 'linux-x64', nm('node-pty', 'prebuilds', 'linux-x64')), true);
  // this platform's own binaries stay
  assert.equal(isOtherOsBinaryFolder('linux', 'linux-x64', nm('node-pty', 'prebuilds', 'linux-x64')), false);
});

test('missingHarnessImports names a package a plugin imports that is not staged', () => {
  const root = mkdtempSync(join(tmpdir(), 'strata-stage-'));
  try {
    const scope = join(root, 'node_modules', '@deepseek-ai');
    mkdirSync(join(scope, 'dsh-subprocess-local', 'lib'), { recursive: true });
    writeFileSync(join(scope, 'dsh-subprocess-local', 'lib', 'index.js'), 'import { x } from "@deepseek-ai/dsh-win32-process";\nawait import("@deepseek-ai/dsh-here");\n');
    mkdirSync(join(scope, 'dsh-here'), { recursive: true });
    assert.deepEqual(missingHarnessImports(root), [{ from: 'dsh-subprocess-local', missing: '@deepseek-ai/dsh-win32-process' }]);
    mkdirSync(join(scope, 'dsh-win32-process'), { recursive: true });
    assert.deepEqual(missingHarnessImports(root), []);
  } finally { rmSync(root, { recursive: true, force: true }); }
});

test('a staged Harness (STRATA_HARNESS_DIR) has every package its plugins import', { skip: !process.env.STRATA_HARNESS_DIR && 'STRATA_HARNESS_DIR is not set to a built Harness' }, () => {
  assert.deepEqual(missingHarnessImports(process.env.STRATA_HARNESS_DIR), []);
});

test('a staged Harness (STRATA_HARNESS_DIR) ships no source files and no package that nothing loads', { skip: !process.env.STRATA_HARNESS_DIR && 'STRATA_HARNESS_DIR is not set to a built Harness' }, () => {
  const root = process.env.STRATA_HARNESS_DIR, staged = stagedPackages(root);
  assert.deepEqual(UNUSED_PACKAGES.filter(name => staged.has(name)), []);
  const sources = listDir(root, { recursive: true }).filter(f => /\.(?:tsx?|[mc]ts|c|cc|cpp|h|hpp|map|pdb)$/i.test(f) && !/(?:^|[\\/])notice\./.test(f));   // a Harness that was staged before harness-prune.mjs knew better still has three files notice.*
  assert.equal(sources.length, 0, sources.slice(0, 5).join('\n'));
});

function tree(t, base, files) {
  const top = tempDir(path(tempRoot(), 'strata-prune-')); t.after(() => removeDir(top, { recursive: true, force: true }));
  const root = path(top, base, 'harness');
  for (const [name, text] of Object.entries(files)) { const f = path(root, name); makeDir(parentOf(f), { recursive: true }); put(f, text); }
  return root;
}
const all = (dir, at = '') => listDir(dir, { withFileTypes: true }).flatMap(e => e.isDirectory() ? all(path(dir, e.name), at + e.name + '/') : [at + e.name]).sort();
const sample = {
  'node_modules/some-lib/package.json': '{"name":"some-lib"}', 'node_modules/some-lib/dist/android/index.js': '1', 'node_modules/some-lib/dist/a.d.ts': '', 'node_modules/some-lib/src/a.ts': '',
  'node_modules/some-lib/README.md': '', 'node_modules/some-lib/LICENSE.md': '', 'node_modules/some-lib/dist/notice.d.ts': '', 'node_modules/some-lib/dist/notice.js.map': '', 'node_modules/some-lib/src/notice.ts': '', 'node_modules/some-lib/docs/x.js': '1', 'node_modules/node-pty/prebuilds/win32-x64/pty.node': '', 'node_modules/node-pty/prebuilds/win32-arm64/pty.node': '',
  'node_modules/node-pty/prebuilds/linux-x64/pty.node': '', 'node_modules/node-pty/build/Release/conpty/conpty.dll': '', 'node_modules/unused/index.js': '1',
};

test('the name of the build folder does not decide what is shipped', t => {
  const kept = ['build-a', 'native-build/lib'].map(base => { const root = tree(t, base, sample); pruneStaged(root, { platform: 'win32', unused: ['unused'] }); return all(root); });
  assert.deepEqual(kept[0], ['node_modules/node-pty/prebuilds/win32-x64/pty.node', 'node_modules/some-lib/LICENSE.md', 'node_modules/some-lib/dist/android/index.js', 'node_modules/some-lib/package.json']);
  assert.deepEqual(kept[1], kept[0]);
});

test('the prune leaves no folder that it emptied, and never says it deleted what is still there', t => {
  const dirs = dir => listDir(dir, { withFileTypes: true }).filter(e => e.isDirectory()).flatMap(e => [path(dir, e.name), ...dirs(path(dir, e.name))]);
  const more = { ...sample, 'node_modules/@only/unused/index.js': '1', 'node_modules/some-lib/types/deep/a.d.ts': '' }, options = { platform: 'win32', unused: ['unused', '@only/unused'] };
  const plain = tree(t, 'plain', more); pruneStaged(plain, options);
  assert.deepEqual(dirs(plain).filter(d => !listDir(d).length), []);
  // rmSync of Node 24.12 does nothing under such a name on Windows; a Node that can delete there must give the same files.
  const odd = tree(t, 'J\u00fcrgen', more); let refused = '';
  try { pruneStaged(odd, options); } catch (error) { refused = error.message; }
  if (refused) assert.match(refused, /could not delete .*plain letters/); else assert.deepEqual(all(odd), all(plain));
});

test('lostPackages names a third-party package and a native package that a rule removed, and code that needs a package of the unused list', t => {
  const root = tree(t, 'x', {
    'node_modules/ripgrep/package.json': '{"name":"ripgrep","optionalDependencies":{"@vscode/ripgrep-win32-x64":"1","@vscode/ripgrep-linux-x64":"1"}}', 'node_modules/ripgrep/index.js': 'x',
    'node_modules/@vscode/ripgrep-win32-x64/package.json': '{}', 'node_modules/tool/package.json': '{"name":"tool","dependencies":{"open":"1"}}', 'node_modules/tool/index.js': 'import x from "fflate/node";',
    'node_modules/tool/client.js': 'import x from "ui-only";', 'node_modules/open/package.json': '{}', 'node_modules/fflate/package.json': '{}', 'node_modules/ui-only/package.json': '{}',
  });
  const before = stagedPackages(root);
  assert.deepEqual(lostPackages(root, before, [], 'win32'), []);
  for (const n of ['@vscode/ripgrep-win32-x64', 'open', 'fflate', 'ui-only']) removeDir(path(root, 'node_modules', n), { recursive: true });
  assert.ok(!lostPackages(root, before, [], 'linux').some(p => p.missing === '@vscode/ripgrep-win32-x64'), 'an optional package for another system goes on purpose');
  assert.deepEqual(lostPackages(root, before, ['fflate', 'ui-only'], 'win32').sort((a, b) => a.missing < b.missing ? -1 : 1), [{ from: 'ripgrep', missing: '@vscode/ripgrep-win32-x64' }, { from: 'tool', missing: 'fflate' }, { from: 'tool', missing: 'open' }]);
});
