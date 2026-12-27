// The rows Strata switches off, compared with a staged Harness (STRATA_HARNESS_DIR). stage-strata-harness.mjs runs this file on every staged copy.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { UNUSED_ROWS, buildProfile } from '../server/agent/profile.mjs';
import { SEARCH_PROVIDERS } from '../server/agent/tools-settings.mjs';

const harness = process.env.STRATA_HARNESS_DIR, skip = harness ? false : 'Set STRATA_HARNESS_DIR to a staged Harness.';
const local = [{ id: 'a', baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', context: 32768 }];
const scratch = t => { const dir = mkdtempSync(join(tmpdir(), 'strata-weight-')); t.after(() => rmSync(dir, { recursive: true, force: true })); return dir; };

test('the profile switches off every unused row once, and never api-remotes (without it every approval ends as denied)', () => {
  const entries = JSON.parse(buildProfile({ local }).patch.split('\n').slice(1).join('\n'));
  const off = entries.filter(e => e.disabled === true).map(e => e.id);
  assert.equal(new Set(UNUSED_ROWS).size, UNUSED_ROWS.length);
  assert.equal(UNUSED_ROWS.length, 89);
  for (const id of UNUSED_ROWS) assert.equal(off.filter(x => x === id).length, 1, id);
  assert.ok(!off.includes('api-remotes'));
});

test('every row that is switched off exists in the Harness, and api-remotes stays on', { skip }, t => {
  const dir = scratch(t), profile = buildProfile({ local });
  mkdirSync(join(dir, 'home')); writeFileSync(join(dir, 'p.yml'), profile.patch);
  const dump = spawnSync(process.execPath, [join(harness, 'lib/bin.js'), '--profile', 'web', '--patch', join(dir, 'p.yml'), '--dump-config'], { cwd: dir, encoding: 'utf8', maxBuffer: 64e6, env: { ...process.env, ...profile.env, DSH_HOME: join(dir, 'home') } });
  assert.equal(dump.status, 0, dump.stderr.slice(-400));
  const rows = new Map(dump.stdout.split(/^- (?=id:)/m).slice(1).map(b => [/^id:\s*['"]?([^'"\s]+)/.exec(b)[1], b]));   // top rows only; a preset holds rows of its own
  // These three cost the person most: a copy of the project at every turn, a file that grows with every turn, a failed save at every new chat.
  for (const id of ['workspace-changes', 'session-turn-outline', 'config-editor']) assert.ok(UNUSED_ROWS.includes(id), id);
  const field = (id, re) => re.test(rows.get(id) ?? '');
  assert.deepEqual(UNUSED_ROWS.filter(id => !field(id, /\n {2}name:/)), [], 'a new Harness renamed these rows');
  assert.deepEqual(UNUSED_ROWS.filter(id => !field(id, /\n {2}disabled: true\b/)), [], 'these rows are still on');
  assert.ok(field('api-remotes', /\n {2}name:/) && !field('api-remotes', /\n {2}disabled: true\b/), 'api-remotes carries the question for approval');
});

// stage-strata-harness.mjs runs this one on every staged copy: no import names these packages, so its import check cannot miss them.
test('every row that is on has its package in the Harness, with all tools and each search service', { skip }, t => {
  const dir = scratch(t), staged = createRequire(join(harness, 'lib/bin.js')), on = new Map();
  const collect = (node, where) => { for (const v of Object.values(node ?? {})) if (v && typeof v === 'object' && v.disabled !== true) {
    if (typeof v.id === 'string' && String(v.name).startsWith('@')) on.set(v.name, where + ': ' + v.id);
    collect(v, where);
  } };
  mkdirSync(join(dir, 'home'));
  for (const provider of SEARCH_PROVIDERS) {
    const tools = { off: new Set(), search: { provider, key: 'k' }, browserEnabled: true, browserPath: 'x', browserCli: 'x', hasInstructionTools: true, hasCommandTools: true, runAsAdminEnabled: true, toolFile: 'x', servers: { a: { command: 'x' }, b: { url: 'http://127.0.0.1:9/mcp' } } };
    const profile = buildProfile({ local, tools, workingMemory: true }), file = join(dir, provider + '.yml'); writeFileSync(file, profile.patch);
    const dump = spawnSync(process.execPath, [join(harness, 'lib/bin.js'), '--profile', 'web', '--patch', file, '--dump-config'], { cwd: dir, encoding: 'utf8', maxBuffer: 64e6, env: { ...process.env, ...profile.env, DSH_HOME: join(dir, 'home') } });
    assert.equal(dump.status, 0, dump.stderr.slice(-400));
    collect(staged('yaml').parse(dump.stdout, { logLevel: 'silent' }), provider);
  }
  for (const name of ['@deepseek-ai/dsh-web-search-deepseek', '@deepseek-ai/dsh-tool-web', '@deepseek-ai/dsh-mcp-client']) assert.ok(on.has(name), 'top rows and rows of the preset are read: ' + name);
  const lost = [...on].filter(([name]) => { try { staged.resolve(name); return false; } catch { return true; } });
  assert.deepEqual(lost, [], 'a package that is loaded was dropped, see app/desktop/scripts/harness-unused-packages.mjs');
});
