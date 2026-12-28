// The rows Strata switches off, the log of the Harness, and the settings of tool servers. The gateway tests need a staged Harness (STRATA_HARNESS_DIR).
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { UNUSED_ROWS, buildProfile, mcpRows, mcpSkippedNotices } from '../server/agent/profile.mjs';
import { SEARCH_PROVIDERS } from '../server/agent/tools-settings.mjs';
import { documentsFromRegistry } from '../server/model-directory-default.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { removeFolder } from './helpers/stop-host.mjs';

const harness = process.env.STRATA_HARNESS_DIR, skip = harness ? false : 'Set STRATA_HARNESS_DIR to a staged Harness.';
const local = [{ id: 'a', baseUrl: 'http://127.0.0.1:9/v1', modelId: 'm', context: 32768 }];
const scratch = t => { const dir = mkdtempSync(join(tmpdir(), 'strata-weight-')); t.after(() => removeFolder(dir)); return dir; };

test('two long names of one tool server that start alike keep their own values', () => {
  const env = {};
  const [env1, web] = mcpRows({
    azure: { command: 'x', env: { AZURE_OPENAI_CHAT_DEPLOYMENT_NAME: 'my-deployment', AZURE_OPENAI_CHAT_DEPLOYMENT_KEY: 'the-secret' } },
    web: { url: 'http://127.0.0.1:9/mcp', headers: { 'X-Company-Gateway-Client-Name': 'plain', 'X-Company-Gateway-Client-Secret': 'hidden' } },
  }, env);
  const value = token => env[/^@@JS:process\.env\.(\w+)@@$/.exec(token)[1]];
  assert.deepEqual(Object.values(env1.config.env).map(value), ['my-deployment', 'the-secret']);
  assert.deepEqual(Object.values(web.config.headers).map(value), ['plain', 'hidden']);
  // dsh-subprocess hides variables from the agent's shell by these words
  assert.ok(Object.keys(env).every(name => /KEY|PASSWORD|SECRET|TOKEN/.test(name)));
});

test('a person\'s server with the name of one of the app\'s own is reported, not replaced without a word', () => {
  const tools = { off: new Set(), search: { provider: 'builtin', key: '' }, browserEnabled: true, browserPath: 'C:/x/chrome.exe', browserCli: 'C:/x/cli.js', hasCommandTools: true, toolFile: 'C:/t.json', runAsAdminEnabled: true,
    servers: { browser: { command: 'x' }, 'strata-commands': { command: 'x' }, strata_admin: { command: 'x' }, mine: { command: 'x' } } };
  const profile = buildProfile({ local, tools });
  assert.deepEqual(profile.mcpSkipped, ['browser', 'strata-commands', 'strata_admin'].map(name => ({ name, why: 'duplicate' })));
  assert.match(mcpSkippedNotices(profile.mcpSkipped)[0].message, /browser, strata-commands, strata_admin/);
  const ids = JSON.parse(profile.patch.split('\n').slice(1).join('\n')).flatMap(e => e.insert ?? []).map(r => r.id);
  assert.equal(new Set(ids).size, ids.length);
  assert.ok(ids.includes('mcp-server-mine'));
  assert.deepEqual(buildProfile({ local, tools: { ...tools, browserEnabled: false } }).mcpSkipped.map(s => s.name), ['strata-commands', 'strata_admin'], 'without the app\'s browser the person\'s server is used');
});

test('a server called resources takes no row of upstream\'s own, and two long names that start alike are two servers', () => {
  const skipped = [], rows = mcpRows({ resources: { command: 'x' }, 'company-documentation-search': { command: 'x' }, 'company-documentation-secure': { command: 'x' } }, {}, skipped);
  assert.deepEqual(skipped, [], 'the whole name counts, not its first 24 letters');
  assert.ok(!rows.some(r => r.id === 'mcp-resources'), 'upstream\'s own row of that name stays');
  assert.equal(new Set(rows.map(r => r.id)).size, 3);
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
  assert.ok(field('mcp-resources', /\n {2}name:/) && field('mcp-resources', /\n {2}disabled: true\b/), 'three tools for the resources of tool servers, which only servers of the person have');
  assert.doesNotMatch(buildProfile({ local, tools: { off: new Set(), search: { provider: 'builtin', key: '' }, servers: { mine: { command: 'x' } } } }).patch, /mcp-resources/);
  assert.match(dump.stdout, /sampleOverCapGlobResults: true/, 'a search for files with too many hits shows a sample of all folders');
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

test('a helper that ends leaves no warning in harness.log', { skip, timeout: 120000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-weight-')), ws = join(dir, 'ws'), log = join(dir, 'agent', 'harness.log'); mkdirSync(ws);
  const worker = await startScriptedWorker({ chunkDelayMs: 1 });
  const agent = createAgentBridge({ dataDir: dir, connections: () => [], startTimeoutMs: 90000, localInstances: () => [{ id: 'm', label: 'Scripted', modelId: 'scripted-model', baseUrl: worker.url, context: 32768 }] });
  t.after(async () => { await agent.close(); await worker.close(); await removeFolder(dir); });
  await agent.runTurn({ chatId: 'c', workspacePath: ws, mode: 'bypass', message: 'SCRIPT:call workflow ' + JSON.stringify({ script: 'return await agent("SCRIPT:echo kid");', meta: { name: 'one', description: 'x' } }), onFrame() {} });
  assert.ok(worker.requests.some(r => r.raw.includes('SCRIPT:echo kid') && !r.raw.includes('SCRIPT:call workflow')), 'the helper ran');
  let text = '';
  for (let i = 0; i < 25 && !/listener threw/.test(text); i++) { await new Promise(r => setTimeout(r, 100)); if (existsSync(log)) text = readFileSync(log, 'utf8'); }
  assert.doesNotMatch(text, /listener threw/);
});

test('harness.log names a broken tool server while the gateway runs, and holds no secret and no start fault', { skip, timeout: 120000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-weight-')), ws = join(dir, 'ws'), log = join(dir, 'agent', 'harness.log'); mkdirSync(ws);
  const worker = await startScriptedWorker({ chunkDelayMs: 1 });
  const agent = createAgentBridge({ dataDir: dir, connections: () => [], startTimeoutMs: 90000, localInstances: () => [{ id: 'm', label: 'Scripted', modelId: 'scripted-model', baseUrl: worker.url, context: 32768,
    mcpServers: { deadserver: { command: process.execPath, args: ['-e', 'console.error(process.env.MY_PASS); process.exit(7)'], env: { MY_PASS: 'very-secret-value' } } } }] });
  t.after(async () => { await agent.close(); await worker.close(); await removeFolder(dir); });   // one hook: the folder goes last
  await agent.runTurn({ chatId: 'c', workspacePath: ws, mode: 'manual', message: 'SCRIPT:echo yes', onFrame() {} });
  let text = '';
  for (let i = 0; i < 100 && !/deadserver/.test(text); i++) { await new Promise(r => setTimeout(r, 100)); if (existsSync(log)) text = readFileSync(log, 'utf8'); }
  assert.match(text, /warn mcp-client: .*deadserver/);
  assert.ok(!text.includes('very-secret-value'));
  assert.doesNotMatch(text, /did not activate|pending \(waiting/);
  assert.doesNotMatch(text, /ENOENT/, 'nothing that the build leaves out is read at the start (on Windows it was a SKILL.md)');
});

test('the Documents folder: the registry answers the usual case, everything unusual is left to PowerShell', () => {
  const usual = { env: { USERPROFILE: 'C:\\Users\\Ana' }, account: () => 'C:\\Users\\Ana', exists: () => true, run: () => '\r\nHKEY_CURRENT_USER\\x\r\n    Personal    REG_EXPAND_SZ    %USERPROFILE%\\Documents\r\n' };
  const value = v => ({ ...usual, run: () => `    Personal    REG_SZ    ${v}\r\n` });
  assert.equal(documentsFromRegistry(usual), 'C:\\Users\\Ana\\Documents');
  assert.equal(documentsFromRegistry(value('C:\\Users\\Ana\\OneDrive - Firm\\Documents')), 'C:\\Users\\Ana\\OneDrive - Firm\\Documents');
  for (const odd of [value('D:\\B\x81cher'), value('%NOPE%\\Documents'), value('Documents'), { ...usual, account: () => 'C:\\Users\\Bob' }, { ...usual, exists: () => false }, { ...usual, run: () => { throw Error('ENOENT'); } }])
    assert.equal(documentsFromRegistry(odd), null);
});
