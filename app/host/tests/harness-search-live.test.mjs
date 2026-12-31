// The search tools in the real gateway with the shipped ripgrep and a scripted model: what reaches the model from a folder with secrets and a blocked folder.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import { createWorkspaceIndexManager } from '../server/workspace-index.mjs';
import { HARNESS_SEARCH_PATCH } from '../../desktop/scripts/harness-search-partial.mjs';

const opts = { skip: !process.env.STRATA_HARNESS_DIR, timeout: 100_000 };
async function rig(t) {
  const worker = await startScriptedWorker({ chunkDelayMs: 1, echoChars: 4000 }), dir = mkdtempSync(join(tmpdir(), 'search-live-')), ws = join(dir, 'ws'); mkdirSync(ws);
  let saved = {}; const settings = createAgentTools({ read: () => saved, write: v => { saved = v; }, dataDir: dir }), first = [];
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768, slots: 2 }], connections: () => [], env: process.env, startTimeoutMs: 90_000, tools: () => settings.profileView() });
  t.after(async () => { for (const f of first) await f(); await bridge.close(); await worker.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  const put = (f, text) => { mkdirSync(dirname(join(ws, f)), { recursive: true }); writeFileSync(join(ws, f), text + '\n'); };
  /** One tool call in Manual without a card. Returns the result as the model reads it. */
  const call = async (name, args) => {
    const frames = [], from = worker.requests.length;
    await bridge.runTurn({ chatId: 'c', message: `SCRIPT:call ${name} ${JSON.stringify(args)}`, workspacePath: ws, mode: 'manual', onFrame: f => frames.push(f) });
    assert.equal(frames.at(-1)?.type, 'done', JSON.stringify(frames.at(-1)));
    assert.ok(!frames.some(f => f.type === 'agent-tool' && f.tool.state === 'proposed'), 'no card');
    const { content } = worker.requests.slice(from).map(q => JSON.parse(q.raw)).filter(q => q.messages.at(-1).role === 'tool').at(-1).messages.at(-1);
    return typeof content === 'string' ? content : content.map(p => p.text).join('');
  };
  return { worker, dir, ws, settings, put, call, first };
}

/** These need the patch of this app in the Harness. An older staged Harness gets a clear sentence instead of a riddle. */
const { patches } = process.env.STRATA_HARNESS_DIR ? JSON.parse(readFileSync(join(process.env.STRATA_HARNESS_DIR, 'BUNDLE.json'), 'utf8')) : { patches: [] };
const needs = patch => assert.ok(patches.some(p => p.id === patch.id), 'The Harness in STRATA_HARNESS_DIR lacks ' + patch.id + '. Stage it again with the scripts of this app.');

test('app/[id] is found as the person and glob write it, a long line shows its match, and a left-out log is told', opts, async t => {
  needs(HARNESS_SEARCH_PATCH);
  const r = await rig(t), id = process.platform === 'win32' ? 'app\\[id]\\page.js' : 'app/[id]/page.js';
  r.put('app/[id]/page.js', 'const total = 1'); r.put('app/[user-id]/page.js', 'const total = 2'); r.put('bundle.js', 'a=1;'.repeat(2000) + 'computeTax(9);' + 'a=1;'.repeat(2000)); r.put('.gitignore', '*.log'); r.put('app/x[1]/part.js', 'const total = 3'); r.put('logs/run.log', 'hidden words');
  for (const pattern of ['app/[id]/*.js', 'app/\\[id]/*.js', '**/[id]/page.js', id]) assert.equal((await r.call('glob', { pattern })).trim(), id, pattern);
  assert.match(await r.call('glob', { pattern: 'app/[user-id]/*.js' }), /user-id/); assert.match(await r.call('glob', { pattern: 'app/x\\[1]/*.js' }), /part\.js/, 'only the first bracket escaped, inside a name');
  assert.match(await r.call('grep', { pattern: 'const total', include: 'app/[id]/*.js' }), /^Found 1 match\s[\s\S]*const total = 1/);
  assert.match(await r.call('grep', { pattern: 'computeTax' }), /Line 1: \.\.\. .*computeTax\(9\).* \(line truncated\)/);
  assert.match(await r.call('grep', { pattern: 'hidden words' }), /^No matches found\s+\(Files named in \.gitignore were not searched\. Name one in path to search it\.\)/);
  assert.match(await r.call('grep', { pattern: 'hidden words', path: 'logs/run.log' }), /^Found 1 match/);
});

test('files with Windows line ends and in the old code page are searched like others, and a glob is found as models write it', opts, async t => {
  needs(HARNESS_SEARCH_PATCH);
  const r = await rig(t), glob = async (pattern, path) => (await r.call('glob', { pattern, ...path && { path } })).trim().replaceAll('\\', '/');
  r.put('lf.js', 'import a from "a"\nimport b from "b";\n}'); r.put('crlf.js', 'import a from "a"\r\nimport b from "b";\r\n}\r'); r.put('web [1]/src/deep/one.js', 'one'); r.put('web [1]/top.js', 'one');
  writeFileSync(join(r.ws, 'old.txt'), Buffer.from('ein K\u00e4ufer\r\n', 'latin1')); writeFileSync(join(r.ws, 'new.txt'), 'ein K\u00e4ufer\n');
  for (const [pattern, line] of [['^\\}$', 3], ['b";$', 2], ['import .*[^;]$', 1]]) { const text = await r.call('grep', { pattern }); assert.match(text, /^Found 2 matches/, pattern); assert.equal(text.match(new RegExp('Line ' + line + ':', 'g')).length, 2, pattern); }
  assert.match(await r.call('grep', { pattern: '"a"\\r?$', include: './*.js' }), /^Found 2 matches/); assert.match(await r.call('grep', { pattern: 'K\u00e4ufer' }), /^Found 2 matches[^]*new\.txt[^]*old\.txt|^Found 2 matches[^]*old\.txt[^]*new\.txt/);
  const one = 'web [1]/src/deep/one.js';
  for (const [pattern, path] of [['./web [1]/src/**/*.js'], ['src/**/*.js', 'web [1]'], ['src/deep/*.js', join(r.ws, 'web [1]')], ['web [1]/src/**', 'web [1]'], [join(r.ws, 'web [1]', 'src').replaceAll('\\', '/') + '/**/*.js'], ['../ws/web [1]/src/**'], ['*.js', 'web [1]/src']]) assert.equal(await glob(pattern, path), one, pattern + ' in ' + path);
  assert.equal(await glob('./*.js', 'web [1]'), 'web [1]/top.js'); assert.match(await r.call('grep', { pattern: 'one', path: 'web [1]', include: 'src/**/*.js' }), /^Found 1 match/);
  assert.match(await glob('../other/*.js'), /is outside the folder that is searched\. Nothing was searched\. Send ".+other\/" as path and "\*\.js" as the glob\./);
});

test('a broad search brings .github and leaves the text of secret files out; a file named directly and the names of glob are as before', opts, async t => {
  const r = await rig(t), secret = ['.npmrc', '.git-credentials', '.env', '.ENV.local', '.aws/credentials', '.ssh/id_rsa', '.ssh/config', 'certs/server.pem', '.credentials.yaml'], open = ['a.js', '.github/workflows/ci.yml', '.env.example', '.ssh/id_rsa.pub'];
  secret.forEach((f, i) => r.put(f, `needle SECRETVALUE${i}`)); open.forEach(f => r.put(f, 'needle fine'));
  const broad = await r.call('grep', { pattern: 'needle' });
  assert.match(broad, /^Found 4 matches/); assert.doesNotMatch(broad, /SECRETVALUE/);
  for (const f of open) assert.ok(broad.includes(f.replaceAll('/', process.platform === 'win32' ? '\\' : '/')), f);
  for (const args of [{ include: '.env*' }, { include: '**/*' }, { path: '.' }, { path: r.ws }, { path: '.aws' }, { path: '.ssh' }]) assert.doesNotMatch(await r.call('grep', { pattern: 'needle', ...args }), /SECRETVALUE/, JSON.stringify(args));
  assert.match(await r.call('grep', { pattern: 'needle', path: '.env' }), /SECRETVALUE2/, 'the gate decides about a file that the call names');
  const names = await r.call('glob', { pattern: '**/*' });
  assert.match(names, /\.npmrc/); assert.doesNotMatch(names, /SECRETVALUE/);
  const words = JSON.parse(r.worker.requests.at(-1).raw).tools.find(x => x.function.name === 'grep').function.description;
  assert.match(words, /Skips \.env, key and locked files\./);
});

test('a named folder that is left out says so under every spelling; one bad .gitignore line and one locked file do not fail the search', { ...opts, skip: opts.skip || process.platform !== 'win32' && 'spellings and locks of Windows' }, async t => {
  const r = await rig(t);
  r.put('a.js', 'needle open'); r.put('.aws/credentials', 'needle SECRETVALUE1'); r.put('.env/Lib/lib.py', 'needle venv'); r.put('sub/.gitignore', '{a,b\n{c,d');
  symlinkSync(join(r.ws, '.aws'), join(r.ws, 'cloud'), 'junction');
  for (const path of ['.aws', '.aws.', 'cloud', '.aws::$INDEX_ALLOCATION', '.env/Lib']) assert.match(await r.call('grep', { pattern: 'needle', path }), /^No matches found\s+\(This folder is left out of searches/, path);
  assert.match(await r.call('grep', { pattern: 'needle', path: '.env/Lib/lib.py' }), /needle venv/);
  const script = join(r.dir, 'hold.ps1'); writeFileSync(script, "$f=[IO.File]::Open($args[0],'Open','ReadWrite','None'); 'held'; Start-Sleep 60\n"); r.put('held.db', 'x');
  const holder = spawn('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script, join(r.ws, 'held.db')], { stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
  r.first.push(() => holder.kill()); await new Promise(ok => holder.stdout.once('data', ok));
  assert.match(await r.call('grep', { pattern: 'needle' }), /^Found 1 match\s[\s\S]*needle open[\s\S]*1 file or folder could not be read and was skipped: \.\/held\.db/);
});

test('the name of a blocked folder that cannot be read is not printed', { ...opts, skip: opts.skip || process.platform !== 'win32' && 'rights of Windows' }, async t => {
  const r = await rig(t), me = execFileSync('whoami.exe', { encoding: 'utf8' }).trim(), acl = (...a) => execFileSync('icacls.exe', [join(r.ws, 'plans-2027'), ...a], { encoding: 'utf8' });
  r.put('a.txt', 'needle here'); r.put('plans-2027/x.txt', 'needle HIDDENWORD'); acl('/deny', me + ':(RD)'); r.first.push(() => acl('/remove:d', me));
  assert.match(await r.call('glob', { pattern: '**/*.txt' }), /was skipped: \.\/plans-2027\./, 'nothing is blocked yet');
  r.settings.update({ blockedFolders: { add: join(r.ws, 'plans-2027') } });
  for (const [tool, pattern] of [['glob', '**/*.txt'], ['grep', 'needle']]) { const text = await r.call(tool, { pattern }); assert.match(text, /a\.txt[\s\S]*1 file or folder could not be read and was skipped\. Its/); assert.doesNotMatch(text, /plans-2027/); }
});

test('workspace_search keeps no text of secret files', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'search-index-')), ws = join(dir, 'ws'), index = createWorkspaceIndexManager({ dataDir: join(dir, 'data') });
  t.after(async () => { await index.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  const put = (f, text) => { mkdirSync(dirname(join(ws, f)), { recursive: true }); writeFileSync(join(ws, f), text + '\n'); }, find = () => index.searchWorkspace({ workspacePath: ws, query: 'needleword', limit: 20 }).results;
  const secret = ['.credentials.yaml', '.ENV.json', 'app/.env.local.yaml', 'id_rsa.txt', 'keys/id_ed25519.txt', '.aws/x.json'], open = ['a.ts', 'src/environment.ts', '.eslintrc.json', 'credentials.md'];
  secret.forEach((f, i) => put(f, 'needleword: SECRETVALUE' + i)); open.forEach(f => put(f, 'needleword fine'));
  const found = await find(); assert.deepEqual(found.map(x => x.file).sort(), [...open].sort()); assert.doesNotMatch(JSON.stringify(found), /SECRETVALUE/);
});

test('a search that is saved in full holds no secret line either', opts, async t => {
  const r = await rig(t);
  r.put('open.txt', Array.from({ length: 400 }, (_, i) => 'needle open ' + i).join('\n')); r.put('.npmrc', Array.from({ length: 400 }, (_, i) => 'needle SECRETVALUE ' + i).join('\n'));
  const text = await r.call('grep', { pattern: 'needle' });
  assert.match(text, /Found 250 of 400 matches/); assert.doesNotMatch(text, /SECRETVALUE/);
  const saved = readFileSync(/stored at: (.+?grep-results[^\s"]*\.txt)/.exec(text)?.[1] ?? assert.fail(text.slice(-500)), 'utf8');
  assert.match(saved, /needle open 399/, 'the whole result was saved'); assert.doesNotMatch(saved, /SECRETVALUE/);
});

test('a file held open by another program: named in an open folder, only counted in a blocked one', { ...opts, skip: opts.skip || process.platform !== 'win32' && 'only Windows closes a file that is held open' }, async t => {
  const r = await rig(t);
  r.put('a.txt', 'needle here'); r.put('held.db', 'needle held'); r.put('private/heldname-0815.txt', 'needle HIDDENWORD');
  const script = join(r.dir, 'hold.ps1');
  writeFileSync(script, "$f=$args|%{[IO.File]::Open($_,'Open','ReadWrite','None')}; 'held'; Start-Sleep 80\n");
  const holder = spawn('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script, join(r.ws, 'held.db'), join(r.ws, 'private', 'heldname-0815.txt')], { stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
  r.first.push(() => holder.kill()); await new Promise(ok => holder.stdout.once('data', ok));
  const free = await r.call('grep', { pattern: 'needle' });
  assert.match(free, /needle here/); assert.match(free, /2 files or folders could not be read and were skipped: .*held\.db/); assert.match(free, /heldname-0815/, 'nothing is blocked yet');
  r.settings.update({ blockedFolders: { add: join(r.ws, 'private') } });
  const closed = await r.call('grep', { pattern: 'needle' });
  assert.match(closed, /needle here/); assert.match(closed, /2 files or folders could not be read and were skipped: [^,]*held\.db, \.\.\.\. Their/); assert.doesNotMatch(closed, /heldname|HIDDENWORD/);
});
