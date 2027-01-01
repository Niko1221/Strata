// #5964: one folder the person may not read blanked a whole glob / grep in the agent ("glob search failed (exit 2): rg: ...\locked: IO
// error ... (os error 5)"). The staged Harness's search module is patched at staging (app/desktop/scripts/harness-search-partial.mjs).
// The fixture is the exact MIT-licensed @deepseek-ai/dsh-tool-fs-search 0.2.1-alpha.3 lib/index.js (fixtures/dsh-tool-fs-search-LICENSE),
// run here with its Harness imports stubbed and a fake ripgrep subprocess: the module's own run, parse and render code is what is tested.
import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { tmpdir } from 'node:os';
import path, { join } from 'node:path';
import { runInNewContext } from 'node:vm';
import { HARNESS_SEARCH_PATCH, patchStagedHarnessSearch, patchedSearchSource } from '../../desktop/scripts/harness-search-partial.mjs';

const original = readFileSync(new URL('./fixtures/dsh-tool-fs-search-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

/** The module's code in a fresh context: imports become stubs, the exports are returned. */
function load(source) {
  const chain = new Proxy(function () {}, { get: () => chain, apply: () => chain });
  const exported = source.match(/^export \{([^}]*)\};?\s*$/m)[1].split(',').map(s => s.trim()).filter(Boolean);
  const code = source.replace(/^import .*;\n/gm, '').replace(/^export \{[^}]*\};?\s*$/m, '') + `\n({ ${exported.join(', ')} });`;
  class HarnessError extends Error { constructor(message, code, options) { super(message, options); this.code = code; } }
  // the head-retention contract the module reads (dsh-output-retention): text / truncated, items / kept / seen / truncated
  class TextRetainer { constructor({ maxBytes }) { this.max = maxBytes; this.text = ''; } push(t) { this.text += t; } finish() { const cut = Buffer.byteLength(this.text) > this.max; return { text: cut ? this.text.slice(0, this.max) : this.text, truncated: cut }; } }
  class ItemRetainer { constructor({ maxItems }) { this.max = maxItems; this.all = []; } push(i) { this.all.push(i); } finish() { const items = this.all.slice(0, this.max); return { items, kept: items.length, seen: this.all.length, truncated: this.all.length > this.max }; } }
  // the single-file runtime's way to ripgrep ("pkg" in process and an `-rg` sidecar): no dynamic import, and the fake spawn runs nothing
  const fakeProcess = { pkg: {}, execPath: process.execPath, platform: process.platform, versions: process.versions, env: {}, cwd: () => cwd };
  return runInNewContext(code, {
    z: chain, MAX_TIMER_DELAY_MS: 2 ** 31 - 1, defineTool: options => options, HarnessError, TextRetainer, ItemRetainer,
    existsSync: () => true, realpathSync, statSync, isAbsolute: path.isAbsolute, join: path.join, parse: path.parse, posix: path.posix, relative: path.relative, resolve: path.resolve, sep: path.sep,
    process: fakeProcess, Buffer, console, URL, TextEncoder, TextDecoder,
  });
}

const CAPS = { maxResults: 100, sampleOverCapGlobResults: false, maxMatches: 250, maxLineBytes: 2000, maxMetaBytes: 65536, rawOutputMaxBytes: 2e7, graceMs: 3000, stderrMaxBytes: 65536, timeoutMs: 30000 };

/** A glob and a grep tool of the module, wired to a fake ripgrep that ends as `run` says. */
function tools(mod, run) {
  const registered = {};
  const ctx = {
    systemPrompt: { section() {}, getSectionOrder: () => 0 },
    tools: { register: t => { registered[t.name] = t; }, get: () => undefined },
    on() {},
    workingDirectory: { ensure: async () => cwd },
    subprocess: {
      spawn({ argv }) {
        const r = typeof run === 'function' ? run(argv) : run;
        if (r.throws) throw r.throws;
        return { done: Promise.resolve({ exitCode: r.exitCode ?? 0, signal: r.signal ?? null }),
          collected: { stdout: { readFrom: () => ({ text: r.stdout ?? '', lossy: false }) }, stderr: { readFrom: () => ({ text: r.stderr ?? '', lossy: !!r.stderrLossy }) } } };
      },
    },
  };
  mod.applyGlobTool(ctx, CAPS);
  mod.applyGrepTool(ctx, CAPS);
  return registered;
}
/** `mayName`: what the gate says about a name (strata-gate.mjs). Here it vouches for all of them, as with no blocked folder; null: no gate. */
async function call(tool, args, { aborted = false, mayName = () => true } = {}) {
  const exec = { agent: undefined, signal: { aborted }, arguments: args, ...mayName && { [Symbol.for('strata.searchMayName')]: mayName } };
  const value = await tool.execute(args, exec);
  return { value, text: tool.output.render(args, JSON.parse(JSON.stringify(value)))[0].text };   // the Harness snapshots the value
}

const cwd = realpathSync.native(mkdtempSync(join(tmpdir(), 'strata-search-')));   // no repository above it
after(() => rmSync(cwd, { recursive: true, force: true }));
const denied = dir => `rg: ${dir}: IO error for operation on ${dir}: Access is denied. (os error 5)`;
const grepLine = (file, n, text) => JSON.stringify({ type: 'match', data: { path: { text: file }, lines: { text: text + '\n' }, line_number: n, submatches: [] } });

test('the pinned source and the patch: one exact place for every edit, and a mismatch refuses', () => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_SEARCH_PATCH.beforeSha256, 'the fixture is the pinned file');
  const patched = patchedSearchSource(original);
  assert.notEqual(patched, original);
  assert.throws(() => patchedSearchSource(patched), /expected exactly one/, 'a second application refuses');
});

test('unpatched (the bug): one unreadable folder throws the found paths away', async () => {
  const glob = tools(load(original), { exitCode: 2, stdout: join(cwd, 'target.txt') + '\n', stderr: denied(join(cwd, 'locked')) }).glob;
  await assert.rejects(call(glob, { pattern: '**/*.txt' }), /glob search failed \(exit 2\)/);
});

test('patched: every stderr line is an access error -> the found paths and matches, and the partial note', async () => {
  const mod = load(patchedSearchSource(original));
  const locked = join(cwd, 'locked');
  const glob = tools(mod, { exitCode: 2, stdout: join(cwd, 'target.txt') + '\n', stderr: denied(locked) + '\n' }).glob;
  const g = await call(glob, { pattern: '**/*.txt' });
  assert.deepEqual([...g.value.paths], ['target.txt']);
  assert.match(g.text, /^target\.txt\n\n\(Partial result: 1 file or folder could not be read and was skipped: .*locked\. Its matches are not listed\.\)$/);
  const grep = tools(mod, { exitCode: 2, stdout: grepLine(join(cwd, 'target.txt'), 1, 'match me') + '\n', stderr: `rg: ./a: Permission denied (os error 13)\nrg: ./b: Permission denied (os error 13)\n` }).grep;
  const r = await call(grep, { pattern: 'match me' });
  assert.equal(r.value.matches.length, 1);
  assert.match(r.text, /match me[\s\S]*\(Partial result: 2 files or folders could not be read and were skipped: \.\/a, \.\/b\. Their matches are not listed\.\)$/);
  const none = await call(tools(mod, { exitCode: 2, stdout: '', stderr: denied(locked) }).glob, { pattern: '*.md' });
  assert.match(none.text, /^No files found\n\n\(Partial result: 1 file or folder/, 'nothing found outside the folders it could not read: still partial');
  const clean = await call(tools(mod, { exitCode: 0, stdout: join(cwd, 'x.txt') + '\n' }).glob, { pattern: '*.txt' });
  assert.equal(clean.text, 'x.txt', 'a complete search has no note');
});

test('more than five unreadable folders: five are named, then ", ..."', async () => {
  const mod = load(patchedSearchSource(original));
  const stderr = Array.from({ length: 7 }, (_, i) => denied(`C:\\d${i}`)).join('\r\n');
  const r = await call(tools(mod, { exitCode: 2, stdout: join(cwd, 'f.txt') + '\n', stderr }).glob, { pattern: '*.txt' });
  assert.match(r.text, /7 files or folders could not be read and were skipped: C:\\d0, C:\\d1, C:\\d2, C:\\d3, C:\\d4, \.\.\.\. Their matches/);
});

test('patched: a file another program holds open is skipped; a search root that does not exist is an error', async () => {
  const mod = load(patchedSearchSource(original));
  const held = 'rg: held.db: The process cannot access the file because it is being used by another process. (os error 32)';
  const r = await call(tools(mod, { exitCode: 2, stdout: grepLine('a.txt', 1, 'needle') + '\n', stderr: held }).grep, { pattern: 'needle' });
  assert.match(r.text, /needle[\s\S]*1 file or folder could not be read and was skipped: held\.db/);
  const missing = path => `rg: ${path}: IO error for operation on ${path}: The system cannot find the path specified. (os error 3)`;
  for (const tool of ['grep', 'glob']) await assert.rejects(call(tools(mod, { exitCode: 2, stdout: '', stderr: missing('nope') })[tool], { pattern: 'x', path: 'nope' }), /search failed \(exit 2\)/, tool);
  const gone = await call(tools(mod, { exitCode: 2, stdout: '', stderr: missing('src/gone') }).glob, { pattern: 'x', path: 'src' });
  assert.match(gone.text, /1 file or folder could not be read/, 'a folder below it that went away during the search');
});

test('patched: a file that Windows cannot open, such as one named nul, is skipped with its name; a pattern given as path is an error', async () => {
  const mod = load(patchedSearchSource(original)), hit = grepLine('./a.txt', 1, 'needle') + '\n';
  const nul = await call(tools(mod, { exitCode: 2, stdout: hit, stderr: 'rg: ./nul: Incorrect function. (os error 1)\nrg: ./docs\\etc.: The system cannot find the file specified. (os error 2)' }).grep, { pattern: 'needle' });
  assert.match(nul.text, /needle\n\n\(Partial result: 2 files or folders could not be read and were skipped: \.\/nul, \.\/docs\\etc\.\. Their matches/);
  const wrong = path => `rg: ${path}: IO error for operation on ${path}: The filename, directory name, or volume label syntax is incorrect. (os error 123)`;
  for (const path of ['src/*.js', '"src"']) await assert.rejects(call(tools(mod, { exitCode: 2, stdout: '', stderr: wrong(path) }).grep, { pattern: 'needle', path }), /search failed \(exit 2\).*syntax is incorrect/, path);
  await assert.rejects(call(tools(mod, { exitCode: 2, stdout: '', stderr: "rg: No files were searched, which means ripgrep probably applied a filter you didn't expect.\nRunning with --debug will show why files are being skipped." }).grep, { pattern: 'needle', include: 'js' }), e => /No file was searched: none fits include, .* looks like \*\.js or src\/\*\*\./.test(e.message) && !/--debug/.test(e.message));
});

test('patched: grep reads hidden files but not .git and does not walk folders of secrets; a backslash in a glob is a separator on Windows', async () => {
  const mod = load(patchedSearchSource(original)), seen = [], run = argv => { seen.push(argv.slice(2)); return { exitCode: 1 }; };
  await call(tools(mod, run).grep, { pattern: 'x', include: 'src\\**\\*.js', path: 'app' });
  await call(tools(mod, run).glob, { pattern: 'app\\\\[id\\]\\*.tsx' });
  const at = s => seen[0].indexOf(s), win = process.platform === 'win32';
  assert.ok(at('--hidden') >= 0 && at('--no-require-git') >= 0, seen[0].join(' '));
  assert.ok(at(win ? '--glob=app/src/**/*.js' : '--glob=src\\**\\*.js') < at('--iglob=!{.env,.aws,.azure,.kube,.gnupg}/') && at('--glob=!.git') > 0, seen[0].join(' '));
  assert.deepEqual([...seen[0].slice(-2)], ['--', 'app']);
  if (win) assert.ok(seen[1].includes('--glob=/app/\\[id\\]/*.tsx'), seen[1].join(' '));
});

test('[id] in a glob is also the name [id]; a backslash before it is a separator unless both brackets are escaped', async () => {
  const mod = load(patchedSearchSource(original)), win = process.platform === 'win32';
  const of = async (tool, args) => { let seen; await call(tools(mod, argv => { seen = argv.find(a => a.startsWith('--glob=')); return { exitCode: 1 }; })[tool], args); return seen.slice(7).replace(/^\//, ''); };
  const both = { 'app/[id]/*.js': 'app/{[id],\\[id\\]}/*.js', '**/[...slug]/page.tsx': '**/{[...slug],\\[...slug\\]}/page.tsx', 'app/[[...slug]]/*': 'app/{[[...slug]],\\[\\[...slug\\]\\]}/*', '[id].{ts,tsx}': '{[id],\\[id\\]}.{ts,tsx}', '[a,b]*': '{[a,b],\\[a\\,b\\]}*',
    'app/[user-id]/*': 'app/\\[user-id\\]/*', 'src/**/*.js': 'src/**/*.js', 'app/\\[id\\]/*.js': 'app/\\[id\\]/*.js', '[[]id[]]/x': '[[]id[]]/x', 'app/[id/*': 'app/[id/*', 'app/\\[id]/*.js': 'app/\\[id]/*.js', '\\[id]/x': '\\[id]/x', '{lib,\\[id]}/x': '{lib,\\[id]}/x',
    ...win && { 'app\\[id]\\mod6.js': 'app/{[id],\\[id\\]}/mod6.js', 'app\\[[...slug]]\\page.tsx': 'app/{[[...slug]],\\[\\[...slug\\]\\]}/page.tsx', 'src\\{a,b}\\*.ts': 'src/{a,b}/*.ts', 'src\\\\{a\\}/x': 'src/\\{a\\}/x', 'app/x\\[1]/*.js': 'app/x{/[1],/\\[1\\],\\[1\\]}/*.js', 'app/x\\[b-a]/*.js': 'app/x{/\\[b-a\\],\\[b-a\\]}/*.js', 'app\\x[1]\\*.js': 'app/x{[1],\\[1\\]}/*.js', 'src/lib\\{a,b}/*': 'src/lib/{a,b}/*' } };
  for (const [given, want] of Object.entries(both)) assert.equal(await of('glob', { pattern: given }), want, given);
  assert.equal(await of('grep', { pattern: 'x', include: 'app/[id]/*.js' }), 'app/{[id],\\[id\\]}/*.js');
});

test('a glob counts from the folder in path, with ./ or as a full path too; one that leaves that folder is told, not searched', async () => {
  const mod = load(patchedSearchSource(original)), of = async (tool, args) => { let seen = []; await call(tools(mod, argv => { seen = Array.from(argv).filter(a => /^--glob=(?:!dist|[^!])/.test(a)).map(a => a.slice(7)); return { exitCode: 1 }; })[tool], args); return seen; };
  const top = cwd.replaceAll('\\', '/'), out = path.dirname(cwd).replaceAll('\\', '/');
  for (const [pattern, folder, want] of [['./src/*.js', , ['/src/*.js']], ['././*.js', , ['/*.js']], ['/src/*.js', , ['/src/*.js']], [top + '/src/**', , ['/src/**']], ['../' + path.basename(cwd) + '/src/*.js', , ['/src/*.js']], ['*.js', 'src', ['*.js']], ['**/a/*.js', 'src', ['**/a/*.js']],    ['lib/*.js', 'src', ['src/lib/*.js', '/lib/*.js']], ['./*.js', './src/', ['src/*.js', '/*.js']], ['lib/*.js', cwd, ['/lib/*.js']], ['lib/*.js', join(cwd, 'app', '[id]'), ['app/\\[id\\]/lib/*.js', '/lib/*.js']], ['lib/*.js', '../other', ['../other/lib/*.js', '/lib/*.js']], [top + '/src/x/*.js', 'src', ['src/x/*.js', '/x/*.js']],
    ...process.platform === 'win32' ? [[cwd.toUpperCase() + '\\src\\*.js', , ['/src/*.js']], ['.\\src\\*.js', , ['/src/*.js']], ['lib\\*.js', '.\\src', ['src/lib/*.js', '/lib/*.js']]] : []]) {
    assert.deepEqual(await of('glob', { pattern, ...folder && { path: folder } }), want, pattern + ' in ' + folder); assert.deepEqual(await of('grep', { pattern: 'x', include: pattern, ...folder && { path: folder } }), want, 'include ' + pattern);
  }
  assert.deepEqual(await of('glob', { pattern: '!dist/**', path: 'src' }), ['!dist/**']);
  for (const [pattern, folder, dir, rest] of [['../lib/**/*.js', , out + '/lib/', '**/*.js'], ['../*.js', 'src', top + '/', '*.js'], ...process.platform === 'win32' ? [['Q:/lib/a.js', , 'Q:/lib/', 'a.js']] : []])
    await assert.rejects(of('glob', { pattern, ...folder && { path: folder } }), e => e.message.includes(`Send ${JSON.stringify(dir)} as path and ${JSON.stringify(rest)} as the glob`), pattern);
});

test('$ is the end of a line with Windows line ends, a letter is found in the old code page, and a search over two lines says what grep does', async () => {
  const mod = load(patchedSearchSource(original)), of = async pattern => { let seen; await call(tools(mod, argv => { seen = argv; return { exitCode: 1 }; }).grep, { pattern }); return [seen.includes('--crlf'), seen.find(a => a.startsWith('--regexp=')).slice(9)]; };
  assert.deepEqual(await of('return 1;$'), [true, 'return 1;$']); for (const p of ['a\\r?$', 'a\r', 'a\\x0D']) assert.deepEqual(await of(p), [false, p], 'ripgrep refuses both together');
  assert.deepEqual(await of('K\u00e4ufer\\.'), [true, 'K(?:\u00e4|(?-u:\\xe4))ufer\\.']); assert.deepEqual(await of('[\u00e4\u00f6]x\u00fc'), [true, '[\u00e4\u00f6]x\u00fc']); assert.deepEqual(await of('\u20ac \u0141'), [true, '\u20ac \u0141']);
  const two = 'rg: the literal "\\n" is not allowed in a regex\n\nConsider enabling multiline mode with the --multiline flag (or -U for short).\nWhen multiline mode is enabled, new line characters can be matched.\n';
  await assert.rejects(call(tools(mod, { exitCode: 2, stdout: '', stderr: two }).grep, { pattern: 'a\\nb' }), e => /not allowed in a regex\s+grep looks at each line alone\. Search for one of the lines\.$/.test(e.message));
});

test('a line that is too long is cut around the match, on the card too; a match at its start and a short line are shown as before', async () => {
  const mod = load(patchedSearchSource(original)), line = (text, word) => JSON.stringify({ type: 'match', data: { path: { text: 'b.js' }, lines: { text: text + '\n' }, line_number: 1, submatches: [{ start: Buffer.byteLength(text.slice(0, text.indexOf(word))) }] } });
  const show = async text => { const t = tools(mod, { stdout: line(text, 'needle') + '\n' }).grep, r = await call(t, { pattern: 'needle' }), args = { pattern: 'needle' }; await t.execute(args, { signal: {}, arguments: args }); return { ...r, card: t.output.presentationMeta(args, r.value).files[0].matches[0].line }; };
  for (const fill of ['a=1;', '\u00e4\u20ac', '\u{1f600}']) {
    const long = fill.repeat(4000) + 'needle(9)' + fill.repeat(4000), r = await show(long), shown = r.text.split('Line 1: ')[1];
    assert.match(shown, /^\.\.\. .+needle\(9\).+ \.\.\. \(line truncated\)$/u, fill); assert.equal(r.card, shown); assert.ok(Buffer.byteLength(shown) < 2050); assert.doesNotMatch(shown, /\ufffd/);
    assert.equal(r.value.matches[0].line, long, 'a program that calls the tool still gets the whole line');
  }
  assert.match((await show('x'.repeat(5000) + 'needle')).text, /xneedle \(line truncated\)$/);
  assert.match((await show('needle' + 'x'.repeat(5000))).text, /Line 1: needlex+ \(line truncated\)$/); assert.match((await show('a needle')).text, /Line 1: a needle$/);
});

test('a result that is longer than its limit: the shown part and the saved whole cut a long line around the match too', async () => {
  const mod = load(patchedSearchSource(original)), long = 'a=1;'.repeat(3000), raw = Array.from({ length: 300 }, (_, i) => JSON.stringify({ type: 'match', data: { path: { text: 'b.js' }, lines: { text: long + `needle(${i})` + long + '\n' }, line_number: i + 1, submatches: [{ start: long.length }] } })).join('\n') + '\n', on = {}; let tool, saved;
  mod.applyGrepTool({ systemPrompt: { section() {}, getSectionOrder: () => 0 }, tools: { register: x => { tool = x; }, get: () => tool }, on: (name, f) => { on[name] = f; }, logger: { warn: m => assert.fail(m) }, get: () => ({ saveText: async x => { saved = x.content; return { locator: 'full.txt', retrievalHint: '' }; } }), workingDirectory: { ensure: async () => cwd },
    subprocess: { spawn: () => ({ done: Promise.resolve({ exitCode: 0, signal: null }), collected: { stdout: { readFrom: () => ({ text: raw, lossy: false }) }, stderr: { readFrom: () => ({ text: '', lossy: false }) } } }) } }, CAPS);
  const args = { pattern: 'needle' }, exec = { name: 'grep', callId: 'c', agent: { session: { header: { id: 's' } } }, signal: { aborted: false }, arguments: args }, value = await tool.execute(args, exec);
  const { content } = await on['tools/post-execute'](exec, { value }, async () => ({ kind: 'accept' }));
  assert.match(content[0].text, /needle\(0\)[\s\S]*needle\(249\)[\s\S]*full\.txt/); assert.match(saved, /needle\(0\)[\s\S]*needle\(299\)/); assert.ok(saved.length < 300 * 2100, 'each line is still cut');
});

test('nothing found and a .gitignore at the search root or above it in the project: one line says what was left out', async t => {
  const mod = load(patchedSearchSource(original)), top = realpathSync.native(mkdtempSync(join(tmpdir(), 'strata-ignore-'))); t.after(() => rmSync(top, { recursive: true, force: true }));
  for (const f of ['ws/logs/deep', 'ws/other', 'repo/.git', 'repo/packages/a']) mkdirSync(join(top, f), { recursive: true });
  const put = f => writeFileSync(join(top, f), '*.log\n'), NOTE = 'No matches found\n\n(Files named in .gitignore were not searched. Name one in path to search it.)';
  const look = async (ws, path, run = { exitCode: 1 }) => { const got = {}; const ctx = { systemPrompt: { section() {}, getSectionOrder: () => 0 }, tools: { register: x => { got.grep = x; }, get: () => undefined }, on() {}, workingDirectory: { ensure: async () => join(top, ws) },
    subprocess: { spawn: () => ({ done: Promise.resolve({ exitCode: run.exitCode ?? 0, signal: null }), collected: { stdout: { readFrom: () => ({ text: run.stdout ?? '', lossy: false }) }, stderr: { readFrom: () => ({ text: '', lossy: false }) } } }) } };
    mod.applyGrepTool(ctx, CAPS); const args = { pattern: 'x', ...path && { path } }, value = await got.grep.execute(args, { agent: {}, signal: { aborted: false }, arguments: args }); return got.grep.output.render(args, value)[0].text; };
  put('.gitignore'); assert.equal(await look('ws'), 'No matches found', 'one above the project is not the project');
  put('ws/logs/.gitignore'); assert.equal(await look('ws'), 'No matches found', 'one below the search root'); assert.equal(await look('ws', 'logs'), NOTE); assert.equal(await look('ws', 'logs/deep'), NOTE); assert.equal(await look('ws', 'other'), 'No matches found');
  put('ws/.gitignore'); for (const p of ['', '.', 'other', join(top, 'ws', 'other')]) assert.equal(await look('ws', p), NOTE, p);
  put('ws/run.log'); assert.equal(await look('ws', 'run.log'), 'No matches found', 'a file that the call names is searched');
  assert.doesNotMatch(await look('ws', '', { stdout: grepLine('a.js', 1, 'x') + '\n' }), /gitignore/, 'only without a match');
  assert.equal(await look('ws', '', { stdout: grepLine('.env', 1, 'x') + '\n' }), NOTE, 'a dropped match tells nothing');
  put('repo/.gitignore'); assert.equal(await look('repo/packages/a'), NOTE, 'the chat works in a part of a repository');
});

test('names of skipped files: only those the gate vouches for, else the number; the same for a failed search', async () => {
  const mod = load(patchedSearchSource(original)), held = f => `rg: ${f}: The process cannot access the file because it is being used by another process. (os error 32)`;
  const grep = stderr => tools(mod, { exitCode: 2, stdout: grepLine('a.txt', 1, 'needle') + '\n', stderr, stderrLossy: /^cut/.test(stderr) }).grep, asked = [];
  const two = held('./private\\plan-2027.txt') + '\n' + held('./held.db'), gate = p => { asked.push(p); return !/private/.test(p); };
  assert.match((await call(grep(two), { pattern: 'needle' }, { mayName: gate })).text, /\(Partial result: 2 files or folders could not be read and were skipped: \.\/held\.db, \.\.\.\. Their matches are not listed\.\)$/);
  assert.deepEqual(asked, ['./private\\plan-2027.txt', './held.db'], 'the gate reads each path as ripgrep printed it');
  assert.match((await call(grep(held('./private\\plan-2027.txt')), { pattern: 'needle' }, { mayName: gate })).text, /\(Partial result: 1 file or folder could not be read and was skipped\. Its matches are not listed\.\)$/);
  for (const mayName of [null, () => 1, () => undefined, 'yes']) assert.match((await call(grep(two), { pattern: 'needle' }, { mayName })).text, /2 files or folders could not be read and were skipped\. Their/, 'without a clear yes: the number');
  // a search that fails for another reason gives the stderr to the model
  const wrong = async (stderr, args, mayName) => { try { await call(grep(stderr), { pattern: 'x', ...args }, { mayName }); } catch (e) { return e.message; } assert.fail('it did not fail'); };
  const mixed = two + '\nrg: something else went wrong';
  const m = await wrong(mixed, {}, gate);
  assert.match(m, /search failed \(exit 2\).*held\.db[\s\S]*something else went wrong[\s\S]*some files or folders could not be read/); assert.doesNotMatch(m, /plan-2027/);
  assert.doesNotMatch(await wrong(mixed, {}, null), /plan-2027|held\.db/);
  assert.doesNotMatch(await wrong('cut private\\plan-2027.txt: x (os error 5)\n' + two, {}, gate), /plan-2027/, 'the first line of a cut text has no start to judge it by');
  assert.match(await wrong('rg: ./private: The system cannot find the file specified. (os error 2)', { path: './private' }, null), /rg: \.\/private: The system cannot find/, 'the call named this one itself');
});

// The words stand in every file. What the model gets is what the tool returns.
const SECRET = ['.env', '.ENV', '.env.local', '.env.production', '.env-prod', '.env_prod', '.env~', '.envrc', '.envs/.production', 'app/.Env.test', '.npmrc', '.NPMRC', 'sub/.netrc', '_netrc', '.pypirc', '.git-credentials', '.credentials.yaml', '.credentials', '.pgpass', '.htpasswd',
  '.aws/credentials', '.AWS/config', '.ssh/id_rsa', '.ssh/config', '.ssh/deep/known', '.azure/accessTokens.json', '.kube/config', '.gnupg/secring.gpg', '.docker/config.json', '.config/gcloud/credentials.db',
  'id_rsa', 'id_rsa.old', 'ID_ED25519', 'id_ecdsa', 'keys/server.pem', 'keys/Server.KEY', 'a.p12', 'a.pfx', 'vault.kdbx', '.env/lib/site.py', '.env.d/a'];
const OPEN = ['.env.example', '.env.sample', 'app/.ENV.Template', '.ssh/id_rsa.pub', 'id_ed25519.pub', '.github/workflows/ci.yml', '.vscode/settings.json', '.docker/daemon.json', '.config/app.json', '.environment/readme.md', '.envoy/config.yaml', 'environment.ts', 'env.js', 'aws/credentials.ts',
  'src/ssh/config.ts', 'keyboard.ts', 'a.key.ts', 'my.npmrc.md', 'monkey', 'pem', 'docs/.aws.md', 'src/kube/config'];
test('files that usually hold secrets are left out of the value and the text, in any case and with both slashes; the others stay', async () => {
  const mod = load(patchedSearchSource(original));
  for (const slash of path.sep === '\\' ? ['/', '\\'] : ['/']) for (const root of ['', './', cwd + path.sep, path.resolve(cwd, '..', 'elsewhere') + path.sep]) {
    const names = [...SECRET, ...OPEN].map(f => root + f.replaceAll('/', slash));
    const r = await call(tools(mod, { stdout: names.flatMap((f, i) => [grepLine(f, 1, 'word' + i + '_'), grepLine(f, 2, 'word' + i + '_')]).join('\n') + '\n' }).grep, { pattern: 'word', ...root && { path: root } });
    assert.equal(r.value.matches.length, 2 * OPEN.length, root); assert.match(r.text, new RegExp('^Found ' + 2 * OPEN.length + ' matches'));
    names.forEach((f, i) => assert.equal(r.text.includes('word' + i + '_'), i >= SECRET.length, f));
  }
});
test('nothing tells whether a guess at a secret is right: the same words as for no match', async () => {
  const mod = load(patchedSearchSource(original)), of = run => call(tools(mod, run).grep, { pattern: 'KEY=a.*', include: '.env' });
  const right = await of({ stdout: grepLine('.env', 1, 'KEY=abc') + '\n' }), wrong = await of({ exitCode: 1 });
  assert.deepEqual(JSON.parse(JSON.stringify(right)), JSON.parse(JSON.stringify(wrong))); assert.equal(right.text, 'No matches found');
  const locked = await of({ exitCode: 2, stdout: '', stderr: 'rg: .env: Access is denied. (os error 5)' });
  assert.equal(locked.text, 'No matches found', 'a file that is left out anyway is not a gap of the search');
});
test('a file that the call names is searched as today; a folder that it names is a search like any other', async () => {
  const mod = load(patchedSearchSource(original)), hit = async (path, printed) => (await call(tools(mod, { stdout: grepLine(printed, 1, 'needle') + '\n' }).grep, { pattern: 'needle', path })).value.matches.length;
  for (const f of ['.env', './.env', 'sub/../.env', '.aws/credentials', join(cwd, '.npmrc'), 'C:/Users/me/.ssh/id_rsa']) assert.equal(await hit(f, f), 1, f);
  for (const [f, printed] of [['.aws', '.aws/credentials'], ['.ssh/', '.ssh/config'], ['.', './.env'], ['..', '../.credentials.yaml'], ['C:/Users/me', 'C:/Users/me/.kube/config']]) assert.equal(await hit(f, printed), 0, f);
});
test('a named folder is judged by its real path, and the result says when it is left out; that depends on the path alone', async t => {
  const mod = load(patchedSearchSource(original)), top = mkdtempSync(join(tmpdir(), 'strata-left-out-')); t.after(() => rmSync(top, { recursive: true, force: true }));
  for (const f of ['.aws', '.env/Lib', 'src']) mkdirSync(join(top, f), { recursive: true });
  writeFileSync(join(top, '.aws', 'credentials'), 'needle'); for (const f of ['.aws', '.env/Lib']) writeFileSync(join(top, f, '.gitignore'), '*.log');   // the note about the folder is enough
  symlinkSync(join(top, '.aws'), join(top, 'cloud'), 'junction');
  const search = (root, ...names) => call(tools(mod, { exitCode: names.length ? 0 : 1, stdout: names.map(f => grepLine(root + (/[\\/]$/.test(root) ? '' : path.sep) + f, 1, 'needle')).join('\n') + '\n' }).grep, { pattern: 'needle', path: root });
  const NOTE = /^No matches found\n\n\(This folder is left out of searches: .+\)$/, win = process.platform === 'win32';
  for (const p of ['.aws', 'cloud', '.env/Lib', '.aws/', ...win ? ['.AWS', '.aws.', '.aws::$INDEX_ALLOCATION'] : []]) {
    const right = await search(top + path.sep + p, 'credentials'), wrong = await search(top + path.sep + p);
    assert.match(right.text, NOTE, p); assert.equal(right.text, wrong.text, p + ': a right guess and a wrong one');
  }
  const src = await search(top + path.sep + 'src', 'a.js'); assert.match(src.text, /needle/); assert.doesNotMatch(src.text, /left out/);
  assert.equal((await search(top + path.sep + 'src')).text, 'No matches found');
  const file = join(top, '.aws', 'credentials'), named = await call(tools(mod, { stdout: grepLine(file, 1, 'needle') + '\n' }).grep, { pattern: 'needle', path: file });
  assert.match(named.text, /needle/); assert.doesNotMatch(named.text, /left out/);
});
test('a project inside a folder with such a name is still searched', async () => {
  const mod = load(patchedSearchSource(original)), home = path.resolve(cwd, '.config', 'gcloud', 'my-project'), run = {};
  const t = {}; mod.applyGrepTool({ systemPrompt: { section() {}, getSectionOrder: () => 0 }, tools: { register: x => { t.grep = x; }, get: () => undefined }, on() {}, workingDirectory: { ensure: async () => home },
    subprocess: { spawn: () => ({ done: Promise.resolve({ exitCode: 0, signal: null }), collected: { stdout: { readFrom: () => ({ text: run.stdout, lossy: false }) }, stderr: { readFrom: () => ({ text: '', lossy: false }) } } }) } }, CAPS);
  // each path as ripgrep prints it for this search root
  const found = async (path, printed) => { run.stdout = printed.map(f => grepLine(f, 1, f.split(/[\\/]/).at(-1))).join('\n') + '\n'; return [...(await t.grep.execute({ pattern: 'x', ...path && { path } }, { agent: {}, signal: { aborted: false } })).matches].map(m => m.line); };
  assert.deepEqual(await found('', ['main.tf', '.npmrc']), ['main.tf']);
  assert.deepEqual(await found(home, [join(home, 'main.tf'), join(home, '.npmrc')]), ['main.tf']);
  assert.deepEqual(await found('..', [join('..', 'my-project', 'main.tf'), join('..', 'token.json')]), ['main.tf'], 'its neighbours in that folder are left out');
  const up = path.dirname(home); assert.deepEqual(await found(up, [join(home, 'main.tf'), join(up, 'token.json')]), ['main.tf']);
  const odd = home + '/.//../'; assert.deepEqual(await found(odd, [odd + 'token.json', odd + 'my-project/main.tf']), ['main.tf']);
});
test('the tool says what it skips, in few bytes', () => {
  const of = source => tools(load(source), {}).grep.description, now = of(patchedSearchSource(original));
  assert.match(now, /Skips \.env, key and locked files\./); assert.ok(Buffer.byteLength(now) - Buffer.byteLength(of(original)) <= 40);
});

test('a bad line in an ignore file is not an error of the pattern: a locked file beside it is skipped as always', async () => {
  const mod = load(patchedSearchSource(original)), held = 'rg: ./held.db: The process cannot access the file because it is being used by another process. (os error 32)';
  const bad = ".gitignore: line 1: error parsing glob '{a,b': unclosed alternate group; missing '}' (maybe escape '{' with '[{]'?)";
  // as ripgrep 15 prints them: only the first line has "rg: "
  const lines = 'rg: ./sub\\' + bad + '\n./sub\\' + bad.replace('line 1', 'line 2') + '\n./sub\\.git\\info/exclude: line 3: error parsing glob \'{h\': x\n./.gitignore: line 2: stream did not contain valid UTF-8\n';
  for (const stderr of [lines + held, held + '\r\n' + lines]) {
    const r = await call(tools(mod, { exitCode: 2, stdout: grepLine('a.txt', 1, 'needle') + '\n', stderr }).grep, { pattern: 'needle' });
    assert.match(r.text, /needle\n\n\(Partial result: 1 file or folder could not be read and was skipped: \.\/held\.db\./);
  }
  const fail = stderr => assert.rejects(call(tools(mod, { exitCode: 2, stdout: '', stderr }).grep, { pattern: 'x' }), e => { fail.text = e.message; return true; });
  await fail(lines + 'rg: regex parse error:\n    (\n    ^\nerror: unclosed group'); assert.match(fail.text, /pattern rejected by ripgrep/); assert.doesNotMatch(fail.text, /gitignore|exclude/);
  await fail(lines + "rg: error parsing glob '{x': unclosed alternate group"); assert.match(fail.text, /pattern rejected by ripgrep/);
  await fail(lines + held + '\nrg: something else went wrong'); assert.match(fail.text, /search failed \(exit 2\)/);
});

test('patched: everything else fails as before', async () => {
  const mod = load(patchedSearchSource(original));
  const glob = run => tools(mod, run).glob, out = join(cwd, 't.txt') + '\n';
  await assert.rejects(call(glob({ exitCode: 2, stdout: out, stderr: denied('x') + '\nrg: something else went wrong' }), { pattern: '*' }), /search failed \(exit 2\)/, 'mixed stderr');
  await assert.rejects(call(glob({ exitCode: 2, stdout: '', stderr: 'rg: regex parse error:\n    (\n    ^\nerror: unclosed group' }), { pattern: '(' }), /pattern rejected by ripgrep/, 'pattern error');
  await assert.rejects(call(glob({ exitCode: 2, stdout: '', stderr: "rg: error parsing glob '[': unclosed character class" }), { pattern: '[' }), /pattern rejected by ripgrep/, 'glob error');
  await assert.rejects(call(glob({ exitCode: 2, stdout: out, stderr: denied('x'), stderrLossy: true }), { pattern: '*' }), /search failed \(exit 2\)/, 'stderr cut short');
  await assert.rejects(call(glob({ exitCode: 2, stdout: out, stderr: '' }), { pattern: '*' }), /search failed \(exit 2\)/, 'exit 2 with no reason');
  await assert.rejects(call(glob({ exitCode: null, signal: 'SIGTERM', stdout: out, stderr: denied('x') }), { pattern: '*' }), /killed by signal SIGTERM/, 'signal');
  await assert.rejects(call(glob({ exitCode: 2, stdout: out, stderr: denied('x') }), { pattern: '*' }, { aborted: true }), /aborted/, 'abort');
  await assert.rejects(call(glob({ exitCode: 3, stdout: out, stderr: denied('x') }), { pattern: '*' }), /search failed \(exit 3\)/, 'another exit code');
});

function staged(t, { source = original, manifest = { name: '@deepseek-ai/dsh-tool-fs-search', version: '0.2.1-alpha.3' } } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'strata-harness-search-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = join(root, HARNESS_SEARCH_PATCH.file);
  mkdirSync(join(file, '..'), { recursive: true });
  writeFileSync(file, source); writeFileSync(join(root, 'node_modules', '@deepseek-ai', 'dsh-tool-fs-search', 'package.json'), JSON.stringify(manifest));
  return { root, file };
}

test('staging patches the copy once and records it; another version, other bytes, a link or a second run refuse', t => {
  const f = staged(t), provenance = patchStagedHarnessSearch(f.root);
  assert.deepEqual(provenance, { ...HARNESS_SEARCH_PATCH, afterSha256: sha256(readFileSync(f.file)) });
  assert.equal(readFileSync(f.file, 'utf8'), patchedSearchSource(original));
  assert.throws(() => patchStagedHarnessSearch(f.root), /unexpected lib\/index\.js SHA-256/, 'a second run');
  assert.throws(() => patchStagedHarnessSearch(staged(t, { manifest: { name: '@deepseek-ai/dsh-tool-fs-search', version: '0.2.2-rc.3' } }).root), /expected @deepseek-ai\/dsh-tool-fs-search 0\.2\.1-alpha\.3/);
  assert.throws(() => patchStagedHarnessSearch(staged(t, { source: original + '\n' }).root), /unexpected lib\/index\.js SHA-256/);
  const l = staged(t);
  linkSync(l.file, l.file + '.other');
  assert.throws(() => patchStagedHarnessSearch(l.root), /expected an unlinked staged module/);
  assert.equal(readFileSync(l.file, 'utf8'), original, 'nothing written when it refuses');
});
