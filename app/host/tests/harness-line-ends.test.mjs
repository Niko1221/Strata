// A change of one line took the byte order mark or all line ends of a file with it. The staged Harness's file module is patched at staging
// (app/desktop/scripts/harness-line-ends.mjs). The fixture is the exact MIT-licensed @deepseek-ai/dsh-fs-local 0.2.1-alpha.3 lib/index.js. Its own
// edit and write code runs here on real files; only the Harness imports are stubbed, and the Windows call that swaps files is the plain rename.
import test from 'node:test';
import assert from 'node:assert/strict';
import { linkSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import * as fs from 'node:fs';
import * as fsp from 'node:fs/promises';
import * as path from 'node:path';
import { constants } from 'node:buffer';
import { createHash, randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { TextDecoder, promisify } from 'node:util';
import { HARNESS_LINE_ENDS_PATCH, patchStagedHarnessLineEnds, patchedLineEndsSource } from '../../desktop/scripts/harness-line-ends.mjs';

const original = readFileSync(new URL('./fixtures/dsh-fs-local-0.2.1-alpha.3-index.js.fixture', import.meta.url), 'utf8').replaceAll('\r\n', '\n');
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');

/** The module's file system class, its imports given as arguments. */
function load(source) {
  const chain = new Proxy(function () {}, { get: () => chain, apply: () => chain });
  class FsError extends Error { constructor(message, code, options) { super(message, options); this.code = code; } }
  const given = { constants, z: chain, FileSystem: class {}, FsError, FsTargetKey: s => s, FsVersion: s => s, randomUUID, createReadStream: fs.createReadStream, realpath: fs.realpath, TextDecoder, promisify,
    basename: path.basename, dirname: path.dirname, isAbsolute: path.isAbsolute, join: path.join, relative: path.relative, resolve: path.resolve, sep: path.sep, toNamespacedPath: path.toNamespacedPath,
    chmod: fsp.chmod, link: fsp.link, lstat: fsp.lstat, mkdir: fsp.mkdir, open: fsp.open, readFile: fsp.readFile, readdir: fsp.readdir, rename: fsp.rename, rm: fsp.rm, stat: fsp.stat };
  const code = '"use strict";\n' + source.replace(/^import .*;\n/gm, '').replace(/^export \{[^}]*\};?\s*$/m, '') + '\nreturn LocalFileSystem;';
  return new Function(...Object.keys(given), code)(...Object.values(given));
}
const Shipped = load(original), Patched = load(patchedLineEndsSource(original));

function files(t, Class, limit = 1e7) {
  const dir = mkdtempSync(path.join(tmpdir(), 'strata-line-ends-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const tool = new Class({}, { cwd: dir, diffBasisMaxBytes: limit });
  tool.internals = { platform: 'linux' };
  const file = path.join(dir, 'f.txt'), target = () => tool.resolve('f.txt');
  return {
    file,
    /** The bytes after an edit, as text (a mark stays visible), and what the tool tells the model. */
    async edit(before, oldString, newString, replaceAll = false) { writeFileSync(file, before); const said = await tool.editText(await target(), { oldString, newString, replaceAll }); return { text: readFileSync(file, 'utf8'), said }; },
    async write(before, content) { if (before === null) rmSync(file, { force: true }); else writeFileSync(file, before); const said = await tool.writeText(await target(), content); return { text: readFileSync(file, 'utf8'), said }; },
  };
}
const BOM = '\ufeff';

test('the pinned source and the patch: one exact place for every edit, and a mismatch refuses', () => {
  assert.equal(sha256(Buffer.from(original)), HARNESS_LINE_ENDS_PATCH.beforeSha256, 'the fixture is the pinned file');
  const patched = patchedLineEndsSource(original);
  assert.throws(() => patchedLineEndsSource(patched), /expected exactly one/, 'a second application refuses');
  assert.throws(() => patchedLineEndsSource(original.replace('lineEndings: detectLineEndings(raw)', 'lineEndings: other(raw)')), /expected exactly one "lineEndings/, 'a missing text refuses');
});

test('unpatched (the bug): the mark goes, a mixed file gets one kind of line end, a write turns CRLF into LF', async t => {
  const f = files(t, Shipped);
  assert.equal((await f.edit(BOM + 'a\r\n$x = 1\r\n', '$x = 1', '$x = 2')).text, 'a\r\n$x = 2\r\n');
  assert.equal((await f.edit('a\r\nb\r\nc\r\nd\ne\n', 'b', 'B')).text, 'a\r\nB\r\nc\r\nd\r\ne\r\n');
  assert.equal((await f.write('one\r\ntwo\r\n', 'one\nTWO\n')).text, 'one\nTWO\n');
});

test('a new file gets the rights that every other program gives it, one that is there keeps its own', { skip: process.platform === 'win32' && 'no such rights on Windows' }, async t => {
  const rights = f => fs.statSync(f).mode & 0o777, usual = 0o666 & ~process.umask(), old = files(t, Shipped), f = files(t, Patched);
  await old.write(null, 'x'); assert.equal(rights(old.file), 0o600, 'unpatched (the bug)');
  await f.write(null, 'x'); assert.equal(rights(f.file), usual); fs.chmodSync(f.file, 0o750); await f.write('x', 'y'); assert.equal(rights(f.file), 0o750); await f.edit('one', 'one', 'two'); assert.equal(rights(f.file), 0o750);
});

const edits = [
  ['mark and CRLF', BOM + 'a\r\n$x = 1\r\n', '$x = 1', '$x = 2', BOM + 'a\r\n$x = 2\r\n'],
  ['mark and LF', BOM + 'a\nb', 'b', 'c', BOM + 'a\nc'],
  ['LF only', 'a\nb\nc\n', 'b', 'x\ny', 'a\nx\ny\nc\n'],
  ['mixed, one line', 'a\r\nb\r\nc\r\nd\ne\n', 'b', 'B', 'a\r\nB\r\nc\r\nd\ne\n'],
  ['mixed, a line in the LF part', 'a\r\nb\r\nc\r\nd\ne\n', 'd', 'D', 'a\r\nb\r\nc\r\nD\ne\n'],
  ['mixed, unchanged lines around the change', 'a\r\nb\nc\r\nd\r\n', 'a\nb\nc', 'a\nB\nc', 'a\r\nB\nc\r\nd\r\n'],
  ['mixed, a new line gets the usual end', 'a\r\nb\nc\r\nd\r\n', 'b\nc', 'b\nnew\nc', 'a\r\nb\nnew\r\nc\r\nd\r\n'],
  ['a line goes with its end', 'a\r\nb\r\nc\n', 'b\n', '', 'a\r\nc\n'],
  ['the match ends at a line end', 'a\r\nb\r\nc', 'a\nb', 'x', 'x\r\nc'],
  ['the match begins with a line end', 'a\r\nb\r\nc\n', '\nb', '', 'a\r\nc\n'],
  ['CRLF in the arguments', 'a\r\nb\r\nc\r\n', 'a\r\nb', 'A\r\nB', 'A\r\nB\r\nc\r\n'],
  ['a lone CR stays', 'a\rb\r\nc\r\n', 'c', 'C', 'a\rb\r\nC\r\n'],
  ['all at once', 'x\r\nk\nx\r\nk\nx', 'x', 'yy', 'yy\r\nk\nyy\r\nk\nyy', true],
  ['everything goes', BOM + 'a\r\n', 'a\n', '', BOM], ['two marks', BOM + BOM + 'a\r\nb', 'b', 'c', BOM + BOM + 'a\r\nc'],
];
for (const [name, before, from, to, want, all] of edits) test(`patched, edit: ${name}`, async t => {
  const now = await files(t, Patched).edit(before, from, to, all), then = await files(t, Shipped).edit(before, from, to, all);
  assert.equal(now.text, want);
  assert.deepEqual([now.said.before, now.said.after], [then.said.before, then.said.after], 'the model and the card get the same text as before');
});

test('patched, edit: in 400 random files no byte outside the place changes', async t => {
  let seed = 7; const pick = n => (seed = seed * 48271 % 2147483647) % n;
  const f = files(t, Patched);
  for (let k = 0; k < 400; k++) {
    let raw = pick(3) ? '' : BOM;
    for (let i = 0, n = pick(9); i <= n; i++) raw += ['', 'a', 'b\u00e9', 'a a', '\r', '\u2713'][pick(6)] + ['\n', '\r\n', '\r\n', ''][pick(4)];
    const at = raw.startsWith(BOM) ? 1 + pick(raw.length) : pick(raw.length + 1), put = raw[at - 1] === '\r' && raw[at] === '\n' ? at + 1 : at;
    const [head, tail] = [raw.slice(0, put), raw.slice(put)];
    assert.equal((await f.edit(head + 'OLD' + tail, 'OLD', 'new')).text, head + 'new' + tail, JSON.stringify([head, tail]));
  }
});

test('patched, edit: a long CRLF file with many places stays fast', async t => {
  const f = files(t, Patched), row = i => `line ${i} OLD\r\n`, raw = Array.from({ length: 100000 }, (_, i) => row(i)).join('') + 'x\n'.repeat(10), started = Date.now();
  assert.equal((await f.edit(raw, 'OLD', 'NEW', true)).text, raw.replaceAll('OLD', 'NEW'));
  assert.ok(Date.now() - started < 10000);
});

test('patched, write: mark and line ends stay, and a text that brings its own line ends is stored as given', async t => {
  const f = files(t, Patched), cases = [
    ['one\r\ntwo\r\nthree\r\n', 'one\nTWO\nthree\n', 'one\r\nTWO\r\nthree\r\n'],
    [BOM + 'a\n', 'b\n', BOM + 'b\n'], [BOM + 'a\n', BOM + 'b\n', BOM + 'b\n'], [BOM, 'b\n', BOM + 'b\n'],
    ['a\r\nb\nc\r\n', 'A\nb\nC\n', 'A\r\nb\nC\r\n'], ['a\r\nb\nc\r\nd\r\n', 'a\nb\nnew\nc\nd\n', 'a\r\nb\nnew\r\nc\r\nd\r\n'],
    ['a\r\nb', 'a\nb\nc\n', 'a\r\nb\r\nc\r\n'], ['a\n', 'a\nb\n', 'a\nb\n'], ['', 'a\n', 'a\n'], ['no end', 'a\nb', 'a\nb'],
    ['a\r\nb\r\n', '', ''], ['a\nb\n', 'a\r\nb\r\n', 'a\r\nb\r\n'], ['a\r\nb\r\nc\r\n', 'a\r\nb\n', 'a\r\nb\n'], [null, 'a\nb\n', 'a\nb\n'],
    // the same text again: the model wants the mark or the CRLF gone, which it cannot see
    [BOM + '{}\n', '{}\n', '{}\n'], ['#!/bin/sh\r\nls\r\n', '#!/bin/sh\nls\n', '#!/bin/sh\nls\n'],
  ];
  for (const [before, content, want] of cases) { const r = await f.write(before, content); assert.equal(r.text, want, JSON.stringify([before, content])); assert.equal(r.said.after, content.replaceAll('\r\n', '\n')); }
});

test('patched, write: a new script of PowerShell with letters beyond ASCII gets a mark on Windows, so 5.1 reads it right; a file that is there keeps what it has', async t => {
  const dir = mkdtempSync(path.join(tmpdir(), 'strata-line-ends-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const tool = new Patched({}, { cwd: dir, diffBasisMaxBytes: 1e7 }), mark = process.platform === 'win32' ? BOM : ''; tool.internals = { platform: 'linux' };
  const write = async (name, content) => { const said = await tool.writeText(await tool.resolve(name), content); return [readFileSync(path.join(dir, name), 'utf8'), said.after]; }, text = "'\u00c4rger \u2713'\n";
  for (const name of ['a.ps1', 'b.psm1', 'C.PSD1']) assert.deepEqual(await write(name, text), [mark + text, text], name + ': the model does not see the mark');
  assert.deepEqual(await write('a.ps1', text), [mark + text, text], 'the same text again'); assert.deepEqual(await write('a.ps1', text + 'x\n'), [mark + text + 'x\n', text + 'x\n']);
  for (const [name, content] of [['plain.ps1', "'x'\n"], ['a.py', text], ['ps1', text], ['given.ps1', BOM + text]]) assert.equal((await write(name, content))[0], content, name);
  writeFileSync(path.join(dir, 'old.ps1'), text); assert.equal((await write('old.ps1', text + 'x\n'))[0], text + 'x\n'); assert.equal((await write('old.ps1', text + 'x\n'))[0], text + 'x\n');
});

test('patched: a script of PowerShell that was empty, plain ASCII or in the old code page gets the mark with its first letters, by write and by edit', async t => {
  const dir = mkdtempSync(path.join(tmpdir(), 'strata-line-ends-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  const tool = new Patched({}, { cwd: dir, diffBasisMaxBytes: 1e7 }), mark = process.platform === 'win32' ? BOM : ''; tool.internals = { platform: 'linux' };
  const put = (name, bytes) => writeFileSync(path.join(dir, name), bytes), now = name => readFileSync(path.join(dir, name), 'utf8'), text = "'\u00c4rger \u2713'\n";
  for (const [before, what] of [['', 'empty'], ["'x'\n", 'ASCII'], [Buffer.from("'\u00fc'\n", 'latin1'), 'old code page']]) { put('w.ps1', before); const said = await tool.writeText(await tool.resolve('w.ps1'), text); assert.deepEqual([now('w.ps1'), said.after], [mark + text, text], what); }
  const edit = async (name, before, to) => { put(name, before); const said = await tool.editText(await tool.resolve(name), { oldString: 'x', newString: to, replaceAll: false }); assert.doesNotMatch(said.after, /\ufeff/, 'the model does not see it'); return now(name); };
  assert.equal(await edit('e.ps1', "'x'\r\n# y\r\n", '\u00fc'), mark + "'\u00fc'\r\n# y\r\n"); assert.equal(await edit('e.psm1', "'x'\n", 'y'), "'y'\n", 'still ASCII'); assert.equal(await edit('e.ps1', "'x\u00e4'\n", '\u00fc'), "'\u00fc\u00e4'\n", 'UTF-8 already');
  assert.equal(await edit('e.ps1', BOM + "'x'\n", '\u00fc'), BOM + "'\u00fc'\n"); assert.equal(await edit('e.py', "'x'\n", '\u00fc'), "'\u00fc'\n");
});

test('patched, write: a file that was read and is gone is written anew; one that changed is still protected', async t => {
  const dir = mkdtempSync(path.join(tmpdir(), 'strata-line-ends-')); t.after(() => rmSync(dir, { recursive: true, force: true }));
  for (const [Class, gone] of [[Shipped, /no longer exists/], [Patched, null]]) {
    const tool = new Class({}, { cwd: dir, diffBasisMaxBytes: 1e7 }), file = path.join(dir, 'g.txt'); tool.internals = { platform: 'linux' };
    writeFileSync(file, 'old'); const target = await tool.resolve('g.txt'), { version } = await tool.stat(target), write = () => tool.writeText(target, 'new', { kind: 'replaceIfVersion', version });
    writeFileSync(file, 'by somebody else'); await assert.rejects(write(), /changed since it was read/); assert.equal(readFileSync(file, 'utf8'), 'by somebody else');
    rmSync(file); if (gone) await assert.rejects(write(), gone); else { assert.equal((await write()).operation, 'create'); assert.equal(readFileSync(file, 'utf8'), 'new'); }
  }
});

test('patched, write: over a file that is no UTF-8 text, or a very big one, the text is stored as given', async t => {
  const f = files(t, Patched);
  assert.equal((await f.write(Buffer.from('\ufeffa\r\nb\r\n', 'utf16le'), 'a\nb\n')).text, 'a\nb\n');
  assert.equal((await f.write(Buffer.from([0xe9, 13, 10]), 'a\nb\n')).text, 'a\nb\n');
  const small = files(t, Patched, 8);
  assert.equal((await small.write('one\r\ntwo\r\n', 'a\nb\n')).text, 'a\nb\n');
});

function staged(t, { source = original, manifest = { name: '@deepseek-ai/dsh-fs-local', version: '0.2.1-alpha.3' } } = {}) {
  const root = mkdtempSync(path.join(tmpdir(), 'strata-harness-line-ends-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const file = path.join(root, HARNESS_LINE_ENDS_PATCH.file);
  mkdirSync(path.join(file, '..'), { recursive: true });
  writeFileSync(file, source); writeFileSync(path.join(root, 'node_modules', '@deepseek-ai', 'dsh-fs-local', 'package.json'), JSON.stringify(manifest));
  return { root, file };
}
test('staging patches the copy once and records it; another version, other bytes, a link or a second run refuse', t => {
  const f = staged(t), provenance = patchStagedHarnessLineEnds(f.root);
  assert.deepEqual(provenance, { ...HARNESS_LINE_ENDS_PATCH, afterSha256: sha256(readFileSync(f.file)) });
  assert.equal(readFileSync(f.file, 'utf8'), patchedLineEndsSource(original));
  assert.throws(() => patchStagedHarnessLineEnds(f.root), /unexpected lib\/index\.js SHA-256/, 'a second run');
  assert.equal(sha256(readFileSync(f.file)), provenance.afterSha256, 'a second run changes nothing');
  assert.throws(() => patchStagedHarnessLineEnds(staged(t, { manifest: { name: '@deepseek-ai/dsh-fs-local', version: '0.2.2-rc.3' } }).root), /expected @deepseek-ai\/dsh-fs-local 0\.2\.1-alpha\.3/);
  assert.throws(() => patchStagedHarnessLineEnds(staged(t, { source: original + '\n' }).root), /unexpected lib\/index\.js SHA-256/);
  const l = staged(t);
  linkSync(l.file, l.file + '.other');
  assert.throws(() => patchStagedHarnessLineEnds(l.root), /expected an unlinked staged module/);
  assert.equal(readFileSync(l.file, 'utf8'), original, 'nothing written when it refuses');
});
