import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, readdirSync, rmSync, symlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyTree } from '../server/copy-tree.mjs';
import { instead } from './helpers/timeskip-box.mjs';

// #8466: a recursive fs.cpSync of a path with a non-Latin character ends the Node 24.12 of the app with a native fast-fail on Windows (the host dies with no message when a skill
// from a Chinese-named folder is added). copyTree does the same copy with readdir / mkdir / copyFile.
const scratch = () => mkdtempSync(join(tmpdir(), 'strata-copytree-'));
const put = (file, text) => { mkdirSync(join(file, '..'), { recursive: true }); writeFileSync(file, text); };
const CJK = String.fromCharCode(0x6328, 0x62F6);

test('a folder tree is copied whole, also from and into folders with Chinese names', () => {
  const dir = scratch();
  try {
    const src = join(dir, CJK, 'skill');
    put(join(src, 'SKILL.md'), 'body'); put(join(src, 'sub', 'deeper', 'a.txt'), 'a'); put(join(src, 'sub', `${CJK}.txt`), 'b'); mkdirSync(join(src, 'empty'), { recursive: true });
    const dest = join(dir, `${CJK}-out`, 'copy');
    copyTree(src, dest);
    assert.equal(readFileSync(join(dest, 'SKILL.md'), 'utf8'), 'body');
    assert.equal(readFileSync(join(dest, 'sub', 'deeper', 'a.txt'), 'utf8'), 'a');
    assert.equal(readFileSync(join(dest, 'sub', `${CJK}.txt`), 'utf8'), 'b');
    assert.ok(existsSync(join(dest, 'empty')));
    assert.deepEqual(readdirSync(dest).sort(), ['SKILL.md', 'empty', 'sub']);
  } finally { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
});

test('force overwrites by default and keeps a file that is there when force is off; the filter leaves entries out', () => {
  const dir = scratch();
  try {
    put(join(dir, 'src', 'a.txt'), 'new'); put(join(dir, 'src', 'node_modules', 'x.js'), 'x'); put(join(dir, 'src', 'keep', 'k.txt'), 'k');
    put(join(dir, 'dst', 'a.txt'), 'old');
    copyTree(join(dir, 'src'), join(dir, 'dst'), { force: false });
    assert.equal(readFileSync(join(dir, 'dst', 'a.txt'), 'utf8'), 'old');
    copyTree(join(dir, 'src'), join(dir, 'dst'), { filter: s => !s.endsWith('node_modules') });
    assert.equal(readFileSync(join(dir, 'dst', 'a.txt'), 'utf8'), 'new', 'force (the default) overwrites');
    copyTree(join(dir, 'src'), join(dir, 'filtered'), { filter: s => !s.endsWith('node_modules') });
    assert.ok(!existsSync(join(dir, 'filtered', 'node_modules')), 'the filtered entry and what is under it are left out');
    assert.equal(readFileSync(join(dir, 'filtered', 'keep', 'k.txt'), 'utf8'), 'k');
  } finally { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
});

test('without the right to make links the content is copied, and a link to a folder above, round in a circle or to nowhere is no trap', () => {
  const dir = scratch(), src = join(dir, 'src'), to = (target, name) => symlinkSync(join(dir, target), join(dir, name), 'junction');
  try {
    put(join(src, 'a.txt'), 'a'); put(join(dir, 'one', '1.txt'), '1'); put(join(dir, 'two', '2.txt'), '2');
    to('src', 'src/self'); to('one', 'src/one'); to('two', 'one/two'); to('one', 'two/one'); to('nowhere', 'src/dead');
    instead('symlinkSync', () => { throw Object.assign(new Error('EPERM'), { code: 'EPERM' }); }, () => copyTree(src, join(dir, 'dst')));
    assert.deepEqual(readdirSync(join(dir, 'dst'), { recursive: true }).map(n => n.replaceAll('\\', '/')).sort(), ['a.txt', 'one', 'one/1.txt', 'one/two', 'one/two/2.txt']);
  } finally { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
});

test('a copy that stands apart leaves out what is too big behind a link to outside, each link by itself, and names it', () => {
  const dir = scratch(), src = join(dir, 'src'), to = (target, name) => symlinkSync(join(dir, target), join(dir, name), 'junction');
  try {
    put(join(src, 'own.bin'), 'x'.repeat(300_000)); put(join(dir, 'models', 'sub', 'm.gguf'), 'x'.repeat(300_000)); put(join(dir, 'small', 's.txt'), 's'); put(join(dir, 'many', 'f0'), 'f'); for (let i = 1; i < 5; i++) put(join(dir, 'many', 'f' + i), 'f');
    to('models', 'src/models'); to('small', 'src/small'); to('small', 'src/small2'); to('many', 'src/many');
    assert.deepEqual(copyTree(src, join(dir, 'dst'), { apart: true, room: 200_000 }), ['many', 'models']);
    assert.deepEqual(readdirSync(join(dir, 'dst')).sort(), ['own.bin', 'small', 'small2']); assert.ok(existsSync(join(dir, 'models', 'sub', 'm.gguf')));
    // The folder itself is opened through a link: that is no link out of it.
    to('src', 'door'); assert.deepEqual(copyTree(join(dir, 'door'), join(dir, 'dst2'), { apart: true, room: 200_000 }), ['many', 'models']); assert.deepEqual(readdirSync(join(dir, 'dst2')).sort(), ['own.bin', 'small', 'small2']);
  } finally { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); }
});

test('the host copies folders it did not make with copyTree: no recursive cpSync is left in the server code', () => {
  const server = fileURLToPath(new URL('../server/', import.meta.url));
  for (const name of readdirSync(server)) {
    if (!name.endsWith('.mjs') || name === 'copy-tree.mjs') continue;
    const text = readFileSync(join(server, name), 'utf8');
    assert.doesNotMatch(text, /cpSync\([^;\n]*recursive:\s*true/, `${name} copies a folder with a recursive cpSync (see copy-tree.mjs, #8466)`);
  }
  assert.ok(resolve(server).length > 0);
});
