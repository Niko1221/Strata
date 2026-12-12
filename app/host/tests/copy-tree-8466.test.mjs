import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, existsSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyTree } from '../server/copy-tree.mjs';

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

test('the host copies folders it did not make with copyTree: no recursive cpSync is left in the server code', () => {
  const server = fileURLToPath(new URL('../server/', import.meta.url));
  for (const name of readdirSync(server)) {
    if (!name.endsWith('.mjs') || name === 'copy-tree.mjs') continue;
    const text = readFileSync(join(server, name), 'utf8');
    assert.doesNotMatch(text, /cpSync\([^;\n]*recursive:\s*true/, `${name} copies a folder with a recursive cpSync (see copy-tree.mjs, #8466)`);
  }
  assert.ok(resolve(server).length > 0);
});
