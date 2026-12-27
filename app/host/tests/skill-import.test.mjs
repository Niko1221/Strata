import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { skillImports } from '../server/skill-import.mjs';
import { archiveSkillFolder } from '../server/skill-files.mjs';

async function fixture(t) {
  const home = await mkdtemp(join(tmpdir(), 'strata-skill-review-'));
  t.after(() => rm(home, { recursive: true, force: true, maxRetries: 3 }));
  const workspace = join(home, 'work');
  const source = join(home, '参考');
  const destination = join(workspace, 'skills', '参考');
  const file = join(source, 'SKILL.md');
  await mkdir(source);
  await writeFile(file, 'Example.');
  return { home, source, workspace, destination, file, ...skillImports(workspace) };
}

test('two confirmations of the same review install at most one copy and leave no staging files', async t => {
  const { preview, add, source, workspace, destination } = await fixture(t);
  const review = await preview(source);
  const ids = [];
  const commit = () => add(review, id => ids.push(id));
  const results = await Promise.allSettled([commit(), commit()]);
  assert.equal(results.filter(r => r.status === 'fulfilled').length, 1);
  assert.deepEqual(ids, ['ws-参考']);
  assert.equal(await readFile(join(destination, 'SKILL.md'), 'utf8'), 'Example.');
  assert.deepEqual(await readdir(workspace), ['skills']);
});

test('same-length changes, missing instructions and folders created by someone else invalidate the review', async t => {
  const { preview, add, file, source, destination, workspace } = await fixture(t);
  const review = await preview(source);
  await writeFile(file, 'Changed.');
  await assert.rejects(add(review, assert.fail), { code: 'skill-review-required' });
  assert.deepEqual(await readdir(workspace), []);
  const again = await preview(source);
  await rm(file);
  await assert.rejects(add(again, assert.fail), { code: 'skill-review-required' });
  await writeFile(file, '---\ntitle: Empty\n---\n\n');
  await assert.rejects(preview(source), /instructions/);
  await writeFile(file, 'Restored.');
  const latest = await preview(source);
  await mkdir(destination, { recursive: true });
  await writeFile(join(destination, 'SKILL.md'), 'Owned by someone else.');
  await assert.rejects(add(latest, assert.fail), { code: 'skill-already-exists' });
  assert.equal(await readFile(join(destination, 'SKILL.md'), 'utf8'), 'Owned by someone else.');
});

test('review does not follow linked content', async t => {
  const { preview, home, source } = await fixture(t);
  await symlink(home, join(source, 'link'), 'junction');
  await assert.rejects(preview(source), /Symbolic links/);
});

test('archive retention removes older backups first even when their names sort last', async t => {
  const { home, source } = await fixture(t);
  const archive = join(home, 'removed');
  await mkdir(join(archive, 'z-last-20010101000000-prev'), { recursive: true });
  const retained = archiveSkillFolder(source, archive, { maxCount: 1 });
  assert.equal((await readdir(archive)).length, 1);
  assert.equal(await readFile(join(retained, 'SKILL.md'), 'utf8'), 'Example.');
});
