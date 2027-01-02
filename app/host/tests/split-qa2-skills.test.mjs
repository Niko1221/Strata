// QA report F04: a skill created with "Skill enabled" off stays off, and it keeps its trigger phrases.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');

async function startHost(home) {
  const socket = createServer(); await new Promise(r => socket.listen(0, '127.0.0.1', r));
  const port = socket.address().port; await new Promise(r => socket.close(r));
  const child = spawn(process.execPath, ['server/index.mjs'], { cwd: root, env: { ...process.env, HOME: home, USERPROFILE: home, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'), STRATA_PORT: String(port), STRATA_REAL_ENGINE: '0', STRATA_WORKSPACE: join(home, 'work') }, stdio: 'ignore', windowsHide: true });
  const base = `http://127.0.0.1:${port}`;
  const call = async (path, method = 'GET', body) => {
    const response = await fetch(base + path, { method, headers: body ? { 'Content-Type': 'application/json' } : undefined, body: body ? JSON.stringify(body) : undefined });
    return { status: response.status, data: await response.json() };
  };
  for (let i = 0; i < 100; i++) { try { if ((await call('/api/skills')).status === 200) break; } catch { /* not up yet */ } await new Promise(r => setTimeout(r, 100)); }
  const stopped = new Promise(r => child.once('exit', r));
  return { call, stop: async () => { child.kill(); await stopped; } };
}

test('a new skill keeps its enabled state, trigger phrases and workspace scope after restart', { timeout: 60000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-qa2-skill-'));
  let host = await startHost(home);
  try {
    const off = await host.call('/api/skills', 'POST', { name: 'QA disabled creation check', description: 'a', body: 'Harmless test instructions.', enabled: false, triggers: ['qa check', ' ', 'qa check', 'disabled'] });
    assert.equal(off.status, 201);
    const row = off.data.skills.find(s => s.id === off.data.id);
    assert.equal(row.enabled, false, 'the answer to the save already says off');
    assert.deepEqual(row.triggers, ['qa check', 'disabled']);
    const on = await host.call('/api/skills', 'POST', { name: 'QA enabled one', description: '', body: 'More instructions.', enabled: true });
    assert.equal(on.data.skills.find(s => s.id === on.data.id).enabled, true);
    const plain = await host.call('/api/skills', 'POST', { name: 'QA no flag', body: 'Older callers send no flag.' });
    assert.equal(plain.data.skills.find(s => s.id === plain.data.id).enabled, true, 'no flag keeps the old behaviour: on');
    assert.equal(plain.data.skills.find(s => s.id === plain.data.id).onlyIn, null);
    const scoped = await host.call('/api/skills', 'POST', { name: 'QA scoped skill', body: 'Workspace-specific instructions.', onlyIn: 'root' });
    assert.equal(scoped.status, 201);
    assert.equal(scoped.data.skills.find(s => s.id === scoped.data.id).onlyIn, 'root');
    assert.equal((await host.call('/api/skills', 'POST', { name: 'QA missing workspace', body: 'Instructions.', onlyIn: 'missing' })).status, 400);
    assert.equal((await host.call('/api/skills', 'POST', { name: 'Bad', body: 'x', triggers: 'not a list' })).status, 400);
    assert.equal((await host.call('/api/skills', 'POST', { name: 'Oversize', body: 'x'.repeat(40001) })).status, 400);
    const localized = await host.call('/api/skills', 'POST', { name: '회의록', body: '회의록에서 결정 사항을 정리하세요.', triggers: [], description: '' });
    assert.equal(localized.status, 201);
    await host.stop();
    host = await startHost(home);
    const again = (await host.call('/api/skills')).data;
    assert.equal(again.find(s => s.id === off.data.id).enabled, false, 'still off after a restart');
    assert.deepEqual(again.find(s => s.id === off.data.id).triggers, ['qa check', 'disabled']);
    assert.equal(again.find(s => s.id === on.data.id).enabled, true);
    assert.equal(again.find(s => s.id === scoped.data.id).onlyIn, 'root');
    assert.equal(again.some(s => s.id === 'my-qa-missing-workspace'), false);
    const korean = again.find(s => s.id === localized.data.id);
    assert.equal(korean.name, '회의록');
    assert.equal(korean.description, '');
    assert.deepEqual(korean.triggers, []);
    assert.equal(again.some(s => s.id === 'my-oversize'), false);
  } finally { await host.stop(); await rm(home, { recursive: true, force: true, maxRetries: 3 }).catch(() => {}); }
});

test('a skill that another window changed since it was opened is not overwritten: the older form is told so', { timeout: 60000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-skill-twice-')), host = await startHost(home);
  try {
    const { data: { id } } = await host.call('/api/skills', 'POST', { name: 'Notes', body: 'Old words.', triggers: ['note'] });
    const save = body => host.call('/api/skills/' + id, 'PATCH', body), now = async () => (await host.call('/api/skills')).data.find(s => s.id === id);
    assert.equal((await save({ body: 'Words of A.', was: { body: 'Old words.' } })).status, 200);
    assert.equal((await save({ body: 'Words of A.', was: { body: 'Old words.' } })).status, 200, 'the same save once more');
    const late = await save({ body: 'Words of B.', was: { body: 'Old words.' } });
    assert.deepEqual([late.status, (await now()).body], [409, 'Words of A.']);
    assert.ok(Object.values(JSON.parse(await readFile(join(root, 'src/locales/guic-en.json'), 'utf8'))).includes(late.data.error), 'a sentence that every language has');
    assert.equal((await save({ triggers: ['b'], was: { triggers: ['note'] } })).status, 200, 'another field is no conflict');
    assert.deepEqual([(await now()).body, (await now()).triggers], ['Words of A.', ['b']]);
  } finally { await host.stop(); await rm(home, { recursive: true, force: true, maxRetries: 3 }).catch(() => {}); }
});

test('import requires the same reviewed folder and keeps original instructions, scope and edits across restarts', { timeout: 60000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-import-'));
  const path = join(home, 'incoming', 'notes');
  const library = join(home, 'work', 'skills');
  const source = '---\ntitle: Notes\ndescription: Meeting notes\n---\n\nOriginal instructions.\n';
  await mkdir(join(path, 'assets'), { recursive: true });
  await writeFile(join(path, 'SKILL.md'), source);
  const asset = join(path, 'assets', 'template.md');
  await writeFile(asset, 'one');
  let host = await startHost(home);
  const post = (action, body) => host.call('/api/skills/' + action, 'POST', body);
  const find = async id => (await host.call('/api/skills')).data.find(s => s.id === id);
  try {
    assert.equal((await post('add', { path })).status, 409);
    const preview = (await post('preview', { path })).data;
    assert.equal(preview.name, 'Notes');
    assert.equal(preview.description, 'Meeting notes');
    assert.equal(preview.body, 'Original instructions.');
    assert.equal(await find('ws-notes'), undefined);
    await assert.rejects(readdir(library), { code: 'ENOENT' });
    await writeFile(asset, 'two');
    const changed = await post('add', { token: preview.token, enabled: true });
    assert.equal(changed.status, 409);
    assert.equal(changed.data.code, 'skill-review-required');
    await assert.rejects(readdir(library), { code: 'ENOENT' });

    const { token } = (await post('preview', { path })).data;
    assert.equal((await post('add', { token, onlyIn: 'missing' })).status, 400);
    assert.equal((await post('add', { token, enabled: 'false' })).status, 400);
    assert.equal((await post('add', { token, body: '' })).status, 400);
    assert.equal(await find('ws-notes'), undefined);
    const parallelReview = (await post('preview', { path })).data;
    const added = await post('add', { token, body: 'Local instructions.', triggers: ['review notes'], onlyIn: 'root', enabled: false });
    assert.equal(added.status, 200);
    assert.equal(added.data.added, 'notes');
    assert.equal(added.data.id, 'ws-notes');
    const row = added.data.skills.find(s => s.id === 'ws-notes');
    assert.equal(row.enabled, false);
    assert.equal(row.onlyIn, 'root');
    assert.equal(row.originalBody, preview.body);
    assert.equal(row.body, 'Local instructions.');
    assert.deepEqual(row.triggers, ['review notes']);
    assert.equal(await readFile(join(library, 'notes', 'SKILL.md'), 'utf8'), source);
    assert.equal(await readFile(join(library, 'notes', 'assets', 'template.md'), 'utf8'), 'two');
    // It belongs to one workspace: chats in other folders never see it.
    await assert.rejects(readFile(join(home, 'data', 'agent', 'skills-live', 'notes', 'SKILL.md')), { code: 'ENOENT' });
    const [own] = await readdir(join(home, 'data', 'agent', 'skills-workspaces'));
    const live = join(home, 'data', 'agent', 'skills-workspaces', own, 'notes', 'SKILL.md');
    assert.match(await readFile(live, 'utf8'), /disable-model-invocation: true/);
    assert.equal((await post('add', { token })).status, 409);
    assert.equal((await post('preview', { path })).data.code, 'skill-already-exists');
    const away = join(home, 'temporarily-away');
    await rename(join(library, 'notes'), away);
    assert.equal(await find('ws-notes'), undefined);
    const conflict = await post('add', { token: parallelReview.token, body: 'Replacement.' });
    assert.equal(conflict.status, 409);
    assert.equal(conflict.data.code, 'skill-already-exists');
    assert.match(conflict.data.error, /different folder name/);
    await host.stop();
    host = await startHost(home);
    assert.equal((await post('preview', { path })).data.code, 'skill-already-exists');
    assert.equal(await find('ws-notes'), undefined);
    await rename(away, join(library, 'notes'));
    assert.deepEqual(await find('ws-notes'), row);
    assert.equal((await host.call('/api/skills/ws-notes', 'PATCH', { enabled: true })).status, 200);
    assert.doesNotMatch(await readFile(live, 'utf8'), /disable-model-invocation/);
    await rename(join(library, 'notes'), away);
    assert.equal(await find('ws-notes'), undefined);
    await host.call('/api/skills/code-review', 'PATCH', { enabled: false });
    await rename(away, join(library, 'notes'));
    assert.deepEqual(await find('ws-notes'), { ...row, enabled: true });
    await mkdir(join(library, 'unreviewed'));
    await writeFile(join(library, 'unreviewed', 'SKILL.md'), 'Dropped manually.');
    assert.equal((await find('ws-unreviewed')).enabled, false);

    const made = await host.call('/api/skills', 'POST', { name: 'Written', body: 'User instructions.' });
    const written = join(home, 'data', 'skills', 'written');
    await host.call('/api/skills/' + made.data.id, 'PATCH', { body: 'Keep my edit.' });
    await rename(written, away);
    const replacement = await host.call('/api/skills', 'POST', { name: 'Written', body: 'Replacement.' });
    assert.equal(replacement.status, 400);
    assert.match(replacement.data.error, /different skill name/);
    await rename(away, written);
    assert.equal((await find(made.data.id)).body, 'Keep my edit.');
    for (const id of ['code-review', 'ws-notes', made.data.id]) {
      assert.equal((await host.call('/api/skills/' + id, 'DELETE')).status, 200);
      assert.equal(await find(id), undefined);
    }
    assert.equal((await readdir(join(home, 'data', 'skills-removed'))).length, 2);
    const fresh = await post('add', { token: (await post('preview', { path })).data.token, enabled: true });
    const again = fresh.data.skills.find(s => s.id === 'ws-notes');
    assert.equal(again.body, preview.body);
    assert.equal(again.enabled, true);
    assert.equal(again.onlyIn, null);
  } finally { await host.stop(); await rm(home, { recursive: true, force: true, maxRetries: 3 }); }
});

test('a failed settings write leaves no new skill, failed toggle or removal behind', { timeout: 60000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-skill-failure-'));
  const host = await startHost(home);
  try {
    const created = await host.call('/api/skills', 'POST', { name: 'Keep', body: 'Keep this.', enabled: false });
    const id = created.data.id;
    const state = join(home, 'data', 'state.json');
    await rename(state, state + '.saved');
    await mkdir(state);
    const path = join(home, 'incoming');
    await mkdir(path);
    await writeFile(join(path, 'SKILL.md'), 'Source.');
    const { token } = (await host.call('/api/skills/preview', 'POST', { path })).data;
    assert.ok((await host.call('/api/skills/add', 'POST', { token })).status >= 400);
    assert.ok((await host.call('/api/skills', 'POST', { name: 'New', body: 'New.' })).status >= 400);
    assert.ok((await host.call('/api/skills/' + id, 'PATCH', { enabled: true })).status >= 400);
    assert.ok((await host.call('/api/skills/' + id, 'DELETE')).status >= 400);
    const rows = (await host.call('/api/skills')).data;
    assert.equal(rows.find(s => s.id === id).enabled, false);
    assert.equal(rows.some(s => s.id === 'ws-incoming' || s.id === 'my-new'), false);
    assert.deepEqual(await readdir(join(home, 'work', 'skills')), []);
    assert.deepEqual(await readdir(join(home, 'data', 'skills')), ['keep']);
    await rm(state, { recursive: true });
    await rename(state + '.saved', state);
    assert.equal((await host.call('/api/skills/add', 'POST', { token })).status, 200, 'a disk failure can be retried');
  } finally { await host.stop(); await rm(home, { recursive: true, force: true, maxRetries: 3 }); }
});

test('F05: the host refuses an output limit below 0 or above its maximum, and keeps the saved one', { timeout: 60000 }, async () => {
  const home = await mkdtemp(join(tmpdir(), 'strata-qa2-tokens-'));
  const host = await startHost(home);
  try {
    const value = async () => (await host.call('/api/engine')).data.expert.find(p => p.id === 'sample.maxTokens').value;
    assert.equal(await value(), 0);
    assert.equal((await host.call('/api/engine', 'PATCH', { expert: [{ id: 'sample.maxTokens', value: -1 }] })).status, 400);
    assert.equal((await host.call('/api/engine', 'PATCH', { expert: [{ id: 'sample.maxTokens', value: 1048577 }] })).status, 400);
    assert.equal((await host.call('/api/engine', 'PATCH', { expert: [{ id: 'sample.maxTokens', value: 2.5 }] })).status, 400);
    assert.equal(await value(), 0, 'nothing was saved');
    assert.equal((await host.call('/api/engine', 'PATCH', { expert: [{ id: 'sample.maxTokens', value: 4096 }] })).status, 200);
    assert.equal(await value(), 4096);
  } finally { await host.stop(); await rm(home, { recursive: true, force: true, maxRetries: 3 }).catch(() => {}); }
});
