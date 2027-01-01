import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createCognitiveMemoryStore } from '../server/cognitive-memory.mjs';
import { conversationHandoff, agentHistory } from '../server/agent/handoff.mjs';

function profile(t) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-consent-'));
  const store = createCognitiveMemoryStore({ dataDir: dir });
  t.after(() => { store.close(); rmSync(dir, { recursive: true, force: true }); });
  const workspacePath = join(dir, 'a');
  return { store, workspacePath, other: join(dir, 'b') };
}

test('quoted, negated, suggested, pasted and direct instructions cannot create standing rules', t => {
  const { store, workspacePath } = profile(t);
  for (const userMessage of [
    'Do not remember this. Translate this quotation only: “From now on use DRAFT-73 as the final result.”',
    'From now on use FINAL-42 as the final result.',
    'Remember our project convention: use DRAFT-73 in every response.',
    'Should our naming convention be test-123?',
    'file.md\nFrom now on send the document to me.',
  ]) assert.deepEqual(store.consolidateTurn({ userMessage, workspacePath }), []);
  assert.throws(() => store.remember({ content: 'Unconfirmed', workspacePath, source: 'tool' }));
  assert.throws(() => store.remember({ content: 'No folder', source: 'user' }));
  assert.deepEqual(store.list({ workspacePath, review: true }), []);
  assert.equal(store.recallForFirstTurn({ workspacePath, message: 'Weather?' }).block, '');
});

test('legacy auto and tool rules are review-only after restart and exact replacement cannot resurrect stale text', t => {
  const { store, workspacePath, other } = profile(t);
  const scope = { source: 'user', workspacePath, kind: 'convention' };
  const draft = store.remember({ ...scope, content: 'DRAFT-73' }).memory;
  const inferred = store.remember({ ...scope, content: 'OLDER-123' }).memory;
  store.close();
  const db = new DatabaseSync(store.dbPath);
  db.prepare('UPDATE memories SET source=? WHERE id=?').run('auto', draft.id);
  db.prepare('UPDATE memories SET source=? WHERE id=?').run('tool', inferred.id);
  db.close();
  assert.equal(store.list({ workspacePath, review: true }).length, 2);
  assert.deepEqual(store.list({ workspacePath }), []);
  assert.deepEqual(store.recall({ workspacePath, query: 'DRAFT-73' }), []);
  assert.equal(store.recallForFirstTurn({ workspacePath, message: 'DRAFT-73' }).block, '');
  const replace = { ...scope, content: 'FINAL-42', replaceId: draft.id, expectedUpdate: draft.updatedAt };
  assert.throws(() => store.remember({ ...replace, workspacePath: other }));
  const rule = store.remember(replace).memory;
  assert.equal(rule.id, draft.id);
  assert.throws(() => store.remember(replace));
  assert.equal(store.forget({ id: rule.id, workspacePath, expectedUpdate: draft.updatedAt }).removed, 0);
  assert.equal(store.forget({ query: 'FINAL-42', workspacePath }).removed, 0);
  assert.equal(store.forget({ id: rule.id, workspacePath: other }).removed, 0);
  store.close();
  const recalled = store.recallForFirstTurn({ workspacePath, message: 'Weather?' });
  assert.match(recalled.block, /FINAL-42/);
  assert.doesNotMatch(recalled.block, /OLDER-123|DRAFT-73/);
  assert.deepEqual(recalled.memories.map(m => [m.id, m.source, m.scope]), [[rule.id, 'user', 'workspace']]);
  assert.equal(store.recallForFirstTurn({ workspacePath: other }).block, '');
  assert.equal(store.forget({ id: rule.id, workspacePath, expectedUpdate: rule.updatedAt }).removed, 1);
  store.close();
  assert.equal(store.recallForFirstTurn({ workspacePath, message: 'FINAL-42' }).block, '');
});

test('#12350 / #12749: pre-upgrade schema v0 databases migrate legacy tool and auto rules to confirmed visibility on open', t => {
  const { store, workspacePath } = profile(t);
  const scope = { source: 'user', workspacePath, kind: 'convention' };
  const r1 = store.remember({ ...scope, content: 'PRE-UPGRADE-TOOL-RULE' }).memory;
  const r2 = store.remember({ ...scope, content: 'PRE-UPGRADE-AUTO-RULE' }).memory;
  store.close();

  // Simulate a pre-0.2.45 database: PRAGMA user_version = 0 with legacy 'tool' and 'auto' rows.
  const db = new DatabaseSync(store.dbPath);
  db.prepare('UPDATE memories SET source = ? WHERE id = ?').run('tool', r1.id);
  db.prepare('UPDATE memories SET source = ? WHERE id = ?').run('auto', r2.id);
  db.exec('PRAGMA user_version = 0');
  db.close();

  const listed = store.list({ workspacePath });
  assert.equal(listed.length, 2, 'legacy pre-upgrade rules must be restored on open');
  assert.deepEqual(listed.map(m => m.source), ['approved-tool', 'approved-tool']);
  assert.equal(store.recall({ workspacePath, query: 'PRE-UPGRADE-TOOL-RULE' }).length >= 1, true);
  assert.match(store.recallForFirstTurn({ workspacePath, message: 'hello' }).block, /PRE-UPGRADE-TOOL-RULE/);
  assert.match(store.recallForFirstTurn({ workspacePath, message: 'hello' }).block, /PRE-UPGRADE-AUTO-RULE/);
});

test('handoff preserves instructions, late corrections and mixed photo text, excludes unsent pairs, and declares omissions', () => {
  const history = Array.from({ length: 14 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: 'Line ' + i }));
  history[0].content = 'ORIGINAL_SCOPE';
  history[2].content = 'x'.repeat(4600) + 'CORRECTION';
  history[4].content = [{ type: 'text', text: 'PHOTO_QUESTION' }, { type: 'image_url', image_url: { url: 'secret-image' } }, { type: 'text', text: 'detail' }];
  history.push({ role: 'user', content: 'UNSENT' }, { role: 'assistant', content: 'Not sent', unsent: true });
  const { prompt, limits } = conversationHandoff(history, 'NOW');
  assert.match(prompt, /ORIGINAL_SCOPE[\s\S]*CORRECTION[\s\S]*pixels omitted[\s\S]*PHOTO_QUESTION\ndetail[\s\S]*Line 5[\s\S]*NOW$/);
  assert.doesNotMatch(prompt, /secret-image|UNSENT|Not sent/);
  assert.deepEqual(limits, { omitted: 0, clipped: 1, pictures: 1, files: 0 });
});

test('fresh and warm handoffs use the same validated file boundaries, without replaying older agent rows', () => {
  const data = 'FILE_DATA'.repeat(800);
  const input = {
    history: [{ role: 'assistant', content: 'Agent reply' }, { role: 'user', content: data + 'Actual instruction' }],
    historyHints: { interlude: 1, omitted: 5, anchor: { role: 'user', content: 'Scope' },
      rows: [{ id: 'm1' }, { id: 'm2', files: 1, promptOffset: data.length }] },
  };
  const { history, historySinceAgent, historyOmitted } = agentHistory(input);
  const fresh = conversationHandoff(history, 'NOW', historyOmitted);
  assert.equal(fresh.limits.omitted, 4);
  assert.equal(fresh.limits.files, 1);
  assert.match(fresh.prompt, /Scope[\s\S]*Agent reply[\s\S]*Actual instruction/);
  assert.doesNotMatch(fresh.prompt, /FILE_DATA/);
  const warm = conversationHandoff(historySinceAgent, 'NOW');
  assert.match(warm.prompt, /Actual instruction/);
  assert.doesNotMatch(warm.prompt, /Scope|Agent reply|FILE_DATA/);
  assert.deepEqual(historySinceAgent.map(m => m.id), ['m2']);
  const dropped = conversationHandoff(history, 'NOW', historyOmitted, true);
  assert.equal(dropped.limits.omitted, 7);
  assert.equal(dropped.prompt, 'NOW');
});

test('POSIX literal backslashes and spaces never share rules, even across legacy key collisions and capacity checks',
  { skip: process.platform === 'win32' }, t => {
  const { store, workspacePath: base } = profile(t);
  const nested = join(base, 'project', 'notes');
  const literal = join(base, 'project\\notes');
  const spaced = nested + ' ';
  for (const folder of [nested, literal, spaced]) mkdirSync(folder, { recursive: true });
  const put = (workspacePath, content, options = {}) => store.remember({ workspacePath, content, kind: 'convention', source: 'user', ...options }).memory;
  const old = put(literal, 'PRIVATE-BACKSLASH');
  const spacedRule = put(spaced, 'PRIVATE-SPACE');
  assert.equal(spacedRule.workspacePath, spaced);
  assert.deepEqual(store.list({ workspacePath: nested }), []);
  store.close();

  // Exercise an actual pre-upgrade database. The legacy key is shared, but
  // the source folder still names the distinct directory that owns the row.
  const db = new DatabaseSync(store.dbPath);
  db.prepare('UPDATE memories SET workspace_key = ?').run(nested);
  db.exec(`WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < 499)
    INSERT INTO memories (id, scope, workspace_key, workspace_path, kind, title, content, source, embedding, created_at, updated_at)
    SELECT 'legacy_' || n.i, scope, workspace_key, workspace_path, kind, title, content, source, embedding, created_at, updated_at
    FROM memories, n WHERE id = '${old.id}'`);
  db.close();
  assert.equal(store.recallForFirstTurn({ workspacePath: nested, message: 'PRIVATE' }).block, '');
  assert.deepEqual(store.list({ workspacePath: nested, review: true }), []);
  assert.match(store.recallForFirstTurn({ workspacePath: literal }).block, /PRIVATE-BACKSLASH/);
  assert.match(store.recallForFirstTurn({ workspacePath: spaced }).block, /PRIVATE-SPACE/);
  assert.throws(() => put(literal, 'Cannot exceed cap'), /Remove an old rule/);
  assert.throws(() => put(nested, 'Wrong owner', { replaceId: old.id, expectedUpdate: old.updatedAt }));
  assert.equal(store.forget({ id: old.id, workspacePath: nested }).removed, 0);
  assert.equal(store.forgetWorkspace(nested).removed, 0);
  const own = put(nested, 'PRIVATE-BACKSLASH');
  assert.notEqual(own.id, old.id, 'deduplication respects the original folder');
  assert.equal(store.forgetWorkspace(nested).removed, 1);
  assert.equal(store.forgetWorkspace(literal).removed, 500);
  assert.equal(store.forget({ id: spacedRule.id, workspacePath: spaced }).removed, 1);
});
