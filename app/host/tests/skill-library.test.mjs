import test from 'node:test';
import assert from 'node:assert/strict';
import { checkSkill, filterSkills, indexSkill, skillDraft } from '../src/lib/skill-library.ts';

const workspace = { id: 'w1', name: 'Client files' };
const base = {
  source: 'bundled', id: 'code-review', name: 'Review', description: 'Inspect changes',
  body: 'Flag defects.', enabled: true, triggers: ['review this', 'audit'],
};
const rows = [
  base,
  { ...base, id: 'no-body', body: '  \n' },
  { ...base, id: 'missing-body', body: undefined },
  { ...base, id: 'off', enabled: false },
  { ...base, id: 'elsewhere', source: 'workspace', onlyIn: 'w2' },
  { ...base, id: 'here', source: 'created', onlyIn: 'w1' },
].map(s => indexSkill(s, s.name, s.description, s.onlyIn === 'w1' ? workspace.name : '', 'w1'));

test('availability requires enabled, usable instructions and matching scope, Off is independent', () => {
  const available = filterSkills(rows, [], 'available');
  assert.deepEqual(available.counts, { all: 6, available: 2, off: 1 });
  assert.deepEqual(available.bundled.map(s => s.skill.id), ['code-review']);
  assert.deepEqual(available.added.map(s => s.skill.id), ['here']);
  const off = filterSkills(rows, [], 'off');
  assert.deepEqual(off.counts, available.counts);
  assert.deepEqual(off.bundled.map(s => s.skill.id), ['off']);
  assert.equal(off.total, 1);
});

test('search combines visible words, workspace names and IDs, skill IDs and triggers before counting', () => {
  const byScope = filterSkills(rows, ['client', 'changes', 'audit'], 'all');
  assert.deepEqual(byScope.counts, { all: 1, available: 1, off: 0 });
  assert.equal(byScope.added[0].skill.id, 'here');
  assert.equal(filterSkills(rows, ['code-review', 'this'], 'available').total, 1);
  assert.equal(filterSkills(rows, ['w2'], 'all').added[0].skill.id, 'elsewhere');
  assert.equal(filterSkills(rows, ['defects'], 'all').total, 0, 'does not search private instruction text');
});

test('import review defaults off in the selected workspace and sends no file override on activation', () => {
  const preview = { name: 'Project', body: 'A'.repeat(65000), description: '', triggers: ['one, two'], token: 'preview', folder: '/project' };
  const draft = skillDraft(preview, 'w1');
  assert.equal(draft.enabled, false);
  assert.equal(draft.onlyIn, 'w1');
  assert.equal(draft.body, preview.body);
  const check = checkSkill({ ...draft, enabled: true }, draft, [workspace]);
  assert.deepEqual(check.patch, { enabled: true });
  assert.deepEqual(check.issues, {});
  assert.equal(checkSkill({ ...draft, body: draft.body + '!' }, draft, [workspace]).issues.body, 64000);
});

test('existing scope is not silently widened when a workspace disappears', () => {
  const draft = skillDraft({ ...base, onlyIn: 'w2' });
  assert.equal(draft.onlyIn, 'w2');
  assert.equal(checkSkill(draft, draft, [workspace]).issues.onlyIn, 'workspace');
  const resolved = checkSkill({ ...draft, onlyIn: null }, draft, [workspace]);
  assert.deepEqual(resolved.issues, {});
  assert.deepEqual(resolved.patch, { onlyIn: null });
});

test('required fields, trigger count and per-field limits match creation and edit routes', () => {
  const initial = skillDraft();
  const valid = { ...initial, name: 'X'.repeat(80), body: 'a'.repeat(40000), description: 'b'.repeat(400),
    triggers: Array.from({ length: 32 }, (_, i) => String(i).padStart(160, 'X')).join(', ') };
  assert.deepEqual(checkSkill(initial, undefined, []).issues, { name: 'missing', body: 'missing' });
  assert.deepEqual(checkSkill(valid, undefined, []).issues, {});
  const over = { ...valid, name: valid.name + '!', body: valid.body + '!', description: valid.description + '!', triggers: valid.triggers + ', extra' };
  assert.deepEqual(checkSkill(over, undefined, []).issues, { name: 80, body: 40000, description: 400, triggers: 'triggers' });
  assert.deepEqual(checkSkill({ ...over, triggers: ' test, , REPLY ' }, valid, []).patch.triggers, ['test', 'REPLY']);
  const tooLong = { ...valid, name: 'n'.repeat(121), body: 'a'.repeat(64001), description: 'b'.repeat(501), triggers: 'f'.repeat(161) };
  assert.deepEqual(checkSkill(tooLong, valid, []).issues, { name: 120, body: 64000, description: 500, triggers: 'triggers' });
});
