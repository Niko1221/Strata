import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { bulkTargets, pruneCheckedIds, selectableChatIds, toggleAllChecked, toggleCheckedId } from '../src/lib/chat-bulk.ts';

const mk = (id, extra = {}) => ({
  id, title: `Chat ${id}`, createdAt: '2026-12-01T00:00:00Z', updatedAt: '2026-12-02T00:00:00Z',
  messages: [], workspace: 'w', tokensIn: 0, tokensOut: 0, ...extra,
});

test('G-23 (#8222, #9684): working chats are excluded from bulk archive/trash/delete targets', () => {
  const chats = [
    mk('active-1'),
    mk('working-1'),
    mk('archived-1', { archived: true }),
    mk('trashed-1', { trashedAt: '2026-12-10T00:00:00Z' }),
  ];
  const working = new Set(['working-1']);

  assert.deepEqual(selectableChatIds(chats, working), ['active-1', 'archived-1', 'trashed-1']);
  const all = toggleAllChecked(new Set(), chats, working);
  assert.deepEqual([...all].sort(), ['active-1', 'archived-1', 'trashed-1']);
  // Calling toggleAllChecked again clears the selection
  assert.equal(toggleAllChecked(all, chats, working).size, 0);

  const targets = bulkTargets(new Set(['active-1', 'working-1', 'archived-1', 'trashed-1']), chats, working);
  assert.deepEqual(targets.canArchive.map(c => c.id), ['active-1']);
  assert.deepEqual(targets.canUnarchive.map(c => c.id), ['archived-1']);
  assert.deepEqual(targets.canTrash.map(c => c.id), ['active-1', 'archived-1']);
  assert.deepEqual(targets.canRestoreTrash.map(c => c.id), ['trashed-1']);
  assert.deepEqual(targets.canPurge.map(c => c.id), ['trashed-1']);
});

test('G-23 (#8222, #9684): pruneCheckedIds drops chats no longer in the visible filter and toggleCheckedId toggles cleanly', () => {
  const visible = [mk('a'), mk('b')];
  let checked = toggleCheckedId(new Set(), 'a');
  checked = toggleCheckedId(checked, 'hidden');
  assert.deepEqual([...pruneCheckedIds(checked, visible, new Set())], ['a']);
  checked = toggleCheckedId(checked, 'a');
  assert.equal(checked.has('a'), false);
});

test('G-23 (#8222, #9684): AllChats wires Select mode, Archive, bulk Move to Trash, and permanent delete confirmation', () => {
  const sidebar = readFileSync(new URL('../src/app/Sidebar.tsx', import.meta.url), 'utf8');
  assert.match(sidebar, /className="history-bulkbar"/);
  assert.match(sidebar, /Move \{0\} chats to Trash\?/);
  assert.match(sidebar, /Delete \{0\} chats permanently\?/);
  assert.match(sidebar, /aria-multiselectable=\{selectMode \|\| undefined\}/);
  assert.match(sidebar, /runBulkArchive/);
  assert.match(sidebar, /runBulkTrash/);
});
