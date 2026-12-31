// QA report F03: a dialog opened from the narrow-window menu closes the menu and takes the keyboard.
// (The real behaviour is checked in a browser by scripts/qa2-flows.mjs; these keep the pieces from being taken out again.)
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const read = path => readFile(new URL(path, import.meta.url), 'utf8').then(s => s.replace(/\r\n/g, '\n'));

test('the sidebar closes before dialogs open and before navigating to the Tasks board', async () => {
  const side = await read('../src/app/Sidebar.tsx');
  assert.match(side, /<NavLink route="tasks"/);
  assert.match(side, /href=\{href\(route\)\}[^>]*onClick=\{\(\) => setNavOpen\(false\)\}/);
  for (const opener of ['setMoveId(menuId)', 'setDeleteDamagedId(id)', 'setRenameId(menuId)', 'setDeleteId(menuId)', 'setRecentOpen(true)', 'setRemoveWorkspaceId(w.id)', 'setRenameWsId(w.id)', 'setQuitOpen(true)']) assert.ok(side.includes(`setNavOpen(false); ${opener}`), `${opener} closes the menu`);
});

test('the Tasks screen owns the editor and delete confirmation independently of the sidebar and card menu', async () => {
  const page = await read('../src/screens/Tasks.tsx');
  const board = await read('../src/components/TaskBoard.tsx');
  assert.match(page, /const create = \(\) => open\(blank\(\)\)/);
  assert.match(page, /onClick=\{create\}/);
  assert.match(page, /onClick=\{\(\) => open\(currentTask\)\}/);
  assert.match(page, /<TaskEditor task=\{editor\} onClose=\{closeEditor\}/);
  assert.match(page, /<TaskBoard[^>]*[\s\S]*?onManage=\{manage\}/);
  assert.match(board, /actions.onManage\(task, e.currentTarget\)/);
  assert.match(page, /setMenu\(null\);\s+choose\(\);/);
  assert.match(page, /ask\(task, 'remove'\), locked/);
  assert.match(page, /<Btn data-initial-focus disabled=\{busy\}[^\n]*\s*\{remove \? tr\('Keep task'\)/);
  assert.match(page, /disabled=\{busy \|\| target.status === 'running'\}/);
});

test('a surface that opens moves the keyboard in even when animation frames are held back', async () => {
  const focus = await read('../src/lib/focus.ts');
  assert.match(focus, /const fallback = setTimeout\(/);
  assert.match(focus, /clearTimeout\(fallback\)/);
  assert.match(focus, /!el\.contains\(document\.activeElement\) && isTopSurface\(el\)/);
});
