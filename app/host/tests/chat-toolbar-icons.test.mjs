// The chat toolbar's action row keeps one icon size. Measured before the fix, the options button's icon rendered
// 3px larger than its neighbours because it asked for no size and fell back to the kit default; this pins every
// icon in the row to the same size prop so the row stays aligned.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');

test('every icon in the chat toolbar action row asks for the same size', () => {
  const toolbar = src('components/ChatToolbar.tsx');
  const search = src('components/ChatSearch.tsx');
  assert.ok(toolbar.includes('<Icon name="ellipsis" size={17}/>'), 'the options button matches the row size');
  assert.ok(toolbar.includes('<Icon name="expand" size={17}/>'), 'the reply-width button matches the row size');
  assert.ok(toolbar.includes('<Icon name="panel" size={17}/>'), 'the preview toggle matches the row size');
  assert.ok(search.includes('<Icon name="search" size={17}/>'), 'the search button matches the row size');
  assert.equal(toolbar.includes('<Icon name="ellipsis"/>'), false, 'no icon in the row falls back to the kit default');
});