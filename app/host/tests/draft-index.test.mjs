import test from 'node:test';
import assert from 'node:assert/strict';

test('unsent draft index tracks per-owner changes with no storage writes and only presence notifications', async t => {
  const values = new Map([
    ['strata.chat-draft.first', 'Restored text'],
    ['strata.chat-draft.second', '  \n'],
    ['strata.chat-draft.new.root', 'Untitled draft'],
    ['strata.unsent-files.expired', '1'],
  ]);
  let reads = 0;
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
    length:values.size, key:i=>[...values.keys()][i], getItem:k=>{reads++;return values.get(k);}
  }});
  t.after(() => Reflect.deleteProperty(globalThis,'sessionStorage'));
  const {draftText,trackDraft,observeDrafts} = await import('../src/lib/draft-index.ts');
  assert.equal(draftText('first'),'Restored text');
  for(const id of ['second','expired','new.root']) assert.equal(draftText(id),'');
  let notifications = 0;
  const unsubscribe = observeDrafts(()=>notifications++);
  for(const value of ['h','he','hel','hell','hello']) trackDraft('strata.chat-draft.second',value);
  assert.equal(notifications,1);
  assert.equal(draftText('second'),'hello');
  assert.equal(draftText('first'),'Restored text');
  trackDraft('strata.chat-draft.first','');
  trackDraft('strata.chat-draft.first','   ');
  assert.equal(notifications,2);
  assert.equal(draftText('first'),'');
  assert.equal(reads,2);
  unsubscribe();
  trackDraft('strata.chat-draft.second','');
  assert.equal(notifications,2);
});
