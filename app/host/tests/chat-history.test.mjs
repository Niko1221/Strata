import test from 'node:test';
import assert from 'node:assert/strict';
import { historyMatches } from '../src/lib/chat-history.ts';

const chat = {
  title: 'Release notes',
  messages: [
    { id: '1', content: 'Check the KEYBOARD milestone first', photos: [{ name: 'board.jpg' }], attachments: [{name:'brief.pdf'}] },
    { id: '2', content: 'Confirm the keyboard milestone', artifacts: [{title:'Release-notes.csv'}] },
    { id: '3', content: 'Check Design', deliverables:[{name:'Checklist.md'}], media: [{title:'poster.png'}] },
  ],
};

test('history returns the message and excerpt, including case-insensitive matches and mixed content', () => {
  assert.deepEqual(historyMatches(chat, ' keyboard milestone ').map(m=>m.messageId), ['1','2']);
  assert.deepEqual(historyMatches(chat,'keyboard', true), [{ messageId:'1', excerpt:'Check the KEYBOARD milestone first' }]);
  assert.deepEqual(historyMatches(chat,'release notes'), []);
  assert.deepEqual(historyMatches(chat,'   '), []);
  for (const [name,id] of [['brief.pdf','1'],['poster.png','3'],['Checklist.md','3'],['Release-notes.csv','2'],['board.jpg','1']]) {
    assert.deepEqual(historyMatches(chat,name.toLowerCase()), [{messageId:id,excerpt:name}]);
  }
});

test('history retains searches spanning consecutive messages without duplicating whole transcripts', () => {
  assert.deepEqual(historyMatches(chat,'first confirm').map(m=>m.messageId),['2']);
  assert.deepEqual(historyMatches(chat,'milestone check').map(m=>m.messageId),['3']);
  assert.deepEqual(historyMatches(chat,'notes check').map(m=>m.messageId),['1']);
  const huge = { title:'Unrelated', messages:[{ id:'x', content:'a'.repeat(10000)+'MATCH'+'b'.repeat(10000) }] };
  const [{excerpt}] = historyMatches(huge,'match');
  assert.match(excerpt,/^…a+MATCHb+…$/);
  assert.ok(excerpt.length<120);
});
