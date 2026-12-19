// Search inside the current conversation: find text in the messages and jump between the ones that hold it. The pure matching logic is
// tested directly; the component wiring and the ten-catalog texts are checked by reading the source.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { transform } from 'esbuild';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const load = async name => {
  const { code } = await transform(src(name), { loader: 'ts', format: 'esm' });
  return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
};
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];

test('searchMessages finds the messages holding the text, case-insensitively, in chat order', async () => {
  const { searchMessages } = await load('lib/chat-search.ts');
  const msgs = [
    { id: 'a', role: 'user', content: 'Hello there', at: '' },
    { id: 'b', role: 'assistant', content: 'The answer is 42', at: '' },
    { id: 'c', role: 'user', content: 'tell me about ANSWER', at: '' },
  ];
  assert.deepEqual(searchMessages(msgs, 'answer'), ['b', 'c'], 'case-insensitive, chat order');
  assert.deepEqual(searchMessages(msgs, '  answer  '), ['b', 'c'], 'a padded query still matches');
});

test('searchMessages stays quiet on an empty or blank query and on no match', async () => {
  const { searchMessages } = await load('lib/chat-search.ts');
  const msgs = [{ id: 'a', role: 'user', content: 'Hello', at: '' }];
  assert.deepEqual(searchMessages(msgs, ''), [], 'empty query matches nothing');
  assert.deepEqual(searchMessages(msgs, '   '), [], 'blank query matches nothing');
  assert.deepEqual(searchMessages(msgs, 'zzz'), [], 'no match returns empty');
});

test('the component is wired into the chat toolbar and offers the search controls', () => {
  const comp = src('components/ChatSearch.tsx');
  assert.ok(comp.includes('export function ChatSearch({ session }'), 'the component exists');
  assert.ok(comp.includes("searchMessages(session.messages, query)"), 'it searches the session messages');
  assert.ok(comp.includes('data-search-hit'), 'it marks matching messages');
  assert.ok(comp.includes('scrollIntoView'), 'jumping scrolls to a match');
  const toolbar = src('components/ChatToolbar.tsx');
  assert.ok(toolbar.includes("import { ChatSearch } from './ChatSearch';"), 'the toolbar imports it');
  assert.ok(toolbar.includes('<ChatSearch session={session}/>'), 'the toolbar renders it');
});

test('the texts are in the catalog in all ten languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  const expect = { s9245: 'Search in this chat', s9246: 'Search this conversation', s9247: '{0} of {1}', s9248: 'No matches', s9249: 'Previous match', s9250: 'Next match' };
  for (const id of Object.keys(expect)) assert.equal(cat.en[id], expect[id], `en.${id}`);
  for (const l of LANGS) for (const id of Object.keys(expect)) assert.ok(typeof cat[l][id] === 'string' && cat[l][id].trim(), `${l}: ${id}`);
  const PLAIN = /(?<=\S) [;:?!]|« (?=\S)|(?<=\S) »/u;
  for (const id of Object.keys(expect)) {
    assert.equal(cat.fr[id].includes("'"), false, `French ${id}: straight apostrophe`);
    assert.equal(PLAIN.test(cat.fr[id]), false, `French ${id}: spacing`);
  }
});