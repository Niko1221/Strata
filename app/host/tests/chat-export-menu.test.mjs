// The chat options menu offers the conversation export next to the session log download. The wiring and the reused
// catalog strings are checked by reading the source; the export itself is the existing store function behind /export.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = name => readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const LANGS = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];

test('the chat options menu exports the conversation through the existing store function', () => {
  const toolbar = src('components/ChatToolbar.tsx');
  assert.match(toolbar, /import \{[^}]*exportConversation[^}]*\} from '\.\.\/lib\/store'/, 'the toolbar imports exportConversation from the store');
  assert.ok(toolbar.includes('disabled={!session || !session.messages.length}'), 'the item is disabled without a session or without messages');
  assert.ok(toolbar.includes('onClick={() => { exportConversation(); setMenu(false); }}'), 'clicking it runs the export and closes the menu');
  assert.ok(toolbar.includes('tr("Export conversation")'), 'the item carries the existing label');
  assert.ok(toolbar.includes('tr("Download the active conversation as Markdown")'), 'the item explains the Markdown format');
});

test('the reused strings are in the catalog in all ten languages', () => {
  const cat = Object.fromEntries(LANGS.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/${l}.json`, import.meta.url), 'utf8'))]));
  assert.equal(cat.en.s0662, 'Export conversation');
  assert.equal(cat.en.s0539, 'Download the active conversation as Markdown');
  for (const l of LANGS) for (const id of ['s0539', 's0662']) assert.ok(typeof cat[l][id] === 'string' && cat[l][id].trim(), `${l}: ${id}`);
});