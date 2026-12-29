/** A streamed token changes one message. The others must not render again, or a long chat does work (and makes garbage) for every
 *  token in proportion to its whole history: measured 0.7 s of main-thread time for a 10-turn reply on a new chat and 1.9 s after ten
 *  replies, peak heap 95 MB instead of 50 MB (scripts/chat-growth.mjs). Source guards: the DOM is not available in this suite. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const chat = readFileSync(resolve(import.meta.dirname, '../src/screens/Chat.tsx'), 'utf8');

test('the message row is a memoised component', () => {
  assert.match(chat, /import \{[^}]*\bmemo\b[^}]*\} from 'react'/);
  assert.match(chat, /const Message = memo\(MessageView\)/);
});

test('the list passes handlers whose identity never changes', () => {
  assert.match(chat, /const messageHandlers = useMemo\(\(\) => Object\.fromEntries\([^;]*latestHandlers\.current[^;]*\) as typeof handlers, \[\]\);/);
  for (const name of ['onEditPrompt', 'onPreview', 'onOpenTimeSkip', 'onOpenLink'])
    assert.match(chat, new RegExp(`const handlers = \\{[^;]*\\b${name}: `), name);
  assert.match(chat, /<Message key=[\s\S]{0,700}?\{\.\.\.messageHandlers\}\/>/);
  assert.doesNotMatch(chat, /onEditPrompt=\{editPrompt\}|<Message [^/]*\{\.\.\.handlers\}/);
});

const store = readFileSync(resolve(import.meta.dirname, '../src/lib/store.ts'), 'utf8');

test('streamed text and reasoning are applied in groups, and everything else applies what is waiting first', () => {
  assert.match(store, /const queueText = \(kind: 'reasoning' \| 'delta', text: string\)/);
  assert.match(store, /const interval = foreground \? \(prose \? 48 : 90\) : 180/);
  assert.match(store, /waitingTimer \?\?= setTimeout\(flushWaiting, Math.max\(0, interval - \(performance.now\(\) - lastPaint\)\)\)/);
  // the order of frames the person sees is the order written: a frame of any other kind flushes first
  const handler = store.slice(store.indexOf("if (type === 'delta' || type === 'reasoning') {"));
  assert.match(handler, /^if [^{]+\{\s*if \(typeof frame\.text !== 'string'\) throw/);
  assert.match(handler, /queueText\(type, frame\.text\);\s*return;\s*\}\s*flushWaiting\(\);/);
  // a failure or the end of the turn never leaves text behind
  assert.match(store, /\} catch \(err\) \{\s*flushWaiting\(\);/);
  assert.match(store, /\} finally \{\s*flushWaiting\(\);/);
});
