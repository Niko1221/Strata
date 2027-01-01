// #6334: inline quotes. A Settings > All chats switch (off by default). With it off, Quote fills the card above the box and the prompt is byte-identical to before;
// with it on, Quote writes one line per passage into the message box itself ("Quoting the assistant: [passage]→"), puts the caret after the arrow so the answer
// follows it, and every press appends a line of its own. The message goes out exactly as typed, and the label is the app's own translated copy, so the line
// follows the interface language.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const root = new URL('..', import.meta.url);
const src = rel => readFileSync(fileURLToPath(new URL(rel, root)), 'utf8').replace(/\r\n/g, '\n');
const built = await build({ entryPoints: [fileURLToPath(new URL('src/lib/quotes.ts', root))], bundle: true, write: false, platform: 'node', format: 'esm' });
const Q = await import(`data:text/javascript;base64,${Buffer.from(built.outputFiles[0].text).toString('base64')}`);

test('the line: the source label, the passage between square brackets, an arrow, nothing else', () => {
  assert.equal(Q.inlineQuoteLine('Quoting the assistant', '1+1=2'), 'Quoting the assistant: [1+1=2]→');
  assert.equal(Q.inlineQuoteLine('Quoting you', '2+2=4'), 'Quoting you: [2+2=4]→');
  assert.equal(Q.inlineQuoteLine('引用助手的话', '3+3=6'), '引用助手的话: [3+3=6]→', 'the label is whatever the interface language says');
});

test('the passage is cleaned like every other quote: trimmed, bounded, and the corner brackets turned so it cannot end itself', () => {
  assert.equal(Q.inlineQuoteLine('L', '  hi  '), 'L: [hi]→');
  assert.equal(Q.inlineQuoteLine('L', 'he said 「hi」'), 'L: [he said 『hi』]→');
  assert.equal(Q.inlineQuoteLine('L', '   '), '', 'an empty passage makes no line');
  const line = Q.inlineQuoteLine('L', 'x'.repeat(Q.MAX_QUOTE_CHARS + 100));
  assert.ok(line.endsWith(']→') && line.length <= 'L: []→'.length + Q.MAX_QUOTE_CHARS, 'the passage stays inside its bound');
});

test('each press adds a line of its own and the caret lands after the arrow, where the answer goes', () => {
  let draft = '', caret = 0;
  const press = line => { const r = Q.insertInlineQuote(draft, caret, line); draft = r.draft; caret = r.caret; };
  press('Quoting the assistant: [1+1=2]→');
  assert.equal(draft, 'Quoting the assistant: [1+1=2]→');
  assert.equal(caret, draft.length);
  draft += ' Correct.'; caret = draft.length;
  press('Quoting the assistant: [2+2=4]→');
  assert.equal(draft, 'Quoting the assistant: [1+1=2]→ Correct.\nQuoting the assistant: [2+2=4]→');
  draft += ' Correct.'; caret = draft.length;
  press('Quoting you: [3+3=6]→');
  assert.equal(draft.split('\n').length, 3, 'one line per passage, the answers on their lines');
  assert.ok(draft.endsWith('Quoting you: [3+3=6]→'), 'the last press ends the draft after its arrow');
  assert.ok(draft.startsWith('Quoting the assistant: [1+1=2]→ Correct.'), 'the first answer is untouched');
});

test('a caret in the middle of a line keeps both halves and puts the quote on a line of its own', () => {
  const r = Q.insertInlineQuote('one two', 3, 'Q: [x]→');
  assert.equal(r.draft, 'one\nQ: [x]→\n two');
  assert.equal(r.caret, 11, 'after the arrow');
});

test('the caret is clamped: never negative, never past the draft', () => {
  assert.deepEqual(Q.insertInlineQuote('ab', 99, 'L'), { draft: 'ab\nL', caret: 4 });
  assert.deepEqual(Q.insertInlineQuote('ab', -5, 'L'), { draft: 'L\nab', caret: 1 });
  assert.deepEqual(Q.insertInlineQuote('a\n', 2, 'L'), { draft: 'a\nL', caret: 3 }, 'a draft that ends at a line break gets no blank line');
});

test('the switch is a saved preference, off by default, and every Quote button goes through it', () => {
  const store = src('src/lib/store.ts');
  assert.match(store, /inlineQuotes: false,/);
  assert.match(store, /inlineQuotes: parsed\.inlineQuotes === true,/);
  assert.match(store, /export function setInlineQuotes\(inlineQuotes: boolean\) \{ savePrefs\(\{ inlineQuotes \}\); \}/);
  const chat = src('src/screens/Chat.tsx');
  assert.match(chat, /const inlineQuotes = useStore\(s => s\.inlineQuotes\);/);
  assert.match(chat, /if \(!inlineQuotes\) \{ addQuote\(id, text, messageId, role\); return; \}/, 'off: the shipped card path, as it was');
  assert.match(chat, /const line = inlineQuoteLine\(tr\(role === 'user' \? 'Quoting you' : 'Quoting the assistant'\), text\);/, 'the label follows the interface language');
  assert.match(chat, /composer\.setDraft\(next\.draft\);/);
  assert.match(chat, /sel\.containsNode\(box, false\)/, 'a selection outside the box never moves the caret place');
  assert.ok(chat.indexOf('clear?.()') > chat.indexOf('const caret = inBox'), 'the page selection is read before the quote handler clears it');
  assert.equal((chat.match(/\baddQuote\(/g) || []).length, 1, 'no Quote button bypasses the switch');
  assert.match(chat, /onClick=\{\(\) => onQuote\(displayText, m\.id, 'user'\)\}/);
  assert.match(chat, /onClick=\{\(\) => onQuote\(answerText, m\.id, 'assistant'\)\}/);
  assert.match(chat, /toggleQuotes\(selection\.text, selection\.messageId, selection\.role,/, 'selecting words quotes them too');
  const settings = src('src/screens/Settings.tsx');
  assert.match(settings, /label: 'Inline quotes'/);
  assert.match(src('src/components/ShellSettings.tsx'), /export function InlineQuotesSetting\(\) \{\n    const on = useStore\(s => s\.inlineQuotes\);/);
});
