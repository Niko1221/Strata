import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';

const bundled = await build({ entryPoints: ['src/lib/find-in-chat.ts'], bundle: true, write: false, format: 'esm', platform: 'node' });
const { findParts, stepFind, FIND_EVENT } = await import(`data:text/javascript;base64,${Buffer.from(bundled.outputFiles[0].text).toString('base64')}`);

test('find matches every occurrence literally and without case, keeping the written text', () => {
  assert.deepEqual(findParts('Hello hello HELLO', 'hello'), [
    { text: 'Hello', hit: true },
    { text: ' ', hit: false },
    { text: 'hello', hit: true },
    { text: ' ', hit: false },
    { text: 'HELLO', hit: true },
  ]);
  const text = 'The command is /compact. Run /compact again.', parts = findParts(text, '/compact');
  assert.equal(parts.filter(part => part.hit).length, 2);
  assert.equal(parts.map(part => part.text).join(''), text);
});

test('a dot or another punctuation mark is text, not a pattern', () => {
  const parts = findParts('a.b axb a.b', 'a.b');
  assert.deepEqual(parts, [
    { text: 'a.b', hit: true },
    { text: ' axb ', hit: false },
    { text: 'a.b', hit: true },
  ]);
  assert.equal(findParts('2 + 2 = 4', '2 + 2').filter(part => part.hit).length, 1);
  assert.equal(findParts('c:\\models\\qwen.gguf', '\\models\\qwen.gguf').filter(part => part.hit).length, 1);
});

test('no query, no match and empty text are safe', () => {
  assert.deepEqual(findParts('a chat', ''), [{ text: 'a chat', hit: false }]);
  assert.deepEqual(findParts('a chat', 'missing'), [{ text: 'a chat', hit: false }]);
  assert.deepEqual(findParts('', 'chat'), []);
});

test('stepping through matches wraps at both ends and an empty chat stays at zero', () => {
  assert.equal(stepFind(0, 3, 1), 1);
  assert.equal(stepFind(2, 3, 1), 0);
  assert.equal(stepFind(0, 3, -1), 2);
  assert.equal(stepFind(0, 0, 1), 0);
});

test('Ctrl+F is the find-in-chat command and the chat menu opens the same bar', async () => {
  const commands = await readFile('src/lib/commands.ts', 'utf8');
  const find = commands.split('\n').find(line => line.includes("id: 'find'"));
  assert.ok(find, 'the command is listed');
  assert.match(find, /key: 'f'/);
  assert.match(find, /FIND_EVENT/);
  const chat = await readFile('src/screens/Chat.tsx', 'utf8');
  assert.match(chat, /FIND_EVENT/, 'the chat listens for the command');
  assert.match(chat, /mark\.st-find-hit/, 'matches are counted in the transcript');
  const toolbar = await readFile('src/components/ChatToolbar.tsx', 'utf8');
  assert.match(toolbar, /FIND_EVENT/, 'the chat menu opens the same bar');
  assert.equal(FIND_EVENT, 'strata:find-in-chat');
});
