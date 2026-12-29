// The change between two states as text (server/agent/text-diff.mjs): what the page shows and what the second try reads.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { decode, diffText, fileDiff, openText } from '../server/agent/text-diff.mjs';
const b = t => Buffer.from(t), many = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n') + '\n';

test('one changed line, with three lines around it and its place', () => {
  const old = many(20, i => 'line ' + (i + 1));
  assert.equal(fileDiff('a.txt', b(old), b(old.replace('line 10\n', 'ten\n'))), '=== a.txt\n@@ line 7 @@\n line 7\n line 8\n line 9\n-line 10\n+ten\n line 11\n line 12\n line 13');
});
test('the place counts the lines that are there now; where the first line went it is line 1', () => {
  const old = many(30, i => 'line ' + (i + 1)); assert.match(fileDiff('a.txt', b(old), b(old.replace('line 1\n', '').replace('line 20\n', ''))), /^=== a\.txt\n@@ line 1 @@\n-line 1\n line 2\n[^]*\n@@ line 16 @@\n line 17\n line 18\n line 19\n-line 20\n line 21\n/);
});
test('new, deleted, empty', () => {
  assert.equal(fileDiff('n.txt', null, b('a\nb\n')), '=== n.txt (new)\n@@ line 1 @@\n+a\n+b');
  assert.equal(fileDiff('d.txt', b('a\n'), null), '=== d.txt (deleted)\n@@ line 1 @@\n-a');
  assert.equal(fileDiff('e.txt', null, b('')), '=== e.txt (new)\nempty'); assert.equal(fileDiff('e.txt', b(''), null), '=== e.txt (deleted)\nempty');
});
test('only line ends, a byte order mark, no line end at the end', () => {
  assert.match(fileDiff('a', b('a\r\nb\r\n'), b('a\nb\n')), /only line ends or the encoding changed$/); assert.match(fileDiff('a', b('a\n'), b('\ufeffa\n')), /only line ends or the encoding changed$/);
  assert.match(fileDiff('a', b('a'), b('a\n')), /only line ends/);
});
test('UTF-16, windows-1252, not text', () => {
  assert.equal(decode(Buffer.from('\ufeffä→', 'utf16le')), 'ä→'); assert.equal(decode(Buffer.from('\ufeffä→', 'utf16le').swap16()), 'ä→'); assert.equal(decode(Buffer.from([0x47, 0x72, 0xf6, 0xdf, 0x65])), 'Größe');
  assert.match(fileDiff('u', Buffer.from('\ufeffeins\n', 'utf16le'), Buffer.from('\ufeffzwei\n', 'utf16le')), /-eins\n\+zwei$/);
  assert.equal(fileDiff('x.bin', Buffer.from([0, 1, 2]), Buffer.from([0, 1])), '=== x.bin\nnot text, 3 -> 2 bytes');
});
test('5,000 changed lines and 200,000 equal ones under a second or two', () => {
  const t = performance.now(), text = fileDiff('big', b(many(5000, i => 'old ' + i)), b(many(5000, i => 'new ' + i))); assert.ok(text.includes('+new 4999')); fileDiff('long', b(many(200_000, i => 'l' + i)), b(many(200_000, i => (i === 9 ? 'x' : 'l' + i))));
  assert.ok(performance.now() - t < 5000, `${Math.round(performance.now() - t)} ms`);
});
test('a middle that is too big to compare is shown as one block, old out, new in', () => {
  const file = (n, x) => b(many(n, i => (i === 1000 ? 'the same' : x + i))); assert.match(fileDiff('a', file(1900, 'old'), file(1900, 'new')), /^ the same$/m); const text = fileDiff('a', file(2100, 'old'), file(2100, 'new')); assert.match(text, /^-the same$[^]*^-old2099\n\+new0$[^]*^\+the same$/m);
});
test('a text that has exactly the room is shown, with one character less it is named; of many that do not fit 40 are named and the rest counted', () => {
  const one = { path: 'a', before: null, after: b('x\n') }, two = diffText([one, one]); assert.equal(diffText([one, one], two.length), two); assert.match(diffText([one, one], two.length - 1), /\n\n=== too long to show here: a$/);
  const list = n => diffText(Array.from({ length: n }, (_, i) => ({ path: 'f' + i, before: null, after: b('y') })), 1); assert.match(list(40), /, f39$/); assert.match(list(43), /, f39 and 3 more$/);
});
test('what does not fit is named, what comes after it is still shown', () => {
  const list = [{ path: 'big.txt', before: null, after: b('x'.repeat(5000)) }, { path: 'small.txt', before: null, after: b('small\n') }], text = diffText(list, 1000);
  assert.ok(text.length < 1000); assert.match(text, /\+small/); assert.match(text, /=== too long to show here: big\.txt$/);
  assert.ok(diffText(Array.from({ length: 400 }, (_, i) => ({ path: `${'long'.repeat(20)}${i}`, before: null, after: b('y'.repeat(300)) })), 1000).length < 6000);
});
test('files over 20 MB together are named, not read', () => {
  const big = Buffer.alloc(10_000_001, 'a\n'), t = performance.now(); assert.equal(diffText([{ path: 'big.csv', before: big, after: big }]), '=== too long to show here: big.csv'); assert.ok(performance.now() - t < 1000);
});
test('one endless line does not eat the room', () => {
  const text = fileDiff('min.js', b('a'.repeat(150_000)), b('b'.repeat(150_000))); assert.ok(text.length < 2200, String(text.length)); assert.match(text, /^-a{1000} \.\.\. 149000 more$/m);
});

test('for the model: files that are closed to it are left out, with their names, and it is said; nothing else changes', () => {
  const file = (path, after, before = null) => ({ path, before: before && b(before), after: after && b(after) }), shut = p => /^(?:privat\/|key\.txt$)/.test(p);
  const list = [file('a.md', '=== privat/x\n\n=== b\n'), file('key.txt', 'K1\n'), file('privat/n.txt', 'K2\n\n=== a.md\nK3\n', 'K4\n'), file('privat/gone.txt', null, 'K5\n'), file('z.txt', 'z\n')], open = openText(diffText(list), shut);
  assert.equal(open, diffText([list[0], list[4]]) + '\n\n=== files in folders that the person has blocked are left out'); assert.equal(openText(diffText(list), () => false), diffText(list)); assert.equal(openText('', () => false), '');
  assert.match(openText(diffText([file('big.txt', 'x'.repeat(5000)), file('privat/big.txt', 'x'.repeat(5000)), file('s.txt', 's\n')], 1000), shut), /^=== s\.txt[^]*\n\n=== too long to show here: big\.txt\n\n=== files in/); assert.equal(openText(diffText([list[2]]), shut), '=== files in folders that the person has blocked are left out');
  assert.equal(openText(diffText([file('privat/x\n\n=== a.md', 'K6\n')]), shut).includes('K6'), false, 'a name with line breaks (Linux)');
});
