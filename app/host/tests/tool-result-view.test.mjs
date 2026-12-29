// What the model reads of a long tool result: the changes of a diff, the matches of a search, the last state of a progress bar, every line of a big file.
import test from 'node:test';
import assert from 'node:assert/strict';
import { apply, projectResults } from '../server/agent/plugins/strata-results.mjs';
import { standardPreset } from '../server/agent/preset.mjs';

/** The result as it goes into the log of the chat. */
async function logged(name, text, window, args = {}) {
  const on = [], services = { llm: { resolveModelInfo: async () => ({ context: { contextWindow: window } }) }, spillStore: { saveText: async () => ({ locator: '/t/whole.txt', retrievalHint: 'Read it.' }) } };
  apply({ on: (event, fn) => { if (event === 'tools/post-execute') on.push(fn); }, get: key => services[key], tools: { register() {}, get: () => null } });
  const exec = { name, arguments: args, callId: 'c', agent: { id: 'a', session: { header: { id: 's' }, requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } } };
  let decision = { kind: 'accept' };
  for (const fn of on) { const before = decision; decision = await fn(exec, { content: [{ type: 'text', text }] }, async () => before); }
  return (decision.content ?? [{ text }])[0].text;
}
/** The same result as a request to the model shows it. */
function requested(name, text) {
  const messages = [{ role: 'assistant', content: [{ type: 'tool-call', id: 'c', name, arguments: '{}' }] }, { id: 'm', role: 'tool', toolCallId: 'c', content: [{ type: 'text', text }] }];
  return projectResults({ sessionId: 's', tools: [{ name }, { name: 'result_range' }], messages }).messages.at(-1).content[0].text;
}
const count = (text, re) => (text.match(re) ?? []).length;

const diff = (files, hunks, dir = 'src/') => Array.from({ length: files }, (_, f) => `diff --git a/${dir}m${f}.ts b/${dir}m${f}.ts\nindex 1a2b3c4..5d6e7f8 100644\n--- a/${dir}m${f}.ts\n+++ b/${dir}m${f}.ts\n` + Array.from({ length: hunks }, (_, h) =>
  `@@ -${h * 40 + 1},14 +${h * 40 + 1},14 @@ function f${h}()\n` + Array.from({ length: 4 }, (_, i) => `   const context${i} = readValue(${i});\n-  const price${i} = oldPrice(${i});\n+  const price${i} = newPrice(${i}, currency);`).join('\n')).join('\n')).join('\n') + '\n';

test('a diff of ordinary size is shown whole, a long one with changed lines of every file', () => {
  const small = diff(5, 3); assert.ok(small.length > 7000 && count(small, /^[+-] /gm) === 120);
  assert.equal(requested('pwsh', small), small);
  const long = requested('pwsh', diff(12, 5));
  assert.match(long, /^Git diff preview/);
  assert.ok(count(long, /^\d+ \| [+-]  const /gm) >= 40, long);
  // Many hunks: their heads alone would fill the room.
  for (const [files, hunks] of [[8, 10], [20, 8], [3, 60]]) {
    const out = requested('pwsh', diff(files, hunks)), rows = out.split('\n').filter(r => /^\d+ \| /.test(r)), heads = rows.filter(r => / \| @@ /.test(r)).length;
    assert.ok(count(out, /^\d+ \| [+-]  const /gm) >= 40 && rows.every((r, i) => !/ \| @@ /.test(r) || / \| [+-] /.test(rows[i + 1] ?? '')), `${files} files with ${hunks} hunks each, ${heads} heads:\n` + out);
    for (let f = 0; f < files; f++) assert.match(out, new RegExp(`diff --git a/src/m${f}\\.ts [^\\n]*\\n(?:\\d+ \\| (?:---|\\+\\+\\+|index) [^\\n]*\\n)*\\d+ \\| @@ [^\\n]*\\n\\d+ \\| [+-] `), 'the first change of file ' + f);
  }
  // Room for some second hunks only: the first hunk of every file shows both sides of its change before.
  const both = requested('pwsh', diff(18, 8)), parts = both.split(/^\d+ \| diff --git /m).slice(1), seconds = parts.filter(part => / f1\(\)\n/.test(part)).length;
  assert.ok(seconds > 0 && seconds < 18, both); assert.deepEqual(parts.filter(part => !/ f0\(\)\n\d+ \| - [^\n]*\n\d+ \| \+ /.test(part)), []);
  // Many files, or long names: a change of each one comes before the second change of another.
  for (const [files, hunks, dir] of [[30, 3], [40, 2], [60, 2], [80, 2], [30, 3, 'packages/some-long-name/src/components/deep/']]) for (const lineEnd of ['\n', '\r\n']) {   // Select-Object writes \r\n
    const out = requested('pwsh', diff(files, hunks, dir).replaceAll('\n', lineEnd)).replaceAll('\r', ''), after = out.split(/^\d+ \| (?=(?:diff --git a\/)?\S+\/m\d+\.ts(?: |$))/m).slice(1);
    assert.equal(after.length, files, out); assert.deepEqual(after.filter(part => !/^\d+ \| [+-]  const /m.test(part)), [], `${files} files with ${hunks} hunks each, ${JSON.stringify(lineEnd)}`);
  }
});

test('a long diff that was cut, or that changes lines beginning with -- or ++, is shown and never stops the chat', async () => {
  const file = (n, changed) => [`diff --git a/src/f${n}.sql b/src/f${n}.sql`, 'index 1111111..2222222 100644', `--- a/src/f${n}.sql`, `+++ b/src/f${n}.sql`, '@@ -10,7 +10,7 @@ select', ' before one', ' before two', ' before three', ...changed, ...Array.from({ length: 12 }, (_, i) => ` line ${i} behind the change, with some words in it`)];
  const files = (n, changed = ['-old words', '+new words']) => Array.from({ length: n }, (_, i) => file(i, changed)).flat(), all = files(61);
  // git diff | head -n N. The size at 60 files is above what a window of 32K takes, so the log holds the preview already.
  for (let behind = 0; behind < 22; behind++) for (const n of [40, 60]) {
    const rows = all.slice(0, n * 22 + behind), out = requested('pwsh', rows.join('\n'));
    assert.match(out, /^Git diff preview/, `${rows.length} rows`); assert.ok(count(out, /^\d+ \| -old words$/gm) >= n, out);
    if (n === 60) assert.match(await logged('pwsh', rows.join('\n'), 32768), /^Git diff preview[^]* \| -old words\n/, `${rows.length} rows`);
  }
  // A comment taken out, a rule put in, a counter: inside a hunk these are no heads of a file.
  for (const row of ['--- old remark', '+---', '+++i;', '---i;']) {
    const out = requested('pwsh', files(40, [row]).join('\n')), shown = out.split('\n').filter(r => r.endsWith(' | ' + row)).length;
    assert.equal(shown, 40, row + '\n' + out); assert.match(out, row[0] === '+' ? /^40 files, \+40 \/ -0\./m : /^40 files, \+0 \/ -40\./m);
  }
});

test('a file with a merge conflict between ordinary files of a long diff is named, its rows are shown and counted', () => {
  const plain = (n, name) => Array.from({ length: n }, (_, i) => [`diff --git a/${name}${i}.js b/${name}${i}.js`, 'index 1..2 100644', `--- a/${name}${i}.js`, `+++ b/${name}${i}.js`, '@@ -10,7 +10,7 @@', '-old words', '+new words', ...Array(24).fill(' a line behind the change, with some words in it')]).flat();
  const both = (kind, rows) => [`diff --${kind} src/both.js`, 'index 1,2..0', '--- a/src/both.js', '+++ b/src/both.js', '@@@ -10,3 -10,3 +10,7 @@@ price() {', '  same', ...rows, '  end'];
  // A row has one sign for each side. The heads --- and +++ are no changes.
  const conflict = ['++<<<<<<< HEAD', ' +return 1.19;', '++=======', '+ return 1.07;', '++>>>>>>> feature'];
  for (const kind of ['cc', 'combined']) for (const behind of [0, 10]) {
    const out = requested('pwsh', [...plain(25, 'a'), ...both(kind, conflict), ...plain(behind, 'b')].join('\n')), n = 25 + behind;
    assert.match(out, new RegExp(`^${n + 1} files, \\+${n + 5} / -${n}\\.`, 'm')); assert.equal(count(out, / \| -old words$/gm), n);
    let at = out.indexOf(` | diff --${kind} src/both.js\n`); assert.ok(at > 0, out);
    for (const row of ['@@@ -10,3 -10,3 +10,7 @@@ price() {', ...conflict]) { const next = out.indexOf(' | ' + row + '\n', at); assert.ok(next > at, row + '\n' + out); at = next; }
  }
  assert.match(requested('pwsh', [...plain(25, 'a'), ...both('cc', ['- gone here', ' -gone there', '--gone'])].join('\n')), /^26 files, \+25 \/ -28\./m);
  assert.match(requested('pwsh', [...plain(25, 'a'), ...both('cc', [])].join('\n')), /^26 files, \+25 \/ -25\./m);
});

const body = Array(22).fill(' a line behind the change, with some words in it');
/** One file of a diff as git writes it. `from`: its name before it was moved. */
function changed(name, from) {
  const quoted = s => { const t = [...Buffer.from(s)].map(b => b > 127 ? '\\' + b.toString(8) : String.fromCharCode(b)).join(''); return t === s ? s : `"${t}"`; };
  const [a, b] = [quoted('a/' + (from ?? name)), quoted('b/' + name)];
  return [`diff --git ${a} ${b}`, ...(from ? ['similarity index 96%', 'rename from ' + quoted(from), 'rename to ' + quoted(name)] : []), 'index 1..2 100644', '--- ' + a, '+++ ' + b, '@@ -10,7 +10,7 @@ f() {', '-old words', '+new words', ...body];
}
const many = (n, make) => Array.from({ length: n }, (_, i) => make(i)).flat().join('\n');
/** What stands between the row of a file and the next one, by name. */
const byFile = out => Object.fromEntries(out.split(/^\d+ \| (?=[^\n]*\/f\d+\.js$)(?!rename |---|\+\+\+)/m).slice(1).map(part => [part.split('\n')[0], part]));

test('a long diff of moved files, of names with umlauts or of very many files shows changes and not names alone', async () => {
  const deep = i => `packages/some-long-name/src/components/deep/f${i}.js`, old = i => `packages/other-old-name/src/components/deep/f${i}.js`;
  const kinds = [[25, deep, old], [60, deep, old], [60, i => `Pakete/Prüfung/Übersicht/Größen/f${i}.js`], [60, i => `src/f${i}.js`, i => `alt/ü/f${i}.js`]];
  for (const [n, name, from] of kinds) for (const window of [32768, 131072]) {
    const text = many(n, i => changed(name(i), from?.(i))), out = await logged('pwsh', text, window), parts = Object.values(byFile(out)), label = `${name(1)}, ${n} files at ${window}:\n` + out;
    if (out === text) { assert.equal(`${n} ${window}`, '25 131072', 'only this one fits whole'); continue; }
    assert.match(out, /^Git diff preview/); assert.equal(parts.length, n, label); assert.deepEqual(parts.filter(p => !/^\d+ \| -old words$/m.test(p)), [], label);
    if (from) assert.equal(count(out, /^\d+ \| rename from /gm), n, 'the old name is said once: ' + label);
    assert.ok(out.length < 9000, label);
  }
  // The new name, and the whole row where a folder makes it doubtful.
  const files = byFile(requested('pwsh', many(40, i => i ? changed(deep(i), old(i)) : changed('a b/x/f0.js', 'c/f0.js'))));
  assert.ok(files[deep(1)] && files['diff --git a/c/f0.js b/a b/x/f0.js'], Object.keys(files).join('\n'));
  // A window of 16K has less room: the names are cut short earlier there, for the changes.
  const long = '-old line of usual length that was changed, with some words behind it', small = await logged('pwsh', many(22, i => changed(deep(i)).map(row => row === '-old words' ? long : row)), 16384); assert.equal(small.split(' | ' + long + '\n').length - 1, 22, small);
  // The names of 200 files take twice the usual room: some changes come on top of them.
  const all = await logged('pwsh', many(200, i => changed(deep(i))), 131072); assert.equal(Object.keys(byFile(all)).length, 200); assert.ok(count(all, /-old words$/gm) > 100 && all.length < 16000, all);
});

test('a long diff that begins with a merge names every file and shows its conflicts', async () => {
  const merge = i => [`diff --cc src/some/deep/folder/f${i}.js`, 'index 1,2..0', `--- a/src/some/deep/folder/f${i}.js`, `+++ b/src/some/deep/folder/f${i}.js`, '@@@ -10,7 -10,7 +10,11 @@@ f() {', '++<<<<<<< HEAD', ' +return 1.19;', '++=======', '+ return 1.07;', '++>>>>>>> feature', ...body.map(row => ' ' + row)];
  for (const [text, n, plain] of [[many(60, merge), 60, 0], [many(41, i => i ? changed(`src/f${i}.js`) : merge(0)), 1, 40]]) for (const out of [requested('pwsh', text), await logged('pwsh', text, 32768), await logged('pwsh', text, 131072)]) {
    if (out === text) { assert.ok(text.length < 49000); continue; }
    assert.match(out, new RegExp(`^Git diff preview[^\\n]*\\n${n + plain} files, \\+${5 * n + plain} / -${plain}\\.`)); assert.equal(Object.keys(byFile(out)).length, n + plain, out);
    assert.equal(count(out, / \| \+\+<<<<<<< HEAD$/gm), n, out); assert.equal(count(out, / \| -old words$/gm), plain, out);
  }
  // The names of the merges count too when it is decided whether the names take too much room.
  const mixed = requested('pwsh', many(63, i => i < 3 ? changed(`packages/some-long-name/src/components/deep/f${i}.js`) : merge(i)).replaceAll('src/some/deep/folder/', 'packages/some-long-name/src/components/deep/')); assert.ok(count(mixed, / \| \+\+<<<<<<< HEAD$/gm) > 10, mixed);
  // One sign a row in an ordinary file: a point of an indented list is no change.
  assert.match(requested('pwsh', many(40, i => [...changed(`docs/f${i}.md`), ...Array(9).fill('  - a point of a list')])), /^40 files, \+40 \/ -40\./m);
});

test('a call of write or edit with an argument that the tool does not have is told so', async () => {
  const on = {}, tool = { parameters: { properties: { file_path: {}, content: {} } } }; apply({ on: (event, fn) => (on[event] ??= []).push(fn), get: () => null, tools: { register() {}, get: () => tool } });
  for (const [name, note] of [['write', true], ['edit', true], ['mcp__shop__list', false]]) {
    const exec = { name, arguments: { file_path: '/w/a', encoding: 'utf8' }, callId: 'c' }, content = [{ type: 'text', text: 'Done.' }]; await on['tools/execute'][0](exec, async () => {});
    const out = await on['tools/post-execute'][0](exec, { content }, async () => ({ kind: 'accept', content }));
    assert.equal(out.content[0].text, 'Done.' + (note ? `\n[Ignored, not an argument of ${name}: encoding. It has: file_path, content.]` : ''));
  }
});

test('the preview of a search over many files keeps a match under each path', () => {
  const text = 'Found 80 matches\n' + Array.from({ length: 80 }, (_, i) => `\nsrc/module${i}/index.ts\nLine 1: export const p${i} = totalPrice(cart); // checkout`).join('\n') + '\n';
  const out = requested('grep', text);
  assert.ok(text.length > 6144 && count(out, /index\.ts$/gm) === 80);
  assert.equal(count(out, /Line 1: export const p\d+ =/g), 80);
});

test('a progress bar that redraws itself reaches the model as its last state', async () => {
  const text = 'training started\n' + Array.from({ length: 601 }, (_, i) => `\rEpoch 1: ${Math.floor(i / 6)}%|${'#'.repeat(i / 20).padEnd(30)}| ${i}/600 [00:01<00:00, 311.2it/s]`).join('') + '\nsaved model.pt\n';
  for (const name of ['bash', 'pwsh', 'job_output']) {
    const out = await logged(name, text, 32768);
    assert.ok(out.length < 300, `${name}: ${out.length} characters`);
    assert.match(out, /^training started\n[^]*100%\|#{30}\| 600\/600 [^\n]*\nsaved model\.pt/, name);
  }
});

test('small window: who follows the notes of read gets every line of a big file once, and no part is cut out later', async () => {
  // Above this size the Harness takes the middle out of an old result and leaves the note at its end, which then is not true.
  const { thresholdChars } = standardPreset().plugins.flatMap(p => (p.group ? p.config : [p])).find(p => p.id === 'tool-result-pruner').config;
  const lines = Array.from({ length: 2000 }, (_, i) => `const v${String(i + 1).padStart(4, '0')} = f(${i + 1}); // step`);
  /** One page as the read tool of the Harness writes it: at most 50 KB. */
  const page = from => { let at = from, size = 0; const out = []; while (at <= lines.length && size < 50_000) { const row = `${at}: ${lines[at - 1]}`; out.push(row); size += row.length + 1; at++; }
    return `<path>/w/big.js</path>\n<type>file</type>\n<content>\n${out.join('\n')}\n\n${at > lines.length ? `(End of file - total ${lines.length} lines)` : `(Showing lines ${from}-${at - 1} of ${lines.length}. Use offset=${at} to continue.)`}\n</content>`; };
  for (const window of [16384, 32768]) {
    const seen = [];
    for (let from = 1; from;) {
      const out = await logged('read', page(from), window, { file_path: '/w/big.js', offset: from });
      assert.ok(out.length <= thresholdChars, `${window}: a page of ${out.length} characters`);
      seen.push(...[...out.matchAll(/^(\d+): /gm)].map(m => Number(m[1])));
      from = Number(/Use offset=(\d+) to continue/.exec(out)?.[1] ?? 0);
    }
    assert.deepEqual(seen, lines.map((_, i) => i + 1), `window ${window}`);
  }
});
