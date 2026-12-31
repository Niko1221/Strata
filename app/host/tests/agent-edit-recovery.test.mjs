// What the model has seen of a file (a shorter write must not drop lines it was never shown) and what it may do after an edit that missed.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import fs, { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { apply, nearest } from '../server/agent/plugins/strata-edit-recovery.mjs';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { startScriptedWorker } from './helpers/scripted-worker.mjs';

const rows = (n, word = 'row') => Array.from({ length: n }, (_, i) => `${word} ${i + 1}`).join('\n') + '\n';

/** The plugin with a log written by hand, in the form the Harness writes it. Reads show the file on disk, edits and writes change it. */
function rig(t, text = rows(900)) {
  const dir = mkdtempSync(join(tmpdir(), 'edit-recovery-')), file = join(dir, 'a.txt'), on = {}, log = [], signal = new AbortController().signal;
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(file, text);
  apply({ on: (name, fn) => { on[name] = fn; }, workingDirectory: { get: () => dir } });
  const agent = { session: { id: 's', log, requestHeader: () => ({ tools: [{ name: 'result_range' }] }) } };
  const add = (name, args, result, { meta, isError = false } = {}) => {
    const callId = 'c' + log.length;
    log.push({ seq: log.length, type: 'tool/call', data: { callId, name, arguments: JSON.stringify(args) } });
    log.push({ seq: log.length, type: 'tool/result', data: { ...(meta ? { meta } : {}), message: { id: 'm' + callId, role: 'tool', toolCallId: callId, isError, content: result.map(text => ({ type: 'text', text })) } } });
  };
  const now = (name = file) => { const text = readFileSync(name, 'utf8').replace(/^\ufeff/, '').split(/\r?\n/); if (!text.at(-1)) text.pop(); return text; };
  const shown = (from, to, name = file) => now(name).slice(from - 1, to).map((text, i) => ({ number: from + i, text: text.length > 2000 ? text.slice(0, 2000) + '... (line truncated to 2000 chars)' : text }));
  const page = (from, to, name = file, note = to < now(name).length ? `(Showing lines ${from}-${to} of ${now(name).length}. Use offset=${to + 1} to continue.)` : `(End of file - total ${to} lines)`) => `<path>${name}</path>\n<type>file</type>\n<content>\n${shown(from, to, name).map(l => l.number + ': ' + l.text).join('\n')}\n\n${note}\n</content>`;
  return { dir, file, log, add,
    read: (from, to, { last = to, name = file, args = { offset: from }, secret } = {}) => add('read', { file_path: name, ...args }, [page(from, last, name, last < to ? `(Shortened for this context window. Showing lines ${from}-${last}. Use offset=${last + 1} to continue.)` : undefined).replaceAll(secret ?? '\0', '[saved key removed]')],
      { meta: { path: name, offset: from, lines: shown(from, to, name), totalLines: now(name).length } }),
    /** The diff has up to three unchanged lines around the change, as in the Harness. */
    edited: (oldText, newText) => {
      const lines = () => readFileSync(file, 'utf8').replace(/\n$/, '').split('\n'), before = lines(); writeFileSync(file, readFileSync(file, 'utf8').replace(oldText, () => newText));
      const after = lines(); let a = 0, z = 0;
      while (a < before.length && before[a] === after[a]) a++;
      while (z < Math.min(before.length, after.length) - a && before.at(-1 - z) === after.at(-1 - z)) z++;
      const part = lines => lines.slice(Math.max(0, a - 3), lines.length - Math.max(0, z - 3)).join('\n');
      add('edit', { file_path: file, old_string: oldText, new_string: newText }, [`The file ${file} has been updated successfully.`], { meta: { path: file, diffs: [{ path: file, oldText: part(before), newText: part(after) }] } });
    },
    wrote: content => { writeFileSync(file, content); add('write', { file_path: file, content }, [`<path>${file}</path>\n<type>file</type>\n<content>\nUpdated file\n</content>`], { meta: { operation: 'update', path: file, diffs: [] } }); },
    batch: parts => add('read_batch', { ranges: parts.map(() => ({ file_path: file })) }, [JSON.stringify(parts.map(([from, to, cut], i) => !from ? { range: i + 1, ok: false, text: 'Error: offset 9000 is out of range' } : cut
      ? { range: i + 1, ok: true, text: page(from, to).split('\n\n(Showing')[0], truncated: true, nextOffset: to + 1 } : { range: i + 1, ok: true, text: page(from, to) }))]),
    /** Somebody else changes the file. */
    person: (oldText, newText) => writeFileSync(file, readFileSync(file, 'utf8').replace(oldText, () => newText)),
    /** The window is full: the Harness logs a shortened copy of an old result as a second result of the same call. */
    prune: index => log.push({ seq: log.length, type: 'compaction/prune', data: {} }, { ...log[index], seq: log.length + 1, surfaceOp: { op: 'replace', startSeq: index, endSeq: index }, sourceEventSeqs: [index] }),
    /** An edit that does not find its text: the answer of the plugin goes into the log, as in the Harness. */
    async miss(oldText) {
      const message = `old_string was not found in "${file}"`, args = { file_path: file, old_string: oldText, new_string: 'something else' };
      const content = (await on['tools/post-execute']({ name: 'edit', agent, arguments: args, signal }, { isError: true, error: { message }, content: [{ type: 'text', text: 'Error: ' + message }] }, async () => ({ kind: 'accept' }))).content.map(part => part.text);
      add('edit', args, content, { isError: true });
      return content.join('');
    },
    /** Each question is a new reply of the model, or one more call in the reply before. */
    async ask(name, content = rows(2, 'new'), path = 'a.txt', { same = false } = {}) {
      if (!same) log.push({ seq: log.length, type: 'assistant/message', data: {} });
      const answer = await on['tools/pre-execute']({ name, agent, arguments: { file_path: path, old_string: 'x', new_string: 'y', content }, signal }, () => ({ kind: 'allow' }));
      return answer.kind === 'deny' ? answer.reason : 'allow';
    } };
}

test('the answer to a write of one line without a line end says so; no other answer is changed', async () => {
  const hooks = new Map(); apply({ on: (name, f) => hooks.set(name, f), workingDirectory: { get: () => process.cwd() }, logger: { warn() {} }, get: () => null });
  const after = async (name, args, result = {}, decision = { kind: 'accept' }) => { const was = { content: [{ type: 'text', text: '<path>/w/net.csv</path>\n<type>file</type>\n<content>\nCreated file\n</content>' }], ...result }, got = await hooks.get('tools/post-execute')({ name, arguments: args, signal: new AbortController().signal, agent: { session: { id: 's', log: [] } } }, was, async () => decision); return (got.content ?? was.content).map(c => c.text).join('').split('\n')[3]; };
  assert.equal(await after('write', { file_path: 'net.csv', content: 'P62,37' }), 'Created file (6 characters, no line break)');
  assert.equal(await after('write', { file_path: 'net.csv', content: '\u{1F600}' }), 'Created file (1 character, no line break)');
  assert.equal(await after('write', { file_path: 'net.csv', content: 'x' }, { content: [{ type: 'text', text: 'a\nb\nc\nUpdated file' }] }), 'Updated file (1 character, no line break)');
  for (const content of ['a\n', 'a\r\n', 'a\nb', '', undefined, 7]) assert.equal(await after('write', { file_path: 'a.txt', content }), 'Created file', JSON.stringify(content));
  assert.equal(await after('edit', { file_path: 'a.txt', old_string: 'a', new_string: 'b', content: 'x' }), 'Created file');
  assert.equal(await after('write', { file_path: 'a.txt', content: 'x' }, { isError: true, error: { message: 'denied' } }), 'Created file');
  assert.equal(await after('write', { file_path: 'a.txt', content: 'x' }, {}, { kind: 'accept', value: 1 }), 'Created file', 'a result that another plugin made stays');
});

test('an edit does not make the rest of the file seen', async t => {
  const r = rig(t, rows(1500));
  r.read(1, 1500, { last: 226 });   // shortened for the window: 226 lines were shown
  r.edited('row 3\n', 'new 3\n');
  assert.match(await r.ask('write', rows(700)), /^You have read 226 of the 1500 lines of this file as it is now, and this write would drop 800 that you have not seen in full:\n701\trow 701\n(?:\d+\trow \d+\n){4}\(795 more\)\nNothing was written\./);
  assert.equal(await r.ask('edit'), 'allow');
  assert.equal(await r.ask('write', rows(700)), 'allow', 'the same write a second time is meant so');
});

test('the lines that read_batch showed count, a part that was cut too', async t => {
  const r = rig(t);
  r.batch([[1, 100], [], [101, 180, true]]);   // the range in the middle failed
  assert.match(await r.ask('write'), /^You have read 180 of the 900 lines/);
  r.read(181, 900);
  assert.equal(await r.ask('write'), 'allow', 'now every line was shown');
  const cut = rig(t);
  cut.batch([[1, 90, true], [91, 170, true]]);
  assert.match(await cut.ask('write'), /^You have read 170 of the 900 lines/, 'without a total in the result the file itself is counted');
});

test('who knows the whole file still knows it after an own edit or write and a look at a part', async t => {
  const r = rig(t);
  r.read(1, 900); r.edited('row 3\n', 'new 3\nnew 3b\n'); r.read(50, 60);
  assert.equal(await r.ask('write'), 'allow');
  const own = rig(t);
  own.read(1, 5); own.wrote(rows(200)); own.read(50, 60);
  assert.equal(await own.ask('write'), 'allow');
  own.person('row 200\n', Array.from({ length: 751 }, (_, i) => 'row ' + (200 + i)).join('\n') + '\n');   // something else made the file longer
  own.read(50, 60);
  assert.match(await own.ask('write'), /^You have read 200 of the 950 lines/);
});

test('an edit that adds an empty last line does not make the known file unknown', async t => {
  const r = rig(t);
  r.read(1, 900); r.edited('row 900\n', 'row 900\n\n'); r.read(50, 60);
  assert.equal(await r.ask('write'), 'allow');
});

test('a file that was read in two parts with an edit between them is known', async t => {
  const r = rig(t);
  r.read(1, 500); r.edited('row 3\n', 'row 3\nrow 3b\n'); r.read(501, 901);
  assert.equal(await r.ask('write'), 'allow');
});

test('a line that somebody else changed is not known, however many lines the write has', async t => {
  const refused = /^You have read 199 of the 200 lines of this file as it is now, and this write would drop 1 that you have not seen in full:\n100\tTHE WORK OF THE PERSON\nThis write would bring back lines that are no longer in the file \(1\):\nrow 100\nNothing was written\./;
  for (const learn of [r => r.wrote(rows(200)), r => r.read(1, 200), r => { r.read(1, 200); r.edited('row 3\n', 'new 3\n'); }]) for (const n of [150, 200, 300]) {
    const r = rig(t, rows(200)), change = () => r.person('row 100\n', 'THE WORK OF THE PERSON\n');
    learn(r); change(); r.read(1, 5);
    assert.match(await r.ask('write', rows(n)), refused);
    assert.equal(await r.ask('write', rows(200).replace('row 100\n', 'THE WORK OF THE PERSON\n')), 'allow', 'the line stays');
    assert.equal(await r.ask('write', rows(n)), 'allow', 'sent again');
    r.wrote(rows(200)); change(); r.read(1, 5);
    assert.match(await r.ask('write', rows(n)), refused, 'one yes is for one write');
    r.read(98, 102);
    assert.equal(await r.ask('write', rows(150)), 'allow', 'the line was read');
  }
});

test('a refused write goes through with other words too, but not when it would drop a line that was not named', async t => {
  const long = rig(t, 'x = "' + 'ab'.repeat(1500) + '"\n' + rows(20)), answers = [];
  for (let i = 0; i < 4; i++) { long.read(1, 21); answers.push((await long.ask('write', 'x = load()\n' + rows(20) + 'try ' + i + '\n')).slice(0, 13)); }
  assert.deepEqual(answers, ['You have read', 'allow', 'allow', 'allow'], 'a line that read always cuts');
  const r = rig(t, rows(200));
  r.read(1, 200); r.person('row 100\n', 'PERSON 100\n'); r.read(1, 5);
  assert.match(await r.ask('write', rows(150)), /\n100\tPERSON 100\n/);
  r.person('row 50\n', 'PERSON 50\n'); r.read(1, 5);
  const without100 = rows(200).replace('row 50\n', 'PERSON 50\n'), without50 = rows(200).replace('row 100\n', 'PERSON 100\n');
  assert.equal(await r.ask('write', without100), 'allow');
  assert.match(await r.ask('write', without50), /would drop 1 [^\n]*\n50\tPERSON 50\n/);
  assert.equal(await r.ask('write', without100), 'allow', 'still named');
  assert.equal(await r.ask('write', rows(150)), 'allow');
  // A second change with the same text as the named one is another line, both when it came in and when it went.
  const yml = 'mail:\n  enabled: false\nbackup:\n  enabled: false\nend: 1\n', equal = rig(t, yml), mine = yml.replace('end: 1', 'end: 2');
  equal.read(1, 5); equal.person('mail:\n  enabled: false', 'mail:\n  enabled: true'); equal.read(5, 5);
  assert.match(await equal.ask('write', mine), /would drop 1 [^\n]*\n2\t  enabled: true\n/);
  equal.person('backup:\n  enabled: false', 'backup:\n  enabled: true'); equal.read(5, 5);
  assert.match(await equal.ask('write', mine), /would drop 2 [^\n]*\n2\t  enabled: true\n4\t  enabled: true\n/);
  assert.equal(await equal.ask('write', mine), 'allow', 'now both were named');
  const swapped = rig(t, yml);
  swapped.read(1, 5); swapped.person('mail:\n  enabled: false', 'mail:\n  enabled: true'); await swapped.ask('write', mine);
  swapped.person(yml.replace('false', 'true'), yml.replace('backup:\n  enabled: false', 'backup:\n  enabled: true'));
  assert.match(await swapped.ask('write', mine), /would drop 1 [^\n]*\n4\t  enabled: true\n/, 'the first switch was taken back, the second is new');
  const twice = rig(t, 'a\nx = 1\nb\nx = 1\nc\n');
  twice.read(1, 5); twice.person('a\nx = 1\n', 'a\n'); twice.read(1, 1);
  assert.match(await twice.ask('write', 'a\nx = 1\nb\nx = 1\n'), /\(1\):\nx = 1\n/);
  twice.person('b\nx = 1\n', 'b\n');
  assert.match(await twice.ask('write', 'a\nx = 1\nb\nx = 1\n'), /\(2\):\nx = 1\nx = 1\n/);
});

test('the same write twice in one reply: the second is refused too, the model has not read the refusal yet', async t => {
  const r = rig(t);
  r.read(1, 5);
  assert.match(await r.ask('write'), /^You have read 5 of the 900 lines/);
  assert.match(await r.ask('write', undefined, undefined, { same: true }), /^You have read 5 of the 900 lines/);
  assert.equal(await r.ask('write'), 'allow');
});

test('what a person took back or took out does not return without a word', async t => {
  const back = rig(t, rows(200));
  back.read(1, 200); back.edited('row 100\n', 'LIMIT = 5\n'); back.person('LIMIT = 5\n', 'row 100\n'); back.read(1, 5);
  assert.match(await back.ask('write', rows(200).replace('row 100\n', 'LIMIT = 5\n')), /\n100\trow 100\nThis write would bring back [^\n]*\(1\):\nLIMIT = 5\nNothing was written/);
  // Blocks that are alike: only old_string says in which one the edit was. The look at the first block must not hide that the last one was taken back.
  const block = (name, on) => `${name}:\n  image: app\n  restart: always\n  retries: 3\n  enabled: ${on}\n  timeout: 30\n  log: json\n  cpu: 1\n`, yml = on => ['web', 'mail', 'cron'].map(name => block(name, false)).join('') + block('backup', on);
  for (const [oldText, newText] of [[block('backup', false), block('backup', true)], [block('cron', false) + block('backup', false), block('cron', false) + block('backup', true)]]) {
    const twin = rig(t, yml(false));
    twin.read(1, 32); twin.edited(oldText, newText); twin.read(1, 8);
    assert.equal(await twin.ask('write', 'end\n'), 'allow', 'every line is known');
    twin.person(block('backup', true), block('backup', false)); twin.read(1, 3);
    assert.match(await twin.ask('write', yml(true)), /\n29\t  enabled: false\nThis write would bring back [^\n]*\(1\):\n  enabled: true\n/);
  }
  const gone = rig(t, rows(200));
  gone.read(1, 200); gone.person('row 50\nrow 51\n', ''); gone.read(1, 5);
  assert.match(await gone.ask('write', rows(200) + 'end\n'), /^This write would bring back lines that are no longer in the file \(2\):\nrow 50\nrow 51\nNothing was written/);
  assert.equal(await gone.ask('write', rows(200) + 'end\n'), 'allow', 'sent again');
  gone.read(45, 55);
  assert.equal(await gone.ask('write', rows(200)), 'allow', 'the place was read');
  gone.read(1, 198); gone.person('row 199\nrow 200\n', ''); gone.read(1, 196);
  assert.equal(await gone.ask('write', rows(200)), 'allow', 'the whole file was read');
  const own = rig(t, rows(200));
  own.read(1, 200); own.edited('row 50\nrow 51\n', '');
  assert.equal(await own.ask('write', rows(200)), 'allow', 'its own deletion');
});

test('a setting that a person switches to the text of another line is noticed after an edit and another look', async t => {
  const yml = 'mail:\n  enabled: true\nbackup:\n  enabled: false\n' + rows(60);
  for (const [from, to] of [[1, 64], [1, 5], [2, 3]]) {
    const r = rig(t, yml);
    r.read(1, 64); r.edited('row 3\n', 'new 3\nnew 3b\n'); r.read(from, to);
    r.person('backup:\n  enabled: false', 'backup:\n  enabled: true'); r.read(40, 45);
    assert.match(await r.ask('write', yml), /\n4\t  enabled: true\n/, 'after ' + from + ' to ' + to);
  }
});

test('an own edit moves the lines behind it, also at several places and where only a part of the file was shown', async t => {
  const code = Array.from({ length: 40 }, (_, i) => 'if (a' + i + ') {\n  run(' + i + ');\n}\n').join('');
  const r = rig(t, code);
  r.read(1, 60); r.edited('  run(3);\n', '  run(3);\n  more();\n}\nif (b) {\n'); r.edited('if (a5) {\n  run(5);\n}\n', ''); r.read(61, 120);
  assert.equal(await r.ask('write'), 'allow', 'every line is known, each as often as it stands there');
  const part = rig(t, code);
  part.read(1, 30); part.edited('  run(30);\n', '  run(30);\n  more();\n'); part.read(100, 121);
  assert.match(await part.ask('write'), /^You have read 53 of the 121 lines [^\n]*\n31\tif \(a10\) \{\n/, '30 and 22 lines shown, and its own new one');
  for (const [from, to] of [['  run(30);\n', '  walk(30);\n'], ['  run(30);\n}\nif (a31) {\n  run(31);\n}\nif (a32) {\n  run(32);\n}\n', '']]) {
    const other = rig(t, code);
    other.read(1, 29); other.edited(from, to);
    assert.match(await other.ask('write'), /^You have read 29 of /, 'the "}" of other blocks are not the place');
  }
  const far = rig(t);
  far.read(1, 5); far.edited('row 400\n', 'new 400\n');
  assert.match(await far.ask('write'), /^You have read 5 of the 900 lines/);
  // The Harness reports one edit of several places in one result.
  const block = 'a\nb\nc\nold\nd\ne\nf\n', all = rig(t, block + rows(20) + block + rows(20, 'end')), place = { path: all.file, oldText: block.trimEnd(), newText: block.trimEnd().replace('old', 'new a\nnew b') };
  all.read(1, 54); writeFileSync(all.file, readFileSync(all.file, 'utf8').replaceAll('old\n', 'new a\nnew b\n'));
  all.add('edit', { file_path: all.file, old_string: 'old\n', new_string: 'new a\nnew b\n', replace_all: true }, ['done'], { meta: { path: all.file, diffs: [place, place] } });
  all.read(9, 12); all.read(30, 40);
  assert.equal(await all.ask('write'), 'allow');
  all.person('end 9\n', 'end 10\n');
  assert.match(await all.ask('write'), /^You have read 55 of the 56 lines [^\n]*\n46\tend 10\n/, 'no line was counted twice');
});

test('an own edit is found in the view also when the view does not hold all of its old text', async t => {
  // Two like places, one edit over both of them and over a line that was never shown. Behind it the lines move.
  const block = 'a\nb\nc\nold\nd\ne\nf\n', r = rig(t, block + 'gap\n' + block + rows(20)), fresh = block.replace('old', 'new a\nnew b'), hunk = { path: r.file, oldText: block.trimEnd(), newText: fresh.trimEnd() };
  r.read(1, 7); r.read(9, 35); writeFileSync(r.file, fresh + 'gap\n' + fresh + rows(20));
  r.add('edit', { file_path: r.file, old_string: block + 'gap\n' + block, new_string: fresh + 'gap\n' + fresh }, ['done'], { meta: { path: r.file, diffs: [hunk, hunk] } });
  r.read(20, 22);
  assert.equal(await r.ask('write', 'gap\n'), 'allow', 'every other line is known');
  assert.match(await r.ask('write'), /^You have read 36 of the 37 lines [^\n]*\n9\tgap\n/);
  // An edit that the view holds, then one that it holds only in part: what was never shown is no contradiction.
  const part = rig(t, rows(20));
  part.read(1, 2); part.read(12, 13); part.edited('row 2\n', 'new 2\n'); part.edited('row 11\nrow 12\n', 'row 11\nnew 12\n');
  assert.match(await part.ask('write', 'end\n'), /^You have read 4 of the 20 lines [^\n]* would drop 16 /);
  // The end of a line that read cut: the new line is not known either.
  const cut = rig(t, 'word '.repeat(600) + 'end\nb\nc\n');
  cut.read(1, 3); cut.edited('end\nb', 'END\nb');
  assert.match(await cut.ask('write', 'b\n'), /^You have read 2 of the 3 lines /);
  // Somebody else changed one of two equal lines, so the other one is the only one on disk, but not in the view.
  const two = rig(t, 'a\nx = 1\nb\nx = 1\nc\n');
  two.read(1, 5); two.person('a\nx = 1\n', 'a\nx = 9\n'); two.edited('x = 1', 'x = 2');
  assert.match(await two.ask('write', 'a\nx = 1\nb\nx = 2\nc\n'), /would drop 1 [^\n]*\n2\tx = 9\nThis write would bring back [^\n]*\(1\):\nx = 1\n/);
  // Line ends of Windows in the words of the edit.
  const crlf = rig(t, 'a\r\nb\r\nc\r\n');
  crlf.read(1, 3); crlf.edited('a\r\nb\r\n', 'a\r\nnew 1\r\nnew 2\r\n');
  assert.equal(await crlf.ask('write', 'c\n'), 'allow');
  assert.equal(await crlf.ask('write', 'a\nnew 1\n'), 'allow');
});

test('the line with a hidden key was not seen: a write that leaves it out is refused', async t => {
  const secret = 'glpat-1234567890abcdef', r = rig(t, 'PORT=1\nTOKEN=' + secret + '\nHOST=a\n');
  r.read(1, 3, { secret });
  assert.match(await r.ask('write', 'PORT=2\nHOST=a\n'), /^You have read 2 of the 3 lines [^\n]*\n2\tTOKEN=/);
});

test('line ends and the byte order mark are no difference; a file that is gone has nothing to lose, one that cannot be compared is asked about', async t => {
  for (const file of ['\ufeffa = 1\r\nb = 2\r\n', 'a = 1\nb = 2\r']) {
    const r = rig(t, file);
    for (const n of [1, 2]) r.add('read', { file_path: r.file }, ['<path>' + r.file + '</path>\n<type>file</type>\n<content>\n' + n + ': ' + ['a = 1', 'b = 2'][n - 1] + '\n\n(Showing lines)\n</content>'], { meta: { path: r.file } });
    assert.equal(await r.ask('write', 'c = 3\n'), 'allow');
  }
  const r = rig(t);
  r.read(1, 5); rmSync(r.file);
  assert.equal(await r.ask('write'), 'allow');
  mkdirSync(r.file);
  assert.match(await r.ask('write'), /^This file could not be compared with what you have read\.\nNothing was written/);
  assert.equal(await r.ask('write'), 'allow');
});

test('after an edit that missed, a file that was deleted can be written again', async t => {
  const r = rig(t);
  await r.miss('nothing like it');
  assert.match(await r.ask('write'), /^A previous edit could not find its original text\. Use Read on this file now\./);
  rmSync(r.file); assert.equal(await r.ask('write'), 'allow', 'read could only say: not found');
  writeFileSync(r.file, 'somebody made it again\n'); assert.match(await r.ask('write'), /^A previous edit/);
});

test('a line that read cut is not known, nor after an edit of one word in it', async t => {
  const long = '{"a":1,' + '"word":"x",'.repeat(400) + '"z":2}';
  for (const look of [r => r.read(1, 2), r => r.batch([[1, 1], [2, 2]])]) {
    const r = rig(t, long + '\nend\n');
    look(r);
    assert.match(await r.ask('write', '{}\nend\n'), /^You have read 1 of the 2 lines [^\n]*\n1\t\(a line of 4413 characters\)\n/);
    r.edited('{"a":1,', '{"a":2,');
    assert.match(await r.ask('write', '{"a":2}\nend\n'), /^You have read 1 of the 2 lines/);
    r.wrote(long + '\nend\n');
    assert.equal(await r.ask('write', '{}\n'), 'allow', 'an own line is known, long or not');
  }
  const more = rig(t, long + '\n' + rows(10));
  more.read(1, 11); more.edited('{"a":1,', '{"a":2,');
  assert.match(await more.ask('write', rows(10)), /^You have read 10 of the 11 lines [^\n]*\n1\t\(a line of 4413 characters\)\n/);
});

test('equal lines are counted, an empty line is no loss, and a write replaces what was known', async t => {
  const same = rig(t, 'x\n'.repeat(900));
  same.read(1, 5); same.read(1, 5);
  assert.match(await same.ask('write', 'x\n'), /^You have read 5 of the 900 lines .* would drop 895 /, 'the same five lines twice');
  const moved = rig(t, 'a\nb\n}\n}\nc\n');
  moved.read(1, 3); moved.edited('a\n', ''); moved.read(3, 4);
  assert.equal(await moved.ask('write', 'b\n'), 'allow', 'line 3 is another line after the edit');
  const own = rig(t, rows(200));
  own.read(1, 200); own.wrote(rows(100, 'new')); own.person('new 9\n', 'new 9\n\n');
  assert.equal(await own.ask('write'), 'allow');
  assert.equal(await own.ask('write', '\n\n\n' + rows(2, 'new')), 'allow');
  own.wrote(rows(100, 'new') + '\n\n'); own.person('new 100\n\n', 'new 100\n');
  assert.equal(await own.ask('write', '\n\n' + rows(2, 'new')), 'allow', 'an empty line that somebody took out');
  own.person('new 9\n', 'new 9\nrow 7\n');
  assert.match(await own.ask('write'), /\n10\trow 7\n/, 'an old line that somebody put back');
});

test('a whole log that the model sees as a preview is not read', async t => {
  const r = rig(t), name = join(r.dir, 'run.log'), text = Array.from({ length: 400 }, (_, i) => `ok ${i + 1} - the test number ${i + 1} went well`).join('\n') + '\n';
  writeFileSync(name, text);
  r.read(1, 400, { name, args: {} });
  assert.match(await r.ask('write', 'short\n', name), /^You have read 0 of the 400 lines/);
});

test('two files in turn: each write goes through when it is sent again', async t => {
  const r = rig(t), other = join(r.dir, 'b.txt'); writeFileSync(other, rows(900));
  r.read(1, 5); r.read(1, 5, { name: other });
  const round = async () => [await r.ask('write'), await r.ask('write', rows(2, 'other'), other)].map(a => a.slice(0, 13));
  assert.deepEqual(await round(), ['You have read', 'You have read']);
  assert.deepEqual(await round(), ['allow', 'allow']);
});

test('the shortened copy of an old read is no new read', async t => {
  const r = rig(t);
  r.read(1, 900); await r.miss('nothing like it'); r.prune(1);
  assert.match(await r.ask('edit'), /^A previous edit could not find its original text/);
  const own = rig(t, rows(1500));
  own.read(1, 500); own.wrote(rows(200)); own.prune(1);
  assert.equal(await own.ask('write', rows(190)), 'allow');
  const grown = rig(t);
  grown.read(1, 900); grown.person('row 900\n', 'row 900\n' + rows(600, 'more')); grown.read(1, 5); grown.prune(1);
  assert.match(await grown.ask('write'), /^You have read 900 of the 1500 lines [^\n]*\n901\tmore 1\n/);
});

test('after a miss: the shown lines allow an edit, a good edit counts as a read', async t => {
  const r = rig(t, 'start();\nlet a = 1;\nend();\n');
  r.read(1, 3);
  assert.match(await r.miss('let  a = 1;'), /closest current lines[^\n]*\n2\tlet a = 1;/);
  assert.equal(await r.ask('edit'), 'allow');
  assert.match(await r.ask('write', rows(3)), /^A previous edit could not find its original text/);
  r.edited('let a = 1;', 'let a = 2;');
  assert.equal(await r.ask('write', rows(3)), 'allow');
  assert.match(await r.miss('nothing like it'), /Use Read on this file now/);
  assert.match(await r.ask('edit'), /^A previous edit could not find its original text/, 'no line was shown this time');
  r.batch([[1, 3], [1, 3]]);
  assert.equal(await r.ask('edit'), 'allow');
});

test('an edit of a line with a hidden key: the answer does not ask to copy the mark, and the other lines can be edited at once', async t => {
  const r = rig(t, 'TOKEN=glpat-1234567890abcdef\nPORT=1\n'), old = 'TOKEN=[saved key removed]\nPORT=1';
  r.read(1, 2, 2);
  const answer = await r.miss(old);
  assert.match(answer, /"\[saved key removed\]" in old_string stands for a saved secret.*Use edit on the other lines/); assert.doesNotMatch(answer, /Copy old_string|glpat/);
  assert.equal(await r.ask('edit'), 'allow');
  // Done already: that is said first, and the lines are not offered for copying, for they hold the key.
  assert.equal(nearest(r.file, 'TOKEN=[saved key removed]\nPORT=1\nHOST=old', 'TOKEN=glpat-1234567890abcdef\nPORT=1'), 'new_string is already in the file, at line 1. If that is the place you meant, verify it instead of editing again.');
  // A file that an earlier version damaged holds the mark itself: its lines can be copied.
  assert.match(nearest(rig(t, 'TOKEN=[saved key removed]\nPORT=2\n').file, old, 'x'), /1\tTOKEN=\[saved key removed\]\n2\tPORT=2\nCopy old_string exactly/);
});

test('the lines shown after a miss can be copied: no byte order mark, and a cut line says so', t => {
  const { file } = rig(t, '\ufeffWrite-Output "a"\r\n' + 'word '.repeat(200) + '\r\n');
  assert.equal(nearest(file, 'Write-Output  "a"', 'x').split('\n')[1], '1\tWrite-Output "a"');
  assert.match(nearest(file, 'word  '.repeat(200), 'x').split('\n')[1], /^2\t(?:word ){80} \[cut here, the line goes on\]$/);
});

test('after a miss "already in the file" is said only when the old lines are gone, and it names the line', t => {
  const { file } = rig(t, 'function a() {\n  return 1;\n}\nfunction b() {\n  return 2;\n}\n');
  for (const text of ['}', '  return 1;']) assert.match(nearest(file, 'function b()  {\n  return 3;\n}', text), /^The closest current lines[^\n]*\n4\tfunction b\(\) \{\n5\t  return 2;\n6\t\}\n/);
  assert.equal(nearest(file, 'return 3;', '}'), '');
  assert.match(nearest(file, 'function b()  {\n  return 3;\n  // was\n}', '  return 1;'), /^The closest current lines[^\n]*\n3\t\}\n4\tfunction b\(\) \{\n/, 'its first line is left');
  assert.match(nearest(file, 'function c() {\n  return 9;\n}', 'function b() {\n  return 2;\n}'), /^new_string is already in the file, at line 4\. If that is the place you meant, verify it/);
  const done = 'new_string is already in the file, at line 5. If that is the place you meant, verify it instead of editing again.';
  assert.equal(nearest(file, '  return 3;', '  return 2;'), done);
  assert.equal(nearest(file, '  return 3;\r\n}', '  return 2;\r\n}'), done, 'line ends of Windows');
  // Made already: a "}" stands elsewhere, but the lines of another block are no place to copy from.
  const made = rig(t, 'import a from "a";\n\nif (x) {\n  run();\n}\n\ny && stop();\n').file;
  assert.equal(nearest(made, 'if (y) {\n  stop();\n}\n', 'y && stop();\n'), done.replace('line 5', 'line 7'));
  // The new text stands in b(), but most old lines stand in a() too, and the edit missed there by one letter: both places are named, whichever comes first.
  const [a, b] = ['a(user) {\n  if (!user) {\n    return user.fallback;\n  }\n}\n', 'b(user) {\n  if (!user) {\n    return null;\n  }\n}\n'].map(text => 'function ' + text), want = b.split('\n').slice(1, 4).join('\n');
  for (const [code, said, first] of [[a + b, 7, 2], [b + a, 2, 7]]) assert.match(nearest(rig(t, code).file, '  if (!user) {\n    return user.fallbacks;\n  }', want),
    new RegExp(`^new_string is already in the file, at line ${said}\\. [^\\n]*\\nThe closest current lines[^\\n]*\\n${first}\\t  if \\(!user\\) \\{\\n${first + 1}\\t    return user\\.fallback;\\n`));
  assert.equal(nearest(rig(t, b + b).file, '  if (!user) {\n    return user.fallbacks;\n  }', want), done.replace('line 5', 'line 2'), 'made at both places');
  const env = rig(t, 'A=1\nTOKEN=glpat-1234567890abcdef\nPORT=1\nA=1\nTOKEN=glpat-1234567890abcdeg\nPORT=1\nHOST=new\n').file;
  assert.equal(nearest(env, 'A=1\nTOKEN=[saved key removed]\nPORT=1', 'PORT=1\nHOST=new'), done.replace('line 5', 'line 6'), 'lines with a hidden key are not offered for copying');
  // Made already in the block that old_string names: the block that is like it is not shown.
  assert.equal(nearest(rig(t, a + b).file, 'function b(user) {\n  if (!user) {\n    return undefined;\n  }\n}\n', b), done.replace('line 5', 'line 6'));
  // Not made: the short old line is still there, only the spaces differ.
  assert.match(nearest(rig(t, 'x = 1\ny = 1000000\n').file, 'x  = 1', ' = 1000000'), /^The closest current lines[^\n]*\n1\tx = 1\n/);
});

test('a long chat: each file name is looked up on disk once for a write', async t => {
  const r = rig(t), native = fs.realpathSync.native; let looks = 0;
  for (let i = 0; i < 400; i++) r.read(1, 1);
  t.after(() => { fs.realpathSync.native = native; });
  fs.realpathSync.native = (...a) => { looks++; return native(...a); };
  assert.match(await r.ask('write'), /^You have read 1 of the 900 lines/);
  assert.ok(looks <= 3, looks + ' looks');
});

test('the real Harness keeps the unread lines, and a missed first line can be copied', { skip: !process.env.STRATA_HARNESS_DIR, timeout: 100_000 }, async t => {
  const worker = await startScriptedWorker({ chunkDelayMs: 2, echoChars: 2000 }), dir = mkdtempSync(join(tmpdir(), 'edit-live-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const bridge = createAgentBridge({ dataDir: dir, localInstances: () => [{ id: 'i', label: 'S', baseUrl: worker.url, modelId: 'scripted-model', context: 32768 }], connections: () => [], env: process.env, startTimeoutMs: 90_000 });
  t.after(async () => { await bridge.close(); await worker.close(); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
  const call = async (tool, args) => { const frames = []; await bridge.runTurn({ chatId: 'a', message: `SCRIPT:call ${tool} ${JSON.stringify(args)}`, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f) }); return frames.filter(f => f.type === 'delta').map(f => f.text).join(''); };
  const text = name => readFileSync(join(ws, name), 'utf8');
  writeFileSync(join(ws, 'a.txt'), rows(900)); writeFileSync(join(ws, 'b.txt'), rows(900)); writeFileSync(join(ws, 'c.ps1'), '\ufeffWrite-Output "a"\r\n$x = 1\r\n');
  const short = { content: rows(2, 'new') };
  assert.match(await call('write', { file_path: 'net.csv', content: 'P62,37' }), /Created file \(6 characters, no line break\)/); assert.equal(text('net.csv'), 'P62,37');
  await call('read', { file_path: 'a.txt', offset: 1, limit: 5 });
  assert.match(await call('edit', { file_path: 'a.txt', old_string: 'row 3\n', new_string: 'new 3\n' }), /updated successfully/);
  assert.match(await call('write', { file_path: 'a.txt', ...short }), /You have read 5 of the 900 lines/);
  assert.equal(text('a.txt'), rows(900).replace('row 3\n', 'new 3\n'));
  await call('read_batch', { ranges: [{ file_path: 'b.txt', limit: 5 }, { file_path: 'b.txt', offset: 6, limit: 5 }] });
  assert.match(await call('write', { file_path: 'b.txt', ...short }), /You have read 10 of the 900 lines/);
  assert.equal(text('b.txt'), rows(900));
  await call('write', { file_path: 'b.txt', ...short });
  assert.equal(text('b.txt'), short.content, 'sent again, it is meant so');
  writeFileSync(join(ws, 'b.txt'), short.content.replace('new 1', 'THE WORK OF THE PERSON'));
  assert.match(await call('write', { file_path: 'b.txt', ...short }), /You have read 1 of the 2 lines [^\n]*1 THE WORK OF THE PERSON/);
  assert.match(await call('write', { file_path: 'b.txt', ...short }), /re-read the file/);
  await call('read', { file_path: 'b.txt', offset: 2, limit: 1 });
  assert.match(text('b.txt'), /^THE WORK OF THE PERSON\n/);
  await call('write', { file_path: 'b.txt', ...short });
  assert.equal(text('b.txt'), short.content, 'the line was named, and only the read was missing');
  const long = JSON.stringify(rows(900)) + '\n'; writeFileSync(join(ws, 'd.json'), long);
  await call('read', { file_path: 'd.json' });
  assert.match(await call('write', { file_path: 'd.json', content: '[]\n' }), /You have read 0 of the 1 lines/);
  assert.equal(text('d.json'), long);
  // Like blocks: the log holds old_string, and only that says in which block the edit was that a person takes back.
  const yml = on => ['web', 'mail', 'cron', 'backup'].map(name => `${name}:\n  image: app\n  restart: always\n  retries: 3\n  enabled: ${name === 'backup' && on}\n  log: json\n  cpu: 1\n  mem: 1\n`).join(''), last = on => yml(on).slice(yml(on).indexOf('backup:'));
  writeFileSync(join(ws, 'e.yml'), yml(false));
  await call('read', { file_path: 'e.yml' });
  assert.match(await call('edit', { file_path: 'e.yml', old_string: last(false), new_string: last(true) }), /updated successfully/);
  await call('read', { file_path: 'e.yml', limit: 8 });
  writeFileSync(join(ws, 'e.yml'), yml(false));
  assert.match(await call('write', { file_path: 'e.yml', content: yml(true) }), /You have read 31 of the 32 lines/);
  assert.equal(text('e.yml'), yml(false));
  await call('read', { file_path: 'c.ps1' });
  assert.match(await call('edit', { file_path: 'c.ps1', old_string: 'Write-Output  "a"', new_string: 'changed()' }), /1 Write-Output "a"/);
  await call('edit', { file_path: 'c.ps1', old_string: 'Write-Output "a"', new_string: 'Write-Output "b"' });
  assert.equal(text('c.ps1'), '\ufeffWrite-Output "b"\r\n$x = 1\r\n');
  await call('write', { file_path: 'c.ps1', content: '$x = 2\r\n' });
  assert.match(text('c.ps1'), /^\ufeff?\$x = 2\r\n$/, 'a good edit after the miss counts as a read');
});
