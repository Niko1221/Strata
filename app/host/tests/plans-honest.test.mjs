// Lists and plans tell the truth: which numbers are points, a refused search, a plans file that is locked or damaged, and the goal bar after a restart.
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import test from 'node:test';
import assert from 'node:assert/strict';

// While `locked` is true another program holds plans.json: nothing can be moved over it, and with 'read' nothing can read it.
let locked = false, late = 0, jump = 0, tries = [], still = false;
const { renameSync, readFileSync } = fs, isPlans = p => /[\\/]plans\.json$/.test(String(p));
const eperm = what => Object.assign(new Error(`EPERM: operation not permitted, ${what} 'plans.json'`), { code: 'EPERM' });
fs.renameSync = (from, to) => { if (locked && isPlans(to)) { late += jump; if (still) tries[tries.length - 1]++; else { still = true; tries.push(1); setImmediate(() => { still = false; }); } throw eperm('rename'); } return renameSync(from, to); };
fs.readFileSync = (file, ...more) => { if (locked === 'read' && isPlans(file)) { late += 4000; throw eperm('open'); } return readFileSync(file, ...more); };
const { now } = Date; Date.now = () => now() + late;   // each refused read counts as 4 seconds of waiting, each refused save as `jump`; `tries`: how many refused saves came one after the other while the host did nothing else
syncBuiltinESMExports();
test.afterEach(() => { locked = false; late = 0; jump = 0; tries = []; });
const { takeFileNotices } = await import('../server/atomic-file.mjs');
const { PlanStore, editedSteps, parsePoints, stepObjective } = await import('../server/agent/plan.mjs');
const { plainTurnFailure } = await import('../server/agent/agent-bridge.mjs');
const { rig, finish, worker, words, until, folder, skip } = await import('./helpers/plans-rig.mjs');

const steps = text => parsePoints(text)?.steps.map(s => s.text);

test('a number that is indented deeper than the first one is no point of its own', () => {
  const inner = '   1. src\n   2. tests\n';
  assert.deepEqual(steps(`Set up.\n1. Create the folders\n${inner}2. Write the parser\n3. Write the printer`), ['Create the folders 1. src 2. tests', 'Write the parser', 'Write the printer']);
  assert.deepEqual(steps(`1. Write the parser\n2. Write the printer\n${inner}3. Write the readme`), ['Write the parser', 'Write the printer 1. src 2. tests', 'Write the readme']);
  assert.equal(steps(`1. Create the folders\n${inner}`), undefined, 'one point is no list');
  // The first line lost its blanks when the text was trimmed: the others are still points.
  assert.deepEqual(steps('1. one\n   2. two\n      1. inner\n      2. inner\n   3. three'), ['one', 'two 1. inner 2. inner', 'three']);
  assert.deepEqual(steps('Do it: 1. one 2. two\n   3. three'), ['one', 'two', 'three']);
  assert.deepEqual(steps('1. one\n\t1. inner\n\t2. inner\n2. two'), ['one 1. inner 2. inner', 'two']);
  assert.deepEqual(steps('1. one\n\u00a0\u00a0\u00a01. inner\n2. two'), ['one 1. inner', 'two'], 'blanks of a web page');
});

test('the same when words or signs stand before the first number, and the signs are no part of a step', () => {
  const inner = '   1. src\n   2. tests\n', want = ['Create the folders 1. src 2. tests', 'Write the parser', 'Write the printer'];
  for (const sign of ['### ', '- ', '* ', 'Step ', '- **']) assert.deepEqual(steps(`${sign}1. Create the folders\n  ${inner.replace('\n', '\n  ')}${sign}2. Write the parser\n${sign}3. Write the printer`), want, sign);
  assert.deepEqual(steps(`Do it: 1. Create the folders\n${inner}2. Write the parser\n3. Write the printer`), want);
  assert.deepEqual(steps(`**1. Create the folders**\n${inner}**2. Write the parser**\n**3.** Write the printer`), want);
  assert.equal(parsePoints('Aim\n\n### 1. one\n### 2. two').title, 'Aim');
  // A number that is a word of the sentence before the list, and a sign word that nobody knows: the list, or the whole text as one goal, never a mixture.
  assert.deepEqual(steps('Fix chapter 1. Then:\n   1. one\n   2. two'), ['one', 'two']);
  assert.equal(steps(`Schritt 1. Ordner anlegen\n${inner}Schritt 2. Zerlegen\nSchritt 3. Drucken`), undefined);
});

test('numbered headings with a plain list below one, a block of code and a quote: the inner numbers are no points', () => {
  const inner = '1. src\n2. tests\n', want = ['Create the folders 1. src 2. tests', 'Write the parser', 'Write the printer'];
  for (const sign of ['# ', '### ']) assert.deepEqual(steps(`${sign}1. Create the folders\n${inner}\n${sign}2. Write the parser\n${sign}3. Write the printer`), want, sign);
  assert.deepEqual(steps(`### 1. Setup\n### 2. Checks\n${inner}`), ['Setup', 'Checks 1. src 2. tests']);
  assert.deepEqual(steps(`## 1. Setup\n${inner}3. docs`), ['src', 'tests', 'docs'], 'one heading above a list');
  const last = parsePoints('### 1. one\n### 2. two\n\nNEVER use a semicolon.'); assert.equal(last.steps[1].text, 'two', 'plain words are for the whole goal, as below other points');
  for (const fence of ['```', '~~~~']) {
    assert.deepEqual(steps(`1. Write the list\n${fence}text\n${inner}${fence}\n2. Test it`).map(s => s.slice(0, 14)), ['Write the list', 'Test it'], fence);
    assert.equal(steps(`Save this as a file:\n${fence}\n${inner}${fence}`), undefined, 'the text of a file is no list of steps');
  }
  assert.equal(steps('```npm test``` comes first\n1. one\n2. two\n```npm test``` comes last').length, 2, 'code inside a line is no block');
  assert.deepEqual(steps('> 1. one\n>    1. src\n>    2. tests\n> 2. two\n> 3. three').slice(1), ['two', 'three']);
});

test('a block of code that opens behind words hides no point after it', () => {
  const F = '```';
  assert.deepEqual(steps(`1. Read the log\n2. Mend this: ${F}\nx = 1\n${F}\n3. Write the parser\n4. Write a test: ${F}py\n1. y\n2. z\n${F}\n5. Run it`).map(s => s.split(' ')[0]), ['Read', 'Mend', 'Write', 'Write', 'Run']);
  assert.deepEqual(steps(`1. Read the log\n2. Mend \`foo()\`: ${F}\nx = 1\n${F}\n3. Write the parser\n${F}\ny = 2\n${F}\n4. Run it`).length, 4, 'code inside the line stands before it');
  assert.equal(steps(`1. ${F}bash\n   npm ci\n   ${F}\n2. ${F}bash\n   npm test\n   ${F}\n3. Write the notes\n4. Tidy up`).length, 4);
  assert.deepEqual(steps(`Fix this error: ${F}\nTypeError: x\n${F}\n1. find the cause\n2. mend it\n3. run the tests\n\nThe config is:\n${F}\na = 1\n${F}`), ['find the cause', 'mend it', 'run the tests']);
  assert.deepEqual(steps(`1. Write this file\n> ${F}\n> 1. a\n> 2. b\n> ${F}\n2. Test it`)[1], 'Test it', 'a block inside a quote');
  assert.equal(steps(`1. Write a.md:\n${F}\`\n${F}\n1. x\n${F}\n2. y\n${F}\`\n2. Test it`)?.at(-1), 'Test it', 'a longer fence holds shorter ones'); assert.equal(steps(`1. Write a.md: ${F}\`\n${F}\n1. x\n2. y\n${F}\`\n2. Test it`)?.at(-1), 'Test it');
  assert.deepEqual(steps(`1. Write a.py: ${F}\n2. Test it\n3. Run it`).length, 3, 'a block that is never closed is text');
});

test('``` or ~~~ in the words of a point, or code that ends behind words, takes no later point away', () => {
  const F = '```', first = (text, n = 1) => steps(text)?.map(s => s.split(' ').slice(0, n).join(' ')), later = `3. Write the parser\n4. Check with:\n${F}\nnpm test\n${F}\n5. Commit`, want = ['Read', 'Mend', 'Write', 'Check', 'Commit'];
  for (const two of [`2. Mend this: ${F}x = 1\ny = 2${F}`, `2. Mend the text about ${F} in the readme`, `2. Mend it:\n${F}\nx = 1\n${F} so it works`, '2. Mend the price ~~~ 5 euro']) assert.deepEqual(first(`1. Read the log\n${two}\n${later}`), want, two);
  assert.deepEqual(first(`1. Mend the text about ${F}\n2. Check with: ${F}\nnpm test\n${F}\n3. Commit`), ['Mend', 'Check', 'Commit'], 'the sign in point 1');
  assert.deepEqual(first(`1. Read it\n2. Mend the text about ${F}\n3. Write b\n4. Check with:\n${F}\nnpm test\n${F}`), ['Read', 'Mend', 'Write', 'Check'], 'nothing comes after the block');
  assert.deepEqual(first(`Mind the ${F} signs.\n1. Read it\n2. Check with\n${F}\nnpm test\n${F}\n3. Commit`), ['Read', 'Check', 'Commit'], 'the sign before the list');
  assert.deepEqual(first(`1. Run ${F}npm test${F}\n2. Fix it\n3. Check with\n${F}\nnpm test\n${F}\n4. Commit`), ['Run', 'Fix', 'Check', 'Commit'], 'code inside one line');
  // Its own points stay hidden, wherever the block begins and ends.
  assert.deepEqual(first(`1. Write a.md: ${F}\n1. a\ntype ${F}js\n2. b\n${F}\n2. Test it\n3. Commit`), ['Write', 'Test', 'Commit'], 'a line that opens code ends none');
  assert.deepEqual(first(`1. Write a.md:\n${F}md\n1. a\n${F}js\n2. b\n${F}\n2. Test it\n3. Commit`), ['Write', 'Test', 'Commit'], 'the same at the start of a line');
  for (const q of ['', '> ']) assert.deepEqual(first(`1. Write a.md:\n${q}${F}\n${q}1. a\n${q}end it with ${F}\n${q}2. b\n${q}${F}\n2. Test it\n3. Commit`), ['Write', 'Test', 'Commit'], 'code that begins on its own line ends there too');
  assert.deepEqual(first(`1. Write a.md:\n~~~\n${F}\n1. a\n2. b\n${F}\n1. c\n2. d\n~~~\n2. Test it\n3. Commit`), ['Write', 'Test', 'Commit'], 'the other sign ends nothing');
  assert.deepEqual(first(`1. Write a.md: ${F} 1. a\n2. b\n3. c\n${F}`), undefined, 'the block begins with its own 1');
  assert.deepEqual(first(`1. Run ${F}npm test${F}\n2. Write: ${F} 1. a\n2. b\n${F}\n3. Commit`), ['Run', 'Write:', 'Commit']); assert.deepEqual(first(`1. Write: ${F} 1. a\n2. b\n${F}\n2. Test it\n3. Commit`), ['Write:', 'Test', 'Commit']);
  assert.deepEqual(first(`1. Write a.md: ${F}md\n1. a\n2. b${F}\n2. Add ${F}~x\n1. c\n${F}\n3. Commit`), ['Write', 'Add', 'Commit']);
  assert.deepEqual(first(`1. Read it\n2. Add to a.md: ${F}\n3. foo\n4. bar\n${F}\n3. Test it\n4. Commit`), ['Read', 'Add', 'Test', 'Commit'], 'numbers that go on like the list, but the list goes on after them');
  assert.deepEqual(first(`1. Read it\n2. Write a.md: ${F}\n1. a\n2. b\n3. c\n${F}`), ['Read', 'Write'], 'in the last point'); assert.equal(steps(`Save this: ${F}\n1. a\n2. b\n${F}`), undefined);
});

test('a file in the last point whose numbers go on like the list is no part of the list', () => {
  const F = '```', file = `${F}\n3. milk\n4. bread\n${F}`;
  for (const text of [file, file + '\nKeep the rest.', file.replace('\n', 'md\n'), file.replace('\n', ' md\n'), file.replaceAll('\n', '\n> ').replace(F, '> ' + F), file.replace('3.', 'step 3)'), '- ' + file, `${F}\n3. a\n${F}\nand this:\n${F}\n3. b\n4. c\n${F}`]) assert.equal(steps(`1. Read it\n2. Add to notes.md:\n${text}`)?.length, 2, text);
  assert.equal(steps(`1. Read it\n2. ${file}`).length, 2, 'the point is the file');
  assert.equal(steps(`1. Read it\n2. Add to a.md:\n${F}\n3. a\n${F}js\n4. b\n${F}\n3. Commit`).length, 3, 'a sign between, and the list goes on after the block');
});

test('a file behind words, or in a longer fence, is no part of the list, and a date or a chapter behind it does not make it one', () => {
  const F = '```', file = tag => `${F}${tag}\n3. milk\n4. bread\n${F}`, inner = `1. Install\n${F}sh\nnpm i\n${F}\n2. Run`;
  for (const two of ['Append to CHANGES.md: ' + file('md'), 'Put this into notes.md: ' + file(''), 'Append this to CHANGES.md ' + file('md') + '\nKeep the rest.', 'Mend:\n- the file: ' + file('md') + '\n- and test it', '追加：' + file(''), `Append: ${F}\n3. a\n4. b\n${F}\nand to b.md: ${F}\n5. c\n6. d\n${F}`, `Append: ${F}md\nrun ${F}js\n3. a\n4. b\n${F}`])
    assert.equal(steps(`1. Read it\n2. ${two}`)?.length, 2, two);
  assert.equal(steps(`1. Read it\n2. Append to a.md: ${file('md')}\n3. Commit`)?.at(-1), 'Commit');
  for (const text of [`Schreibe todo.md: ${F}\n1. Milch\n2. Brot\n${F}\nFertig bis zum 24. Dezember.`, `Write notes.md ${F}\n1. Milk\n2. Bread\n${F}\nIt belongs to chapter 3. Thanks.`, `Write todo.md: ${F}\n1. Milk\n2. Bread\n${F}\n24. December is the day.`, `Write a.md: ${F}\n1. a\n2. b\n${F}\nand b.md: ${F}\n3. c\n4. d\n${F}`]) assert.equal(steps(text), undefined, text);
  for (const [open, close] of [[F + '`md', F + '`'], ['~~~md', '~~~'], [F + '`', F + '`'], ['~~~', '~~~']]) for (const end of ['', '\nReady by the 24. of December.']) {
    assert.equal(steps(`Write README.md:\n${open}\n${inner}\n${close}${end}`), undefined, open + end); assert.equal(steps(`Write README.md: ${open}\n${inner}\n${close}${end}`), undefined, 'behind words ' + open + end);
    assert.equal(steps(`1. Read\n2. Append:\n${open}\n${inner.replace('1.', '3.').replace('2.', '4.')}\n${close}${end}`)?.length, 2, 'the last point ' + open + end);
  }
  assert.equal(steps(`1. Read\n2. The closing sign is missing: ${F}\n3. Write\n4. Check with:\n${F}\nnpm test\n${F}\n5. Commit`)?.length, 5, 'the sign as a word behind a colon: the list goes on after the block');
});

test('``` in the words takes no point away, whatever number stands before it', () => {
  const F = '```', check = `Check with:\n${F}\nnpm test\n${F}`, later = `3. Write\n4. ${check}`, inner = n => 'abcd'.slice(0, n).split('').map((x, i) => `   ${i + 1}. ${x}\n`).join('');
  for (const two of [`all of:\n${inner(3)}   and the ${F} sign`, `all of:\n${inner(3)}   4. the ${F} sign`, `the bug\n   from the 24. of December, about ${F}`, `it. See chapter 4. It names ${F}`, `it\nSee chapter 7. It names ${F}`, `it, see **7.** and ${F}`, `this:\n${F} is the sign for code`, `${F} の意味`])
    for (const end of ['', '\n5. Commit']) assert.equal(steps(`1. Read\n2. Mend ${two}\n${later}${end}`)?.length, end ? 5 : 4, two + end);
  assert.equal(steps(`1. 読む\n2. ${F} の意味\n${later}`)?.length, 4, 'words without blanks between them');
  assert.equal(steps(`Do it: 1. read 2. mend the ${F} sign\n${later}\n5. commit`)?.length, 5, 'the list begins behind words');
  assert.equal(steps(`The docs of version 2. do not name ${F}.\n1. Read\n2. Write\n3. ${check}\n4. Commit`)?.length, 4, 'a number before the list');
  assert.equal(steps(`1. Read\n2. Mend:\n${inner(3)}   see: ${F}\n   4. x\n   ${F}\n   4. d\n3. Commit`)?.length, 3, 'code inside an inner list');
  assert.equal(steps(`**1.** Read\n**2.** Mend the ${F} sign\n**3.** Write\n**4.** ${check}`)?.length, 4, 'bold numbers');
});

test('numbered headings below numbered headings belong to the point above them', () => {
  assert.deepEqual(steps('# Shop\n## 1. Backend\nUse Node.\n### 1. Routes\n### 2. Database\n### 3. Login\n## 2. Frontend\nPlain page.\n## 3. Tests').map(s => s.slice(0, 8)), ['Backend ', 'Frontend', 'Tests']);
  assert.deepEqual(steps('##### 1. one\n###### 1. in\n###### 2. in\n##### 2. two\n##### 3. three').slice(1), ['two', 'three']);
  assert.deepEqual(steps('###### 1. one\n1. in\n2. in\n###### 2. two\n###### 3. three').slice(1), ['two', 'three'], 'the smallest heading still lies above plain numbers');
  assert.deepEqual(steps('## 1. Setup\n### 1. a\n### 2. b'), ['a', 'b'], 'one heading above a list');
});

test('a bold point keeps the stars of a path', () => {
  assert.deepEqual(steps('**1. Read src/**/*.ts and list them**\n**2. Fix lib/**/*.js**\n**3. Write** the page'), ['Read src/**/*.ts and list them', 'Fix lib/**/*.js', 'Write the page']);
});

test('a number in the words of a point, or at the end of its line, takes no point away', () => {
  assert.deepEqual(steps('Aim:\n1. 1 + 2 * 3 is 7.\n2. 2 * 6 is 12.\n3. it ends with code 2. The same for an empty text.\n4. tests'), ['1 + 2 * 3 is 7', '2 * 6 is 12', 'it ends with code 2. The same for an empty text', 'tests']);
  assert.deepEqual(steps('1. it ends with code 2. Then nothing comes.\n2. help\n3. tests'), ['it ends with code 2. Then nothing comes', 'help', 'tests']);
  assert.deepEqual(steps('1. it ends with code 2. Then:\n   1. x\n   2. y\n2. help').map(s => s.slice(0, 19)), ['it ends with code 2', 'help']);
  assert.deepEqual(steps('1. 2. floor\n2. 3. floor\n3. roof'), ['2. floor', '3. floor', 'roof']);
  assert.deepEqual(steps('Do: 1. sort 2. search 3. tests'), ['sort', 'search', 'tests']);
  assert.deepEqual(steps('1. a 2. b\n3. c 4. d'), ['a', 'b', 'c', 'd']);
  parsePoints(Array.from({ length: 30_000 }, (_, i) => `${i % 900 + 1}. ends with 7. x`).join('\n'));
});

test('a very long line with many numbers does not hold up the host', () => {
  const from = performance.now();
  parsePoints('data ' + ' 7. x'.repeat(80_000)); parsePoints('1. a\n' + ' '.repeat(100_000) + ' 7. x'.repeat(20_000)); parsePoints('~'.repeat(30_000) + '\n1. a\n' + 'x\n'.repeat(30_000));
  parsePoints(Array.from({ length: 600 }, (_, i) => 'x ' + '~'.repeat(603 - i) + '\n`a` ' + '`'.repeat(603 - i)).join('\n') + '\n1. a\n2. b'); parsePoints('``` x\n'.repeat(20_000)); parsePoints('a` ``` '.repeat(20_000) + '\n1. a'); parsePoints('1. x\n' + '``` a\n'.repeat(60_000) + '2. b\n```\n3. c');
  parsePoints('1. x\n' + '      7. y\n'.repeat(30_000) + 'q ```\n1. z\n```\n'.repeat(20_000));
  assert.ok(performance.now() - from < 1500, `${performance.now() - from} ms`);   // 40 ms here, 5 s and more when each number looks at the whole line
});

test('indented or bulleted lines after an empty line belong to the last point, plain words to the whole goal', () => {
  const last = text => { const p = parsePoints(text); return stepObjective({ ...p, title: 'T' }, p.steps.length - 1); };
  const nested = last('1. Write a page\n2. Write the last page:\n\n   - a thank you\n\n   - THE-DATE\n\nNEVER use a semicolon.\n- and be brief');
  assert.match(nested, /a thank you - THE-DATE/); assert.doesNotMatch(nested, /semicolon|be brief/);
  assert.match(last('1. a\n2. b\n\n- THE-DATE'), /THE-DATE/);
  assert.doesNotMatch(last('  1. a\n  2. b\n\n  Thanks!'), /Thanks/, 'as deep as the point itself is not inside it');
});

test('a damaged plans file is kept aside and told once, and plans work again', t => {
  const file = join(folder(t), 'plans.json');
  for (const damaged of ['[{"chatId":', '{"a":1}', '[{"chatId":"x","steps":[]},{"chatId":"x","steps":[]}]', '[{"chatId":"x"}]']) {
    fs.rmSync(file, { force: true }); fs.writeFileSync(file, damaged);
    const store = new PlanStore(file), told = takeFileNotices();
    assert.equal(store.get('x'), null);
    store.create('two', { title: 'T', steps: editedSteps(['a', 'b']) });
    assert.equal(new PlanStore(file).get('two').title, 'T');
    assert.deepEqual(told.map(n => [n.kind, n.file]), [['damaged', 'plans.json']]); assert.deepEqual(takeFileNotices(), []);
    const aside = join(file, '..', told[0].kept);
    assert.equal(fs.readFileSync(aside, 'utf8'), damaged); fs.rmSync(aside);
  }
});

test('a locked plans file is not damaged: nothing is written over it, and it is read again later', t => {
  const file = join(folder(t), 'plans.json');
  new PlanStore(file).create('one', { title: 'Kept', steps: editedSteps(['a', 'b']) });
  locked = 'read';
  const store = new PlanStore(file);
  assert.deepEqual(takeFileNotices(), [{ kind: 'held', file: 'plans.json' }]);
  assert.equal(store.get('one'), null);
  for (const act of [() => store.create('two', { title: 'T', steps: [] }), () => store.read('one'), () => store.clear('one')]) assert.throws(act, /using the file with your plans/);
  locked = false;
  store.create('two', { title: 'T', steps: [] });
  assert.deepEqual(['one', 'two'].map(id => new PlanStore(file).get(id).title), ['Kept', 'T']);
});

test('what has happened stays true while the file is locked and is saved later; what the person asked for is refused in plain words', async t => {
  const file = join(folder(t), 'plans.json'), logs = [], store = new PlanStore(file, { log: l => logs.push(l) });
  store.create('one', { title: 'T', steps: editedSteps(['a']) }); store.create('gone', { title: 'T', steps: [] });
  locked = true;
  assert.throws(() => store.update('one', p => { p.title = 'other'; }), e => /^The plan could not be saved/.test(e.message) && /EPERM/.test(plainTurnFailure(e).details) && plainTurnFailure(e).message === e.message);
  for (const state of ['done', 'pending', 'done']) store.update('one', p => { p.steps[0].state = state; }, { keep: true });
  assert.equal(logs.length, 1, logs.join('\n')); assert.match(logs[0], /EPERM/);
  assert.deepEqual(takeFileNotices(), [{ kind: 'unsaved', file: 'plans.json' }], 'told once');
  locked = false;
  await until(() => new PlanStore(file).get('one').steps[0].state === 'done');
  // The goals of the chats lie in the same kind of file: a goal that was removed while it was locked does not come back (bridge, tellGoal).
  const quiet = [], other = new PlanStore(file, { log: l => quiet.push(l) }); locked = true;
  other.update('one', () => {}, { keep: true }); for (let k = 0; k < 3; k++) { late += 50_000; assert.throws(() => other.update('one', () => {}), /could not be saved/); }
  assert.deepEqual(quiet, [], 'the line of the kept save is there already: one lock, one line'); locked = false; await until(() => fs.existsSync(file));
  locked = true; store.clear('gone', true); assert.equal(store.get('gone'), null); locked = false;
  await until(() => new PlanStore(file).get('gone') === null);
});

test('a plan whose steps were all done when the app was closed is done, not paused', t => {
  const file = join(folder(t), 'plans.json');
  fs.writeFileSync(file, JSON.stringify([{ chatId: 'one', state: 'running', steps: [{ id: 's1', state: 'done' }, { id: 's2', state: 'skipped' }] }]));
  assert.equal(new PlanStore(file).get('one').state, 'done');
});

// ---- with the real Harness and a scripted model ----------------------------------------------------------------------------------

test('a step whose last call was a refused web search is accepted, once', { skip }, async t => {
  const r = await rig(t, ({ step, results: k }) => k.length === 0 ? ['write', { file_path: `s${step}.txt`, content: 'x\n' }] : k.length === 1 && step === 1 ? ['web_search', { queries: ['words'] }] : finish(k.slice(step === 1 ? 2 : 1)), { searchMock: 'limited' });
  const f = await r.say('goalCommand', { line: 'Make the notes: 1. write the first note 2. write the second note' });
  assert.doesNotMatch(words(f), /not accepted|call failed/); assert.equal(r.states(), 'done done done');
  assert.ok(f.some(x => /web search is limited/i.test(JSON.stringify(x.tool ?? ''))), 'the search was refused');
  assert.equal(f.filter(x => x.type === 'plan-step' && x.state === 'running').length, 2, 'each step began once');
  assert.doesNotMatch(r.seen.join('\n'), /has not been checked yet/, 'the claim was not sent back');
});

test('a step that did nothing but a refused web search says so', { skip }, async t => {
  const r = await rig(t, a => a.step === 2 ? worker(a) : a.results.length ? finish(a.results.slice(1)) : ['web_search', { queries: ['words'] }], { searchMock: 'limited' });
  const f = await r.say('goalCommand', { line: 'Copper: 1. find the price 2. write a note' }), [step, note] = r.bridge.planState('a').steps;
  assert.equal(step.summary, 'Reported done. The web search was refused, so nothing was checked.'); assert.equal(step.said[0].key ?? step.said[0].text, step.summary);
  assert.equal(note.summary, 'Wrote s2.txt'); assert.match(words(f), /1 of 2 were not checked/);
});

test('a plans file that stays locked: said in plain words, one line in the log, the goal bar is paused, and the plan goes on later', { skip }, async t => {
  const r = await rig(t, worker);
  t.mock.method(console, 'error', l => r.logs.push(l));
  await r.say('planCommand', { line: 'make the notes' });
  const planId = r.bridge.planState('a').id, plans = l => /plan/.test(l);
  locked = true;
  await assert.rejects(r.say('planGoal', { planId }), e => /^The plan could not be saved/.test(plainTurnFailure(e).message));
  locked = false; r.logs.length = 0;
  jump = 20_000;   // the list waits a minute for its file, that is three tries here
  const f = await r.say('planGoal', { planId, onFrame: x => { if (x.type === 'plan-step' && x.state === 'running') locked = true; } });
  jump = 0;
  assert.equal(r.states(), 'paused done pending pending');
  assert.match(words(f), /The plan stopped, because it could not be saved\..*Type \/goal resume to go on\./); assert.doesNotMatch(words(f), /EPERM|could not be changed/);
  const goal = f.filter(x => x.type === 'goal').at(-1).goal;
  assert.deepEqual([goal.phase, goal.step.index, goal.step.total], ['paused', 2, 3]);
  assert.equal(r.logs.filter(plans).length, 1, r.logs.join('\n')); assert.match(r.logs.find(plans), /EPERM/);
  locked = false;
  await r.say('goalCommand', { line: 'resume' });
  assert.equal(r.states(), 'done done done done');
  // A new plan that cannot be saved is not lost in silence.
  locked = true;
  assert.match(words(await r.say('planCommand', { line: 'make more notes' })), /The plan could not be saved/);
});

test('while a list waits for its file the host does not stand still', { skip }, async t => {
  let from = -1; const r = await rig(t, worker);
  await r.say('goalCommand', { line: 'Make it: 1. write one 2. write two', onFrame: x => {
    if (x.type === 'plan-step' && x.state === 'running' && from < 0) { locked = true; jump = 300; }   // a second of standing still is four tries
    if (/The plan cannot be saved right now/.test(x.text ?? '') && from < 0) { from = tries.length; setTimeout(() => { locked = false; }, 3500); }
  } });
  const later = tries.slice(from); assert.ok(tries.slice(0, from).some(n => n > 1) && later.length > 1, tries.join(' ')); assert.ok(later.every(n => n === 1), tries.join(' '));
  assert.equal(r.states(), 'done done done');
});

test('a step that waited for the end of an update pause waits for its file too, and the end names the reason', { skip }, async t => {
  let paused = null; const r = await rig(t, worker);
  fs.mkdirSync(join(r.dir, 'agent'), { recursive: true }); fs.writeFileSync(join(r.dir, 'agent', 'update-checkpoints'), '');   // no checkpoint can be made: the update is refused, the pause stays until Resume
  const f = await r.say('goalCommand', { line: 'Make it: 1. write one 2. write two', onFrame: x => {
    if (x.type === 'plan-step' && x.state === 'running') locked = true;
    if (/The plan cannot be saved right now/.test(x.text ?? '')) paused ??= (async () => {
      await assert.rejects(r.bridge.prepareForUpdate()); await new Promise(ok => setTimeout(ok, 1500));
      jump = 25_000; tries = []; await r.bridge.resumeAfterUpdate();
    })();
  } });
  await paused; assert.ok(tries.length >= 3, 'tried again for a minute: ' + tries.join(' '));
  const end = f.findLast(x => x.type === 'error'); assert.match(end.message, /^The plan could not be saved\./); assert.match(end.details, /EPERM/);
  assert.equal(r.states(), 'paused done pending'); locked = false; jump = 0;
  await r.say('goalCommand', { line: 'resume' }); assert.equal(r.states(), 'done done done');
});

test('closed between two steps: after the start the goal bar names the step of the saved plan', { skip }, async t => {
  let closing = null;
  const r = await rig(t, a => a.step === 2 ? null : worker(a), { onPlan: (id, event, plan) => { if (plan.steps[0].state === 'done') closing ??= fs.readFileSync(join(r.dir, 'agent/goals.json'), 'utf8'); } });
  void r.say('goalCommand', { line: 'Make it: 1. write one 2. write two 3. write three' }).catch(() => {});
  await until(() => r.bridge.planState('a')?.steps[1].state === 'running' && closing);
  await r.bridge.close();
  fs.writeFileSync(join(r.dir, 'agent/goals.json'), closing);   // as it stood when step 1 was done and step 2 had not begun
  r.bridge = r.make();
  const goal = await r.bridge.goalState('a');
  assert.deepEqual([goal.phase, goal.step], ['paused', { index: 2, total: 3, text: 'write two' }]);
});
