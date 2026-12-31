import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { TurnGuard } from '../server/agent/turn-guard.mjs';
import { stepSummary, parsePlan, parsePoints, stepObjective, stepLine, firstSentence, editedSteps, planAsPrompt, PlanStore, planPrompt, planView } from '../server/agent/plan.mjs';

test('a plan is the last numbered list of the reply, with reasons after a dash and indented detail kept', () => {
  const p = parsePlan([
    'I looked at the folder. It is empty.',
    '',
    '## Pagoda page',
    '1. Look at what is already in the folder',
    '2. **Write pagoda.html** with the night sky and the glow — one file, inline styles',
    '   - keep it under 10 KB',
    '3. Open it and check it renders.',
    '',
    'Tell me if you want changes.',
  ].join('\n'), 'build a pagoda');
  assert.equal(p.title, 'Pagoda page');
  assert.deepEqual(p.steps.map(s => s.text), ['Look at what is already in the folder', 'Write pagoda.html with the night sky and the glow', 'Open it and check it renders']);
  assert.equal(p.steps[1].detail, 'one file, inline styles');
  assert.equal(p.steps[2].state, 'pending');
  assert.deepEqual(p.steps.map(s => s.id), ['s1', 's2', 's3']);
});

test('a reply with no list gives no plan, so the page shows the words as they are', () => {
  assert.equal(parsePlan('I would just write the file.', 'x'), null);
  assert.equal(parsePlan('1. only one item', 'x'), null);
  assert.equal(parsePlan('3. a\n4. b', 'x'), null, 'a list must start at 1');
});

test('the names of files and folders stay as they are written, bold words lose their stars', () => {
  const list = ['Create billing/__init__.py', 'Read src/**/*.ts', 'Run all tests'], text = '1. Create `billing/__init__.py`\n2. Read src/**/*.ts\n3. Run **all** tests';
  for (const p of [parsePlan(text, 'x'), parsePoints(text)]) assert.deepEqual(p.steps.map(s => s.text), list);
});

test('the last list wins, and a title falls back to the request', () => {
  const p = parsePlan('1. old a\n2. old b\n\nBetter:\n1. new a\n2. new b\n3. new c', 'Make a thing');
  assert.deepEqual(p.steps.map(s => s.text), ['new a', 'new b', 'new c']);
  assert.equal(p.title, 'Make a thing');
});

test('a plan in phases or with numbered sub-steps is one plan with all its steps, and is not taken for a plan that is written again', () => {
  const names = ['Read the settings', 'Write the loader', 'Move the callers', 'Test the result'];
  const nested = pad => '## Loader\n\n' + names.map((s, i) => `${i + 1}. ${s}\n${pad}1. First part of it\n${pad}2. Second part of it\n`).join('');
  const phases = '# Loader\n\n' + [1, 2, 3].map(p => `## Phase ${p}: part ${p}\n\n1. Open file ${p}\n2. Change file ${p}\n3. Check file ${p}\n\n`).join('');
  const all = [1, 2, 3].flatMap(p => ['Open', 'Change', 'Check'].map(w => `${w} file ${p}`));
  for (const [what, text, steps] of [['by 2', nested('  '), names], ['by 3', nested('   '), names], ['by 4', nested('    '), names], ['phases', phases, all]]) {
    const guard = new TurnGuard({ plan: true });
    for (const line of text.split(/(?<=\n)/)) assert.equal(guard.text(line), null, what);
    assert.deepEqual(parsePlan(text).steps.map(s => s.text), steps, what);
  }
});

test('goal points are found in lines or in one sentence, and one point is not a list', () => {
  const a = parsePoints('Build the page: 1. draw the base 2. add the roof 3. add the glow');
  assert.equal(a.title, 'Build the page');
  assert.deepEqual(a.steps.map(s => s.text), ['draw the base', 'add the roof', 'add the glow']);
  const b = parsePoints('Make it work\n1) first\n2) second');
  assert.equal(b.steps.length, 2);
  assert.equal(parsePoints('Fix the 3. test and see'), null);
  assert.equal(parsePoints('1. only'), null);
  assert.equal(parsePoints('make every test pass'), null);
});

test('a step goal names its step, what is done and what is not its job', () => {
  const plan = { title: 'Pagoda', steps: [{ text: 'Look', detail: '' }, { text: 'Write it', detail: 'one file' }, { text: 'Check', detail: '' }] };
  const o = stepObjective(plan, 1);
  assert.match(o, /step 2 of 3: Write it \(one file\)/); assert.match(o, /Already done: 1\. Look/); assert.match(o, /do not start them/);
  assert.ok(!/do not start/.test(stepObjective(plan, 2)));
  assert.equal(stepLine(1, 4, 'Build the roof', 'done'), 'Build the roof — done');
  assert.equal(stepLine(0, 4, 'x', 'failed'), "x — didn't finish");
  assert.equal(firstSentence('## Done\n\nThe roof is built and tiled. Then I checked it.'), 'The roof is built and tiled.');
  assert.equal(firstSentence('   '), null);
});

test('every word of a goal with points reaches every step; more points than a list holds run as one goal', () => {
  const points = n => Array.from({ length: n }, (_, i) => `${i + 1}. Write chapter ${i + 1} ${'with care '.repeat(i === 4 ? 60 : 1)}and end-${i + 1}`).join('\n');
  const request = `RULE-FIRST never touch prices.json.\n\n${points(15)}\n\nRULE-LAST no umlauts.`, plan = { ...parsePoints(request), source: 'goal', request };
  assert.equal(plan.steps.length, 15);
  plan.steps.forEach((_, i) => { const told = stepObjective(plan, i); for (const word of request.split(/\s+/)) assert.ok(told.includes(word), `${word} in step ${i + 1}`); });
  assert.match(stepObjective(plan, 4), /step 5 of 15: Write chapter 5 (with care ){60}and end-5/, 'a long point is whole in its own step');
  assert.equal(parsePoints(points(41)), null);
});

test('a step summary says what it changed, and is empty rather than wrong', () => {
  assert.equal(stepSummary([{ verb: 'Wrote a file', target: 'C:\\work\\pagoda.html' }, { verb: 'Changed a file', target: 'style.css' }, { verb: 'Read a file', target: 'a.txt' }, { verb: 'Wrote a file', target: 'pagoda.html' }], 'Done.'), 'Wrote pagoda.html, Changed style.css');
  assert.equal(stepSummary([], 'The roof is tiled and checked. Next I will glow.'), 'The roof is tiled and checked.');
  assert.equal(stepSummary([], 'Not done yet (these are the remaining steps, which will be handled separately): the CSS.'), null);
  assert.equal(stepSummary([], ''), null);
});

test('an edit keeps order, drops empty lines and refuses an empty plan', () => {
  const steps = editedSteps(['  one ', '', { text: 'two', detail: 'why' }, { text: '   ' }]);
  assert.deepEqual(steps.map(s => [s.id, s.text, s.detail]), [['s1', 'one', ''], ['s2', 'two', 'why']]);
  const was = parsePlan('1. Write the page - ' + 'a long reason '.repeat(30) + 'END\n2. Check it').steps, next = editedSteps([was[0], { ...was[1], text: 'Check it twice' }], was);
  assert.match(next[0].whole, /END$/, 'the words of a step that nobody edited stay whole'); assert.equal(editedSteps([{ ...was[0], text: 'Write two pages' }, was[1]], was)[0].whole, undefined);
  assert.throws(() => editedSteps([]), /at least one step/); assert.throws(() => editedSteps('x'), /list of steps/);
  assert.match(planAsPrompt({ title: 'T', steps }), /1\. one\n2\. two \(why\)/);
  assert.match(planPrompt('do x'), /Request: do x/);
});

test('plans survive a restart', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-plans-'));
  try {
    const file = join(dir, 'plans.json');
    const a = new PlanStore(file);
    const plan = a.create('chat-1', { title: 'T', steps: editedSteps(['a', 'b']), request: 'r' });
    a.update('chat-1', p => { p.state = 'approved'; });
    const b = new PlanStore(file);
    assert.equal(b.get('chat-1').id, plan.id); assert.equal(b.get('chat-1').state, 'approved');
    b.clear('chat-1'); assert.equal(new PlanStore(file).get('chat-1'), null);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('what has already happened stays true when the plans file cannot be written, and is saved with the next save', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-plans-'));
  try {
    const file = join(dir, 'plans.json'), store = new PlanStore(file);
    store.create('chat-1', { title: 'T', steps: editedSteps(['a', 'b']), request: 'r' });
    store.update('chat-1', p => { p.state = 'running'; p.steps[0].state = 'running'; p.steps[0].objective = 'the exact words'; });
    rmSync(file); mkdirSync(join(file, 'x'), { recursive: true });   // a folder in its place: no file can be moved there
    store.update('chat-1', p => { p.steps[0].goalId = 'goal-1'; }, { keep: true });
    assert.equal(store.get('chat-1').steps[0].goalId, 'goal-1');
    assert.throws(() => store.update('chat-1', p => { p.title = 'other'; })); assert.equal(store.get('chat-1').title, 'T', 'an ordinary change is taken back');
    rmSync(file, { recursive: true });
    store.update('chat-1', p => { p.title = 'New'; });
    const back = new PlanStore(file).get('chat-1');
    assert.deepEqual([back.title, back.state, back.steps[0].state, back.steps[0].goalId, back.steps[0].objective], ['New', 'paused', 'pending', 'goal-1', 'the exact words']);
    assert.equal(planView(back).steps[0].objective, undefined, 'the page does not get the text for the Harness');
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

import { parseSources, researchPrompt, researchWritePrompt } from '../server/agent/plan.mjs';

test('research: the answer shape is asked for, and the sources are read back as [{n, title, url}]', () => {
  assert.ok(researchPrompt('heat pumps').includes('web_search') && researchPrompt('heat pumps').includes('web_fetch'));
  assert.ok(researchWritePrompt('heat pumps').includes('## Sources') && researchWritePrompt('heat pumps').includes('## Summary'));
  const answer = [
    '## Summary', 'Heat pumps move heat.', '## Key findings', '- They are efficient [1].', '- They cost more up front [2].',
    '## Sources',
    '1. Heat pump basics - https://energy.example.org/heat-pumps',
    '2. [Costs explained](https://costs.example.com/page?x=1).',
    '3. https://plain.example.net/a',
    '4. Heat pump basics - https://energy.example.org/heat-pumps',
  ].join('\n');
  assert.deepEqual(parseSources(answer), [
    { n: 1, title: 'Heat pump basics', url: 'https://energy.example.org/heat-pumps' },
    { n: 2, title: 'Costs explained', url: 'https://costs.example.com/page?x=1' },
    { n: 3, title: 'plain.example.net', url: 'https://plain.example.net/a' },
  ]);
  assert.deepEqual(parseSources('No sources section here, see https://x.example'), [{ n: 1, title: 'x.example', url: 'https://x.example' }], 'without a Sources section the linked pages are listed');
  assert.deepEqual(parseSources('Nothing to link.'), []);
});
