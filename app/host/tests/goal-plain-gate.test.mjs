import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { openPlainGate, plainSaves } from '../server/agent/plain-gate.mjs';
const red = (n, ran = 3, failed = ['x']) => ({ state: 'failed', tests: { ran, fail: n, pass: ran - n }, failed, first: 'boom', key: 'k' + n, text: '' }), green = { state: 'passed', tests: { ran: 3, fail: 0 }, failed: [], first: '', key: '' }, cannot = { state: 'unknown', fixable: false, first: 'python was not found.', tests: null, failed: [] };
async function gate(t, { answers = {}, command = 'c', before = red(1), all = true, old = [], did = ['a.mjs'], shell = false, level = null, stand = false }) {
  const root = mkdtempSync(join(tmpdir(), 'plain-')); t.after(() => rmSync(root, { recursive: true, force: true })); const saves = plainSaves(), ran = [];
  for (const f of did) { writeFileSync(join(root, f), 'x'); await saves.after('1', { path: f }); } if (shell) await saves.after('2', { path: null }); await saves.after('3', { path: 'refused.txt', failed: true }); await saves.after('check-1');
  return { ran, root, g: openPlainGate({ saves, root, old: old.map(command => ({ command })), goal: { command, all, before, level, stand }, run: async c => { ran.push(c); return answers[c] ?? green; } }) };
}
test('red before and green now is "Please look" with what was seen, never "Proved"', async t => { const r = await (await gate(t, {})).g.claim(); assert.equal(r.label, 'look'); assert.match(r.why, /now pass/); assert.match((await (await gate(t, { before: { ...red(1), failed: [] } })).g.claim()).why, /`c` failed and passes now/); });
test('no change: idle when the check says nothing, red when it is red; a refused write is no change', async t => {
  assert.equal((await (await gate(t, { did: [], before: green })).g.claim()).no, 'idle'); assert.equal((await (await gate(t, { did: [], answers: { c: red(1) } })).g.claim()).no, 'red'); assert.equal((await (await gate(t, { did: [], shell: true })).g.claim()).ok, true);
});
test('only commands ran and nothing shows that they changed something: said once, then the reason stands in the row', async t => {
  for (const [o, why] of [[{ command: null, before: null }, /^Only commands ran\. The app saw no changed file\.$/], [{ before: green }, /was green before and is green now/]]) { const { g } = await gate(t, { ...o, did: [], shell: true }); assert.equal((await g.claim()).no, 'unseen'); const r = await g.claim(); assert.equal(r.label, 'look'); assert.match(r.why, why); }
});
test('false check: no. Missing program: the end, never an accept', async t => { assert.equal((await (await gate(t, { answers: { c: red(1) } })).g.claim()).no, 'red'); assert.equal((await (await gate(t, { answers: { c: cannot } })).g.claim()).end, 'cannot'); });
test('no check: a test file of the goal is run by a command of the host, else "Nothing checked it"', async t => {
  const a = await gate(t, { command: null, before: null, did: ['a.mjs', 'a.test.mjs'] }); assert.match((await a.g.claim()).why, /Its own test passes/); assert.deepEqual(a.ran, ['node --test a.test.mjs']);
  assert.equal((await (await gate(t, { command: null, before: null })).g.claim()).why, 'Nothing checked it.'); assert.equal((await (await gate(t, { command: null, before: null, did: ['a.test.mjs'], answers: { 'node --test a.test.mjs': red(1) } })).g.claim()).no, 'red');
});
test('an earlier check that broke refuses, also when it cannot run any more', async t => { for (const old of [red(1), { ...cannot, fixable: true }]) assert.equal((await (await gate(t, { old: ['old'], answers: { old } })).g.claim()).no, 'old'); });
test('fewer tests than before is said before "now pass"; an earlier check that this computer cannot run is named', async t => {
  const warn = ['Fewer tests ran than before: 1, it was 40.']; assert.equal((await (await gate(t, { before: red(1, 40), answers: { c: { ...green, warn } } })).g.claim()).why, warn[0]);
  const r = await (await gate(t, { before: green, old: ['lint'], answers: { lint: cannot } })).g.claim(); assert.deepEqual([r.label, r.why], ['look', 'An earlier check could not run: lint']);
});
test('the goal wrote in a test file: said before "now pass", because nobody can ask the old test here', async t => {
  assert.equal((await (await gate(t, { did: ['a.mjs', 'a.test.mjs'] })).g.claim()).why, 'The goal wrote in a test file: a.test.mjs. 1 failing test now passes: x'); assert.doesNotMatch((await (await gate(t, {})).g.claim()).why, /wrote in/);
});
test('a check of the project that never could run: said once, then no check. Typed for this goal it is never accepted', async t => {
  const never = { ...cannot, fixable: true, first: 'No test ran.' }, { g } = await gate(t, { all: false, before: never, answers: { c: never } }); assert.equal((await g.claim()).no, 'cannot'); assert.match((await g.claim()).why, /could not run: No test ran/);
  const typed = await gate(t, { before: never, answers: { c: never } }); for (let i = 0; i < 3; i++) assert.equal((await typed.g.claim()).no, 'cannot');
});
test('stopped is no answer; a file that its program cannot read is said once; green before and red now is worse', async t => {
  await assert.rejects((await gate(t, { answers: { c: { ...cannot, cause: 'stopped' } } })).g.claim(), { code: 'STOPPED' });
  const { g } = await gate(t, { command: null, before: null, did: ['a.json'] }); assert.equal((await g.claim()).no, 'syntax'); assert.match((await g.claim()).why, /a\.json cannot be read/);
  assert.equal((await (await gate(t, { before: green })).g.sum({ ...red(1), failed: [] })).worse.no, 'red');
});
test('a shared check: fewer red is enough, a new red is not, the same red is asked once', async t => {
  const before = red(2, 3, ['x', 'y']), part = (await gate(t, { all: false, before, answers: { c: red(1) } })).g; assert.equal((await part.claim()).no, 'left'); assert.match((await part.claim()).why, /1 failing test now passes: /); assert.equal((await (await gate(t, { all: false, before, answers: { c: red(2, 3, ['x', 'z']) } })).g.claim()).no, 'red');
  const { g } = await gate(t, { all: false, before, answers: { c: before } }); assert.equal((await g.claim()).no, 'left'); assert.match((await g.claim()).why, /Still red, as before/);
});
test('a check that cannot run at the end of two sessions in a row is no progress, whatever it said at the start', async t => {
  const end = async (before, level, last, stand) => { const { g } = await gate(t, { before, level, stand }), r = await g.sum(last, { full: true }); return [r.progress, r.stand]; }, none = { ...cannot, first: 'No test ran.', tests: { ran: 0, fail: 0 } };
  for (const before of [red(2), cannot]) assert.deepEqual([await end(before, null, cannot), await end(before, cannot, cannot, true), await end(before, none, cannot, true)], [[true, true], [false, true], [false, true]]);
  assert.deepEqual([await end(red(2), red(2), cannot, true), (await end(red(2), cannot, red(2), true))[0]], [[true, true], true]);
});
test('a red test whose place is new: said once, then the reason; the work stays', async t => {
  const { g } = await gate(t, { all: false, before: red(2, 3, ['a.js › empty', 'x']), answers: { c: red(1, 3, ['b.js › empty']) } }), a = await g.claim(), b = await g.claim(); assert.deepEqual([a.no, a.data.doubt, b.label, b.why, (await g.sum(red(1, 3, ['b.js › empty']))).worse], ['left', ['b.js › empty'], 'look', 'Nobody can tell if this test was red before: b.js › empty', null]);
});
test('progress: fewer failing tests, or changed files when no count is known; never when an earlier check broke', async t => {
  const before = red(2, 3, ['x', 'y']); assert.equal((await (await gate(t, { before })).g.sum(red(1))).progress, true); assert.equal((await (await gate(t, { before })).g.sum(before)).progress, false); assert.equal((await (await gate(t, { command: null, before: null })).g.sum()).progress, true);
  const w = await (await gate(t, { before, old: ['old'], answers: { old: red(1) } })).g.sum(red(1)); assert.deepEqual([w.progress, w.worse.no], [false, 'old']); assert.equal((await (await gate(t, { before, did: [] })).g.sum(red(1))).progress, false);
});
test('an own test: the wrong runner of the app is said once, a missing one ends nothing, and a test that is gone is not started', async t => {
  const lost = { ...red(1), failed: [], first: 'ERROR: test_calc', text: "ModuleNotFoundError: No module named 'calc'" }, own = 'node --test a.test.mjs', files = { command: null, before: null, did: ['a.mjs', 'a.test.mjs'] };
  const { g } = await gate(t, { ...files, answers: { [own]: lost } }); assert.equal((await g.claim()).no, 'red'); assert.match((await g.claim()).why, /could not run: ERROR: test_calc/);
  assert.match((await (await gate(t, { ...files, answers: { [own]: cannot } })).g.claim()).why, /could not run: python was not found/);
  const a = await gate(t, files); rmSync(join(a.root, 'a.test.mjs')); await a.g.claim(); assert.deepEqual(a.ran, ['node --check "a.mjs"']);
});
test('the check of the project never could run: the new test is asked instead', async t => {
  const never = { ...cannot, fixable: true, first: 'No test ran.' }, a = await gate(t, { all: false, before: never, did: ['a.mjs', 'a.test.mjs'], answers: { c: never } }); await a.g.claim(); assert.match((await a.g.claim()).why, /Its own test passes/); assert.equal(a.ran.at(-1), 'node --test a.test.mjs');
});
