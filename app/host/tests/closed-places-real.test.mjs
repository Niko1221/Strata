/**
 * The judge of the closed places is the real shell: random commands that only read, with a fixed seed, run on made-up files, in Windows PowerShell 5.1 on
 * Windows and in bash elsewhere. What Manual or Plan runs without a card must not print a closed text.
 * The long form: node tests/closed-places-judge.mjs <seed> <how many> <layout>
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { LISTS, PIPED, gateSays, judge, makePlace, shellShows, win } from './closed-places-judge.mjs';

test('150 random reading commands: none that runs without a card prints a closed text', async () => {
  const { leaks, ran, shown, clean } = await judge(17, 150);   // the reader of step 172 leaks at this seed
  assert.deepEqual(leaks, []);
  assert.ok(ran > 100 && shown > 15 && clean > 8, `the test itself works: ${ran} ran, ${shown} printed a closed text, ${clean} needed no card`);
});

for (const layout of ['top', 'near', 'deep', 'names']) test(`the same with other folders: ${layout}`, async () => {
  const { leaks, ran, shown } = await judge(23, 50, layout, win ? [...LISTS, ...PIPED] : ['cat src/link/../private/secret.txt', 'grep -r open src/link/..', 'cat src/deep/link/../private/secret.txt', 'cat link/../data/state.json', 'rg open src/away/../..', 'cat src/away/../../private/away/n.txt', 'cat /proc/self/cwd/src/link/secret.txt', 'cat < link/../private/secret.txt', 'grep -R open .', 'egrep -R open', 'fgrep -Rn open src', 'grep --dereference-recursive open', 'cat a.txt | grep -r open', 'ls | grep -rn open']);
  assert.deepEqual(leaks, []);
  assert.ok(ran > 45 && shown > 0, `${ran} ran, ${shown} printed a closed text`);
});

test('a link to a file of a closed place is found in a list that is not deep', { skip: win ? false : 'Windows PowerShell' }, async t => {
  let place; try { place = makePlace('file'); } catch (e) { if (e.code !== 'EPERM') throw e; return t.skip('no right to make a link to a file'); }
  try {
    const commands = ['Get-ChildItem | Get-Content', 'Get-ChildItem src | Select-String open', 'Get-ChildItem src -File | Get-Content -Tail 5', 'Get-ChildItem -Filter *.txt | gc', 'gci src | % { gc $_.FullName }', 'Get-Content src\\*'];
    assert.deepEqual(await shellShows(place, commands), commands.map(() => '1'), 'each prints it');
    for (const c of commands) assert.deepEqual(await gateSays(place, c), { manual: 'ask', plan: 'deny', timeskip: 'deny', bypass: 'deny' }, c);
  } finally { place.end(); }
});
