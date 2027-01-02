// What a tool gives back in the real Harness, with a played model: a broad glob names the sources, the failure of a long test log reaches the model
// for little, and a file that the model presents gets its card.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, utimesSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { played, shell, skip } from './helpers/played-model.mjs';

const live = { skip, timeout: 90_000 };

test('a broad glob, a long test log and present', live, async t => {
  const m = await played(t), long = new Date('1985-10-26T08:15:00Z'), put = (f, text) => { mkdirSync(dirname(join(m.ws, f)), { recursive: true }); writeFileSync(join(m.ws, f), text); };
  for (let i = 0; i < 40; i++) for (let j = 0; j < 5; j++) { const f = `node_modules/p${i}/part${j}.mjs`; put(f, 'x\n'); utimesSync(join(m.ws, f), long, long); }   // the oldest came first
  for (const f of ['src/cart.mjs', 'src/price.mjs', 'tests/cart.test.mjs', 'index.mjs']) put(f, 'x\n');
  put('logo.svg', '<svg xmlns="http://www.w3.org/2000/svg"/>\n');
  // Above 100,000 characters: more than the Harness hands on in one piece. The failure is told in the middle only.
  put('log.cjs', "const o=[];for(let i=1;i<=3600;i++)o.push(i===1000?'not ok 1000 - cart case 1000\\n#   total = 41, want 42':'ok '+i+' - cart case number '+i);process.stdout.write(o.join('\\n')+'\\n');process.exitCode=1");
  const r = await m.turn([{ calls: [['glob', { pattern: '**/*.mjs' }]] }, { calls: [[shell, { description: 'Run the tests', command: 'node log.cjs' }]] },
    text => ({ calls: [['grep', { pattern: 'want 42', path: /Whole output: (.+?\.(?:log|txt))\. /.exec(JSON.stringify(text.messages.at(-1).content).replaceAll('\\\\', '\\'))?.[1] ?? 'none' }]] }),
    { calls: [['present', { files: [{ path: 'logo.svg', description: 'The logo' }] }]] }]);
  const [names, log, found] = r.results;
  await t.test('a broad glob names the sources beside 200 older files of node_modules', () => { for (const f of ['src/cart.mjs', 'src/price.mjs', 'tests/cart.test.mjs', 'index.mjs']) assert.ok(names.replaceAll('\\', '/').split('\n').includes(f), f + ' in ' + names.slice(-400)); });
  await t.test('a long log is short and holds the failure; the whole log can be searched', () => {
    assert.match(log, /want 42/, log.slice(0, 300)); assert.ok(log.length < 6500, log.length + ' characters'); assert.match(log, /\n\[exit code: 1\]$/);
    assert.match(found, /Found 1 match[^]*want 42/);
  });
  await t.test('the file that present names is on the page', () => assert.deepEqual(r.frames.filter(f => f.type === 'deliverable').map(f => f.path), ['logo.svg']));
});
