// The app looks for improvements and is killed: at every place where a row is written, and at random moments of a hundred looks. The end is always the same: only what was reached stays.
// PARTS=1 kills at every place (else at every 10th), LOOKS=100 SEED=n for the long form.
import test from 'node:test';
import assert from 'node:assert/strict';
import { lives } from './helpers/goal-lives.mjs';
const LIFE = 'goal-better-life.mjs', PARTS = Number(process.env.PARTS || 10), LOOKS = Number(process.env.LOOKS || 40);

function right(e, name, looks = 5) {
  const good = Array.from({ length: looks }, (_, i) => i).filter(i => [1, 4].includes(e.ways[i % e.ways.length])), typed = Array.from({ length: e.looks }, (_, i) => i).filter(i => i % 5 === 3).at(-1);
  assert.deepEqual(e.files, { 'a.txt': 'v0', 'all.txt': 'start\n' + good.map(i => i + '\n').join(''), ...(typed !== undefined && { 'mine.txt': `typed ${typed}` }), ...Object.fromEntries(good.map(i => [`tests/t${i}.test.txt`, 'red'])) }, name);
  assert.equal(e.op, null); assert.ok(e.goals.slice(1).every(([text, state, n]) => (/^way [14]/.test(text) ? state === 'reached' && n > 0 : state === 'parked' && !n)), `${name}: ${JSON.stringify(e.goals)}`); assert.ok(e.checks.every(by => by === 'model')); assert.equal(e.goals.length, 1 + e.goals.filter(g => /^way/.test(g[0])).length, 'no look is a goal');
}
test('killed at every place where a row is written', { timeout: 900_000 }, t => {
  const whole = lives(LIFE, 5, {}); right(whole, 'without a kill'); assert.ok(whole.hits > 50); let n = 0; for (let at = 1 + Math.floor(Math.random() * PARTS); at <= whole.hits; at += PARTS) { const e = lives(LIFE, 5, {}, { KILL_AT: String(at) }); assert.equal(e.kills, 1, `place ${at}`); right(e, `killed at ${at}`); n++; } t.diagnostic(`${n} of ${whole.hits} places`);
});
test(`${LOOKS} looks: good, empty, breaking, unproved, killed at random`, { timeout: 900_000 }, t => { const e = lives(LIFE, LOOKS, { SEED: process.env.SEED || '1' }); assert.ok(e.looks >= LOOKS); assert.ok(e.kills > 0); right(e, 'random', LOOKS); t.diagnostic(`${e.looks} looks, ${e.kills} kills, ${e.goals.length} goals`); });
