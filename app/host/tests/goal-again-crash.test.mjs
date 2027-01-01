// The second look at each goal that was reached, and the power fails or the person comes in between: at every place where a row is written, and at random moments.
// PARTS=1 kills at every place (else at every 40th), SEED=n RUNS=n for the long form.
import test from 'node:test';
import assert from 'node:assert/strict';
import { lives } from './helpers/goal-lives.mjs';
const LIFE = 'goal-again-life.mjs', PARTS = Number(process.env.PARTS || 40);

/** Nothing of a look stays; a find stays with its test when it was repaired, else its goal says what was found. */
function seen(e, name) {
  const all = JSON.stringify([name, e.did, e.goals]), has = (kind, i, acts = /(?:mode|clear|clear-die|delete)$/) => e.did.some(l => l.startsWith(kind + ' ' + i + ' ') && acts.test(l)), taken = i => has('repair find', i, /(?:mode|clear|clear-die|delete|version)$/), n = e.goals.filter(([text]) => /^goal/.test(text)).length; assert.deepEqual([e.files['a.txt'], e.files['junk.txt'], e.looks, e.more], ['v0', undefined, 0, null], all); assert.ok(n >= 6 || e.did.some(l => / delete$/.test(l)), all); for (let i = 0; i < 6; i++) assert.equal(e.files[`g${i}.txt`], `${i}`, all); assert.deepEqual(e.did.filter(l => /^DIRTY/.test(l)), [], all);
  for (const [text, word, why] of e.goals) {
    const [kind, i, nth] = text.split(' '); if (kind === 'find') { const kept = word === 'reached'; assert.deepEqual([e.files[`f${i}-${nth}.txt`], e.files[`tests/t${i}-${nth}.test.txt`]], kept ? ['mended', 'red'] : [undefined, undefined], all); assert.ok(kept || i % 4 === 2 || taken(i), all); continue; }
    assert.equal(e.files[`g${i}.txt`], i, all); if (has('look', i)) continue;      // the look itself was taken away: nothing is known
    const bad = /^A second look found: find /.test(why); assert.equal(word, bad ? 'please look' : 'reached', all); if (!taken(i)) assert.equal(bad, i % 4 === 2, all); assert.equal(/found nothing$/.test(why), i % 4 === 0, `${text}: ${all}`);
  }
}
test('the second look, killed at every place where a row is written', { timeout: 900_000 }, t => {
  const whole = lives(LIFE, 6, {}); seen(whole, 'without a kill'); assert.ok(whole.hits > 50); let n = 0; for (let at = 1 + Math.floor(Math.random() * PARTS); at <= whole.hits; at += PARTS) { const e = lives(LIFE, 6, {}, { KILL_AT: String(at) }); assert.equal(e.kills, 1, `place ${at}`); seen(e, `killed at ${at}`); n++; } t.diagnostic(`${n} of ${whole.hits} places`);
});
test('the second look, with a kill, a pause, a stop, another mode, another version, new goals, Clear, a normal end and Delete at random moments, also while it waits, and the power gone right behind them: before anything else begins its trials are back', { timeout: 900_000 }, t => {
  const acts = new Set(), all = ['kill', 'pause', 'stop', 'mode', 'version', 'typed', 'clear', 'clear-die', 'pause-die', 'close', 'delete', 'wait-pause', 'wait-clear', 'wait-mode', 'wait-clear-die', 'wait-close'], from = Number(process.env.SEED || 1), runs = Number(process.env.RUNS || 6); for (let s = from; s < from + runs || (s < from + 30 && !all.every(a => acts.has(a))); s++) { const e = lives(LIFE, 6, { SEED: String(s) }, {}); seen(e, `seed ${s}`); for (const l of e.did) acts.add(l.split(' ').at(-1)); } assert.ok(all.every(a => acts.has(a)), [...acts].join());
});
