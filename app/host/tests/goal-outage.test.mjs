// The model server refuses everything for longer than a moment. The turn gives up; then the app asks one tiny question before each try, never a whole request.
// Code 400, because the Harness itself repeats a 503 twelve times in three and a half minutes (profile.mjs, retryPolicy). With 503 I ran it by hand: 13 whole requests, then only small ones.
import test from 'node:test';
import assert from 'node:assert/strict';
import { CHECK, READ, finish, lab, skip, sleep, until, write } from './helpers/goal-rig.mjs';

test('an outage: the run waits and says why, asks small questions, and goes on in the same session without a lost step', { skip, timeout: 600_000 }, async () => {
  const L = await lab();
  try {
    await L.start(); const P = await L.open('away', { files: { 'a.txt': '0', 't.mjs': CHECK } }), steps = [READ, write('a.txt', 1), finish()]; let done = 0;
    L.play(/away:/, () => { const x = steps[done++]; if (done === 1) L.down = 400; return x; });      // away from the second request on
    await P.send('/goal away: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.down, 'the first request');
    const wait = await until(async () => { const g = await L.goal('away'); return g?.run.state === 'waiting' && g; }, 'the run waits', 240_000); assert.equal(wait.phase, 'blocked'); assert.ok(wait.run.why?.length > 10, JSON.stringify(wait.run));
    const small = () => L.model.requests.filter(r => r.down && !r.tools.length).length, whole = () => L.model.requests.filter(r => r.down && r.tools.length).length, before = whole();
    await until(() => small() >= 2, 'small questions'); assert.equal(whole(), before, 'no whole request while the server is away'); assert.equal(before, 3, 'the bridge tried it twice more'); await sleep(300);
    L.down = 0; const run = await L.rests('away', 240_000); assert.equal(run.state, 'done'); assert.deepEqual([run.rows[0].state, run.rows[0].steps, run.rows[0].part], ['reached', 3, 1]);
    console.log(`# whole requests lost ${whole()}, small ones ${small()}`);
  } finally { await L.close(); }
});
