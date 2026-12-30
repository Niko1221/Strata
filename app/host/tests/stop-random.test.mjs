/**
 * After Stop nothing begins: random work and random Stops on the real page modules, the real host, the real Harness and a scripted model (helpers/stop-storm.mjs has the judge).
 * The moments that it found stand in stop-commands.test.mjs, each as an exact test. More of it: storm(t, { seed, chats, rounds }) with other seeds.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { skip } from './helpers/goals-rig.mjs';
import { storm } from './helpers/stop-storm.mjs';
const opt = { skip, timeout: 120_000 };
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

test('messages, commands, helpers, goals, lists, summaries, reloads and two windows in any order: from Stopped to the next message no request and no file, and that message is answered', opt, async t => {
  const { faults, stops } = await storm(t, { seed: 5, chats: 6, rounds: 3 });
  assert.deepEqual(faults, []); assert.ok(stops >= 5, 'too few Stops to prove anything: ' + stops);
});
