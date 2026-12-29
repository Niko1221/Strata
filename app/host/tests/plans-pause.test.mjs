// Pause, Remove and "it is complete" hold at every moment: while Resume starts, while a step works, and between two steps of a list.
import test from 'node:test';
import assert from 'node:assert/strict';
import { rig, worker, finish, words, until, skip, unwritable, inWait, damage, json, files, wait, LINE, WAITS } from './helpers/plans-rig.mjs';

const PAUSED = /The goal is paused\. Type \/goal resume to go on\./;

for (const [name, line] of [['list', LINE], ['plain goal', 'write the notes']]) test(`Remove and Pause of a ${name} while Resume is still starting: nothing runs`, { skip }, async t => {
  let hold = true, asked = false; const r = await rig(t, a => hold && (name !== 'list' || a.step !== 1) ? (asked = true, null) : worker(a));
  const run = r.say('goalCommand', { line });
  await until(() => asked); await r.bridge.stop('a'); await run; hold = false; const had = files(r);
  for (const [action, phase] of [['pause', 'paused'], ['clear', undefined]]) {
    await r.bridge.close(); r.bridge = r.make();   // a cold start: it takes some seconds
    const again = r.say('goalCommand', { line: 'resume' }); await wait(50);
    assert.equal((await r.bridge.goalControl({ chatId: 'a', action })).goal?.phase, phase); await again;
    assert.deepEqual(files(r), had, action); assert.equal((await r.bridge.goalState('a'))?.phase, phase);
  }
  if (name === 'list') assert.equal(r.states(), 'stopped done pending pending');
  // The start of an ordinary message is not the start of the goal: Remove leaves it alone.
  hold = true; asked = false; const other = r.say('goalCommand', { line: 'another goal' }); await until(() => asked); await r.bridge.stop('a'); await other; hold = false;
  await r.bridge.close(); r.bridge = r.make(); const talk = r.say('runTurn', { message: 'hello' }); await wait(50); await r.bridge.goalControl({ chatId: 'a', action: 'clear' });
  assert.ok(!(await talk).at(-1).cancelled);
});

test('Pause of another window with an old goal is refused while a list waits: the list goes on', { skip }, async t => {
  const r = await rig(t, worker), { f, said } = await inWait(r, 1, free => r.bridge.goalControl({ chatId: 'a', action: 'pause', goalId: 'old' }).catch(e => { setTimeout(free, 1200); return e.code; }));
  assert.equal(said, 'goal-changed'); assert.equal(r.states(), 'done done done done'); assert.doesNotMatch(words(f), /paused/);
});

for (const how of ['queueMessage', 'steerMessage']) test(`"/goal complete" typed while a list works (${how}): it ends the goal, no further step begins, and a Pause after it changes nothing`, { skip }, async t => {
  let once = null, talk = false; const r = await rig(t, async a => {
    if (talk) return 'Hello.';
    if (a.results.length) await (once ??= (async () => { const said = await r.bridge[how]({ chatId: 'a', text: '/goal complete' }); await r.bridge.goalControl({ chatId: 'a', action: 'pause' }).catch(() => {}); return said; })());
    return worker(a);
  });
  const f = await r.say('goalCommand', { line: LINE }); assert.equal((await once).command, 'complete');
  assert.ok(!f.some(x => x.type === 'queued-message'), 'it is no message to the model'); assert.match(words(f), /The goal is marked complete\./); assert.doesNotMatch(words(f), /paused/);
  assert.match(r.states(), /^stopped /); assert.deepEqual(files(r), ['s1.txt']); assert.deepEqual(json(r.goals), []);
  await r.bridge.close(); damage(r); r.bridge = r.make(); talk = true; await r.say('runTurn', { message: 'hello' });
  assert.equal((await r.bridge.goalState('a')).phase, 'complete', 'a list that the person ended does not come back when plans.json is lost');
});

for (const [how, press] of [['the button', r => r.bridge.goalControl({ chatId: 'a', action: 'pause' })], ['typed', r => r.bridge.steerMessage({ chatId: 'a', text: '/goal pause' })]]) {
  test(`Pause while a list waits for its file (${how}): the goal is at work before, paused after, and no step runs later`, { skip }, async t => {
    let free = null, did = null;
    const r = await rig(t, worker), f = await r.say('goalCommand', { line: LINE, onFrame: x => {
      if (x.type === 'plan-step' && x.state === 'running' && !free) free = unwritable(r.plans);
      if (WAITS.test(x.text ?? '')) did ??= (async () => {
        const seen = [await r.bridge.goalState('a'), words(await r.say('goalCommand', { line: 'status' }))];
        await press(r); seen.push(await r.bridge.goalState('a')); return seen;
      })();
    } });
    const [before, status, after] = await did;
    assert.deepEqual([before.phase, before.step.index, after.phase, after.step.index], ['active', 2, 'paused', 2]); assert.match(status, /Working on the goal "Night work"/);
    assert.match(words(f), PAUSED); assert.doesNotMatch(words(f), /could not be saved|complete/);
    free(); await wait(1500); assert.equal(r.states(), 'paused done pending pending'); assert.deepEqual(files(r), ['s1.txt']);
    await r.say('goalCommand', { line: 'resume' }); assert.equal(r.states(), 'done done done done');
  });
}

test('Pause, or "it is complete", while queued messages are answered between two steps: the answers come, the next step does not', { skip }, async t => {
  for (const [action, end, state] of [['pause', PAUSED, 'paused'], ['complete', /The goal is marked complete\./, 'stopped']]) {
    let go, came, asked = 0, answers = 0; const typed = new Promise(ok => { go = ok; }), first = new Promise(ok => { came = ok; });
    const r = await rig(t, async a => {
      if (r.bridge.planState('a').steps[0].state === 'done' && a.step === 1) { came(); await typed; if (++answers === 2) r.bridge.queueMessage({ chatId: 'a', text: 'One more.' }); return 'Yes.'; }
      if (!asked++) for (const text of ['Use short lines.', 'And short words.']) r.bridge.queueMessage({ chatId: 'a', text });
      return action === 'complete' ? finish(a.results) : worker(a);   // a step without any work: "not checked" is said of a list that ran to its end only
    });
    const run = r.say('goalCommand', { line: LINE });
    await first; await r.bridge.goalControl({ chatId: 'a', action }); go(); const f = await run;
    assert.equal(f.filter(x => x.type === 'queued-message' && x.state === 'delivered').length, 3, 'no message is lost');
    assert.match(words(f), end); assert.doesNotMatch(words(f), /every step is done/); assert.equal(words(f).split('Type /goal resume').length, action === 'pause' ? 2 : 1, 'said once');
    assert.equal(r.states(), state + ' done pending pending'); assert.deepEqual(files(r), action === 'pause' ? ['s1.txt'] : []);
    if (action === 'pause') { await r.say('goalCommand', { line: 'resume' }); assert.equal(r.states(), 'done done done done'); }
    await r.bridge.close();
  }
});

test('Pause, or "it is complete", just as the goal of the next step is made: that goal is paused or complete too', { skip }, async t => {
  const { fetch } = globalThis; t.after(() => { globalThis.fetch = fetch; });
  // 'before': the goal is read before the next one is made, and the answer comes after it. 'after': both sides see the new goal at once. 'second': the same, and the request of the person comes second.
  for (const when of ['before', 'after', 'second']) for (const [action, end, state] of [['pause', PAUSED, 'paused'], ['complete', /The goal is marked complete\./, 'stopped']]) {
    let rounds = 0, created = 0, pressed = null, hold = false, slow = when === 'second'; const made = Promise.withResolvers(), r = await rig(t, a => a.step === 2 && pressed ? (rounds++, 'Not yet.') : worker(a));
    const press = () => { pressed ??= r.bridge.goalControl({ chatId: 'a', action }); };
    globalThis.fetch = async (url, options) => {
      const what = /\/api\/(goals\/\w+)/.exec(String(url))?.[1];
      if (what === 'goals/create' && ++created === 2 && when === 'before') { hold = true; press(); await wait(150); }
      if (slow && created === 2 && what === 'goals/' + action) { slow = false; await wait(300); }
      const late = what === 'goals/get' && hold; if (late) hold = false;
      const answer = await fetch(url, options);
      if (what === 'goals/create' && created === 2) { made.resolve(); if (when !== 'before') press(); }
      if (late) { await made.promise; await wait(300); }
      return answer;
    };
    const f = await r.say('goalCommand', { line: LINE }); await pressed; globalThis.fetch = fetch;
    assert.ok(rounds <= 1, `${when}, ${action}: ${rounds} rounds`); assert.match(words(f), end); assert.equal(r.states(), state + ' done pending pending', when); assert.deepEqual(files(r), ['s1.txt']);
    await r.bridge.close();
  }
});
