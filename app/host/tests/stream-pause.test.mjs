// Pause, Stop and messages of the person at every moment of a goal: between two points, just before a try, while a command or a helper works.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { cutCall } from '../server/agent/turn-guard.mjs';
import { DONE, POINTS, between, call, calledComplete, chat, finishGoal, live, piece, rig, shell, sse, textOf, until, wait, within, work } from './helpers/stream-rig.mjs';

test('a message queued behind a goal is answered when Pause ends the running round', live, async t => {
  const r = await rig(t, async (n, body, res) => {
    if (/QUEUED/.test(textOf(body.messages.at(-1)))) return sse(res, piece({ content: 'The answer to it.' }) + piece({}, 'stop'));
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    while (!res.destroyed) { res.write(piece({ content: 'w ' })); await wait(20); }
  });
  const over = r.say('goalCommand', { line: 'make it work' }), turn = () => r.bridge._debug().chats.get('c')?.turn;
  while (!r.seen.length || !turn()?.parentOpen) await wait(20);
  r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED please answer' });
  // Pause is pressed and the round ends: both look whether the turn is over, side by side. The timer makes them meet every time.
  const meet = setInterval(() => { if (r.frames.some(f => f.type === 'queued-message' && f.state === 'delivered')) clearInterval(meet); else turn()?.rearm(); }, 5);   // each ms would hold the look off for ever on a busy computer
  t.after(() => clearInterval(meet));
  await r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  const end = await over;
  assert.equal(end.type, 'done', end.message);
  assert.ok(!r.frames.some(f => f.type === 'queued-release'));
  assert.match(r.text(), /The answer to it\./);
  assert.equal(r.seen.filter(x => /QUEUED/.test(textOf(x.body.messages.at(-1)))).length, 1);
});

test('the points of a goal all run when the end of a turn is looked at again and again, with a queued message between them', live, async t => {
  const r = await rig(t, (n, body, res) => /QUEUED/.test(textOf(body.messages.at(-1))) ? sse(res, piece({ content: 'The answer to it.' }) + piece({}, 'stop')) : finishGoal(body, res));
  const turn = () => r.bridge._debug().chats.get('c')?.turn, over = r.say('goalCommand', { line: 'Make the notes: 1. write the first note 2. write the second note 3. write the third note' });
  while (!r.seen.length) await wait(20);
  r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED please answer' });
  let last = 0, ended = false; t.after(() => { ended = true; });
  (function again() { if (ended) return; const now = performance.now(); if (now - last > 2 && turn() && !turn().parentOpen) { last = now; turn().rearm?.(); } setImmediate(again); })();   // timers of Windows are too coarse to put one look beside the other
  const end = await over; ended = true;
  assert.deepEqual([end.type, end.goalPhase, end.message], ['done', 'complete', undefined]);
  assert.match(r.text(), /The answer to it\./);
  assert.deepEqual(r.bridge.planState('c').steps.map(x => x.state), ['done', 'done', 'done']);
});

test('Pause right after Resume, before the first round begins: paused, not interrupted', live, async t => {
  const r = await rig(t, (n, body, res) => work(res)), first = r.say('goalCommand', { line: 'make it work' }), pause = () => r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  while (!r.seen.length || !chat(r.bridge)?.parentOpen) await wait(20);
  await pause(); await first;
  let when, said, refuse = 0, cancels = 0, busy = 0, met = 0, lost = false;
  await between(r.bridge, async (method, send) => {
    if (method === 'session/cancel') cancels++;
    if (method === 'goals/pause' && refuse) { refuse--; throw new Error('busy'); }
    if (method === 'goals/pause' && more === 'busy') { busy ||= Date.now() + 150; if (Date.now() < busy) { met++; throw new Error('busy'); } }
    if (method === 'goals/get' && lost) { lost = false; met++; throw new Error('timeout'); }
    if (method !== 'goals/resume') return send();
    if (when === 'before') { said = await pause(); refuse = again; }   // the goal still rests: Pause changes nothing in the Harness, and the goal must not start after it
    const done = await send();
    if (when === 'after') said = await pause(); else if (more === 'lost') lost = true;
    return done;
  });
  let again = 0, more = '';
  for (let i = 0; i < 12; i++) {
    when = i % 2 ? 'before' : 'after'; said = null; again = i > 8 ? 2 : 0;   // again: so often the Harness refuses to pause the goal that runs now
    const end = await within(r.say('goalCommand', { line: 'resume' }), 15_000, `Pause ${when} the goal ran again: the goal works on`);
    assert.deepEqual([said.goal.phase, end.message ?? end.goalPhase, (await r.bridge.goalState('c')).phase], ['paused', 'paused', 'paused'], when);
    assert.equal(refuse, 0, 'the refusals were met');
  }
  for (more of ['busy', 'lost']) {   // the Harness refuses for a moment, or the goal cannot be read once: tried again, not taken for "nothing to pause"
    when = 'before'; again = 0; met = 0;
    assert.equal((await within(r.say('goalCommand', { line: 'resume' }), 15_000, more + ': the goal works on after Pause')).goalPhase, 'paused');
    assert.ok(met, more + ' was met');
  }
  more = '';
  assert.equal(cancels, 0, 'the goal is paused, the run is not stopped: a Stop before the first round gives up the session');
  when = 'before'; again = 3;   // it goes on refusing: the whole run is stopped
  await within(r.say('goalCommand', { line: 'resume' }), 25_000, 'the goal works on');
  assert.equal((await r.bridge.goalState('c')).phase, 'paused');
});

test('a list that Stop has ended pauses nothing of the goal that comes after it', live, async t => {
  let own = false;
  const r = await rig(t, (n, body, res) => own ? work(res) : finishGoal(body, res)), over = r.say('goalCommand', { line: POINTS });
  let creates = 0, stage = '', next = null;
  await between(r.bridge, async (method, send) => {
    if (method === 'goals/create' && ++creates === 2) { await r.bridge.goalControl({ chatId: 'c', action: 'pause' }); stage = 'held'; }   // pressed just as the goal of point 2 is made: the list looks for that goal afterwards
    else if (method === 'goals/get' && stage === 'held') {
      stage = 'over'; own = true; await r.bridge.stop('c'); await over; await r.bridge.goalControl({ chatId: 'c', action: 'clear' });
      const from = r.seen.length; next = r.say('goalCommand', { line: 'make it work anew' }); await until(() => r.seen.length > from && chat(r.bridge)?.parentOpen, 'the new goal does not start');
      throw new Error('timeout');   // the look of the old list comes back only now
    }
    return send();
  });
  await until(() => next, 'the moment was not met'); await until(() => chat(r.bridge)?.parentOpen, 'the new goal does not start'); await wait(1000);
  assert.equal((await r.bridge.goalState('c')).phase, 'active', 'the new goal works on');
  await r.bridge.stop('c'); await next;
});

test('Pause just as a goal begins its next try after a cut reply: the goal does not go on', live, async t => {
  let bad = true, when = '', said;
  const r = await rig(t, (n, body, res) => bad ? sse(res, piece({ content: 'Cut in the' }, 'length')) : work(res)), pause = () => r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  const over = r.say('goalCommand', { line: 'make it work' });
  await between(r.bridge, async (method, send, rpc, args) => {
    // The try has read the goal as active; the person pauses it; then the try goes on with what it has read.
    if (when === 'read' && method === 'goals/get' && chat(r.bridge)?.hiccups) { when = ''; const read = await send(); bad = false; said = await pause(); return read; }
    // The other way round: Pause has read the goal, and the try begins first.
    if (when === 'begun' && method === 'goals/pause') { when = ''; bad = false; await rpc('goals/resume', args); }
    return send();
  });
  when = 'read';
  const end = await within(over, 40_000, 'the goal works on after Pause'); const asked = r.seen.length;
  assert.deepEqual([said.goal.phase, end.goalPhase], ['paused', 'paused']);
  await wait(1000);
  assert.equal(r.seen.length, asked); assert.equal((await r.bridge.goalState('c')).phase, 'paused');
  bad = true; const cuts = () => r.frames.filter(f => f.noteReason === 'cut').length, before = cuts(), again = r.say('goalCommand', { line: 'resume' });
  while (cuts() === before) await wait(1);
  when = 'begun';
  assert.equal((await pause()).goal.phase, 'paused', 'no "Try again in a moment"');
  assert.equal(when, ''); assert.equal((await within(again, 15_000, 'the goal works on after Pause')).goalPhase, 'paused');
});

test('Pause and complete between two points of a goal hold: no further point begins', live, async t => {
  let answering, creating;
  const r = await rig(t, async (n, body, res) => {
    if (!/QUEUED/.test(textOf(body.messages.at(-1)))) return finishGoal(body, res);
    await answering(); sse(res, piece({ content: 'The answer to it.' }) + piece({}, 'stop'));
  });
  const press = action => r.bridge.goalControl({ chatId: 'c', action }), steps = () => r.bridge.planState('c').steps.map(x => x.state);
  const run = async line => { const from = r.seen.length, over = r.say('goalCommand', { line }); while (r.seen.length === from) await wait(10); r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED please answer' }); return within(over, 40_000, 'the points run on'); };
  await Promise.all([between(r.bridge, async (method, send) => { if (method === 'goals/create' && creating) await creating(); return send(); }), (async () => {
    // While a message is answered between point 1 and 2.
    let said, asked; answering = async () => { assert.equal((await r.bridge.goalState('c')).phase, 'active', 'the page shows Pause'); said = await press('pause'); asked = r.seen.length; };
    let end = await run(POINTS);
    assert.deepEqual([said.goal.phase, end.goalPhase, r.bridge.planState('c').state], ['paused', 'paused', 'paused']);
    assert.deepEqual(steps(), ['done', 'pending', 'pending']); assert.equal(r.seen.length, asked); assert.match(r.text(), /The answer to it\./, 'Pause does not cut the answer to the person');
    // Just as point 3 is made: it is there after Pause, and it rests.
    answering = () => {}; let made = 0; creating = async () => { if (++made === 2) said = await press('pause'); };
    end = await run('resume'); creating = null;
    assert.deepEqual([made, said.goal.phase, end.goalPhase, (await r.bridge.goalState('c')).phase], [2, 'paused', 'paused', 'paused']);
    assert.deepEqual(steps(), ['done', 'done', 'pending']);
    // A new list, called complete by the person after point 1.
    await press('clear'); const from = r.text().length; answering = async () => { said = await press('complete'); await press('pause'); };   // a Pause after it changes nothing
    end = await run(POINTS);
    assert.deepEqual([said.goal.phase, end.goalPhase, r.bridge.planState('c').state], ['complete', 'complete', 'stopped']);
    assert.deepEqual(steps(), ['done', 'pending', 'pending']); assert.doesNotMatch(r.text().slice(from), /every step is done|is paused/);
    // The same just as point 2 is made: nothing is left that stands in the way of a new goal.
    answering = () => {}; made = 0; creating = async () => { if (++made === 2) said = await press('complete'); };
    end = await run(POINTS); creating = null;
    assert.deepEqual([said.goal.phase, end.type, end.message, end.goalPhase, r.bridge.planState('c').state], ['complete', 'done', undefined, 'complete', 'stopped']);
    end = await run('make it work'); assert.equal(end.goalPhase, 'complete', end.message);
  })()]);
});

test('Stop while a queued message is answered after Pause waits for the end of the work', live, async t => {
  const r = await rig(t, (n, body, res) => /hello/.test(textOf(body.messages.at(-1))) ? sse(res, piece({ content: 'Hello.' }) + piece({}, 'stop')) : work(res));
  const over = r.say('goalCommand', { line: 'make it work' });
  while (!r.seen.length || !chat(r.bridge)?.parentOpen) await wait(20);
  await between(r.bridge, async (method, send) => { if (method === 'session/cancel') await wait(700); return send(); });   // a command needs its time to end
  const session = r.bridge.sessionOf('c'); r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED please answer' });
  await r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  while (!/QUEUED/.test(textOf(r.seen.at(-1).body.messages.at(-1))) || !chat(r.bridge)?.parentOpen) await wait(20);
  const stopped = await r.bridge.stop('c'), end = await over;
  assert.deepEqual([stopped.stopped, stopped.reason, end.type], [true, undefined, 'done']);
  assert.equal((await r.say('runTurn', { message: 'hello again' })).type, 'done');
  assert.equal(r.bridge.sessionOf('c'), session, 'the chat keeps its session');
});

for (const begun of [true, false]) test(`a message sent while the end of a goal is told is answered before the turn ends (its round ${begun ? 'has begun' : 'begins later'})`, live, async t => {
  const r = await rig(t, async (n, body, res) => {
    if (!/LATE/.test(textOf(body.messages.at(-1)))) return finishGoal(body, res);
    await wait(1500); sse(res, piece({ content: 'The late answer.' }) + piece({}, 'stop'));
  });
  let sent = null; const over = r.say('goalCommand', { line: 'make it work' });
  await between(r.bridge, async (method, send) => {
    const read = await send();
    if (method === 'goals/get' && chat(r.bridge)?.goalOver && !sent) { sent = r.bridge.steerMessage({ chatId: 'c', text: 'LATE one more thing' }); if (begun) { await sent; while (!chat(r.bridge)?.parentOpen) await wait(5); } }
    return read;
  });
  const end = await over;
  assert.ok(sent); assert.equal(end.type, 'done', end.message);
  assert.match(r.text(), /The late answer./);
});

for (const how of ['the button', 'typed', 'the Harness refuses to end the round once']) test(`Pause in a round that works on after its point was called complete ends that round (${how})`, live, async t => {
  let calls = 0, talk = false;
  const r = await rig(t, (n, body, res) => {
    const last = body.messages.at(-1), over = last.role === 'tool' && /"phase"\s*:\s*"complete"/.test(textOf(last));
    if (talk || !(over || calls)) return finishGoal(body, res);
    return ++calls > 2000 ? sse(res, piece({ content: 'Finished.' }) + piece({}, 'stop')) : call(res, 'write', { file_path: `f${calls}.txt`, content: 'x' });
  });
  const over = r.say('goalCommand', { line: POINTS });
  while (calls < 3) await wait(5);
  assert.equal((await r.bridge.goalState('c')).phase, 'active', 'the page shows Pause'); let refuse = /refuses/.test(how);
  await between(r.bridge, async (method, send) => { if (method === 'session/cancel' && refuse) { refuse = false; throw new Error('busy'); } return send(); });
  if (how === 'typed') await r.bridge.steerMessage({ chatId: 'c', text: '/goal pause' }); else assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused');
  const at = calls, end = await within(over, 15_000, 'the round works on'); assert.ok(!refuse);
  assert.ok(calls - at <= 2, `${calls - at} more requests after Pause`);
  assert.deepEqual([end.type, end.goalPhase, r.bridge.planState('c').state], ['done', 'paused', 'paused']);
  assert.deepEqual(r.bridge.planState('c').steps.map(x => x.state), ['done', 'pending', 'pending'], `after ${calls} calls: ${r.text().slice(-400)} ${r.frames.filter(f => f.type === 'tool').slice(-3).map(f => f.tool.state + ' ' + f.tool.result).join(' | ')}`);
  talk = true; assert.equal((await r.say('goalCommand', { line: 'resume' })).goalPhase, 'complete');
});

test('the second try to end the round of a finished point does not cut the answer to a queued message that began meanwhile', live, async t => {
  let closing = false, end = false, answering = false;
  const r = await rig(t, async (n, body, res) => {
    if (/QUEUED/.test(textOf(body.messages.at(-1)))) { answering = true; await wait(700); return sse(res, piece({ content: 'The answer to it.' }, 'stop')); }
    if (!calledComplete(body.messages.at(-1))) return finishGoal(body, res);
    closing = true; await until(() => end, 'Pause never came'); return sse(res, piece({ content: 'Finished.' }, 'stop'));
  });
  const over = r.say('goalCommand', { line: POINTS }); await until(() => closing, 'the point is never complete'); await until(() => chat(r.bridge)?.step?.complete, 'the bridge does not know it');
  r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED please answer' }); let refused = 0;
  await between(r.bridge, async (method, send) => { if (method !== 'session/cancel' || refused) return send(); refused++; end = true; await until(() => answering, 'no answer'); throw new Error('busy'); });
  assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused');
  assert.equal((await within(over, 20_000, 'the points go on')).goalPhase, 'paused'); assert.equal(refused, 1); assert.match(r.text(), /The answer to it\./);
});

test('the words of a cut call, and only those', () => {
  for (const s of ['Error: tool call aborted', 'Error: tool call aborted before dispatch', 'Error: read aborted: a.txt', 'Error: The request was cancelled.', 'Error: canceled', 'Error: This action was interrupted before execution.', 'Error: Stopped. This step was not done.']) assert.ok(cutCall(s), s);
  for (const s of ['', 'aborted', 'Error: 2 tests failed', 'Error: 2 tests failed\nThe run was aborted', 'The program stopped.\n[exit code: 1]', 'Error: The server stopped']) assert.ok(!cutCall(s), s);
});

test('a call that fails with such a word by itself, while nothing holds, counts as failed', live, async t => {
  let failed = false;
  const r = await rig(t, (n, body, res) => { if (failed) return finishGoal(body, res); failed = true; return call(res, 'read', { file_path: 'aborted/not-there.txt' }); });
  await r.say('goalCommand', { line: POINTS });
  assert.ok(r.seen.some(x => x.body.messages.some(m => m.role === 'tool' && cutCall(textOf(m)))), 'the error has the word');
  assert.match(r.text(), /not accepted\. The last read call failed\./);
});

for (const how of ['Pause', 'Stop']) for (const red of [false, true]) test(red ? `a check that turns red by itself while ${how} holds counts: the point is not done`
  : `${how} while a command runs on after its point was called complete: the point stays done, the cut command is no failed call`, live, async t => {
  let more = false;
  const r = await rig(t, (n, body, res) => {
    if (more || !calledComplete(body.messages.at(-1))) return finishGoal(body, res);
    more = true; return call(res, shell.name, { command: shell.run(red ? shell.red : shell.wait), description: 'more work' });
  });
  const over = r.say('goalCommand', { line: POINTS });
  await until(() => existsSync(join(r.ws, 'busy.txt')), 'the command never ran');
  let slow = red; const asked = r.seen.length;
  await between(r.bridge, async (method, send) => { if (method === 'goals/get' && slow) { slow = false; await until(() => r.seen.length > asked, 'the command never ended', 2800); } return send(); });   // the Harness is slow: the command ends before Pause or Stop reaches it
  if (how === 'Stop') await r.bridge.stop('c'); else assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused');
  const end = await within(over, 15_000, 'the command works on');
  assert.deepEqual([end.goalPhase, r.bridge.planState('c').steps.map(x => x.state)], ['paused', [red ? 'pending' : 'done', 'pending', 'pending']]);
  if (!red) assert.doesNotMatch(r.text(), /not accepted|call failed/);
});

for (const second of [false, true]) test(`Pause while a command runs on after a failed call (${second ? 'the second' : 'the first'} try): the chat names the call that failed, and does not say that it is tried again`, live, async t => {
  let failed = false, more = false, tries = second ? 1 : 0;
  const r = await rig(t, (n, body, res) => {
    if (!failed) { failed = true; return call(res, 'read', { file_path: 'not-there.txt' }); }
    if (more || !calledComplete(body.messages.at(-1))) return finishGoal(body, res);
    if (tries) { tries--; failed = false; return sse(res, piece({ content: 'Finished.' }, 'stop')); }
    more = true; return call(res, shell.name, { command: shell.run(shell.wait), description: 'more work' });
  });
  const over = r.say('goalCommand', { line: POINTS });
  await until(() => existsSync(join(r.ws, 'busy.txt')), 'the command never ran'); const from = r.text().length;
  await r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  assert.equal((await within(over, 15_000, 'the command works on')).goalPhase, 'paused');
  const told = r.text().slice(from); assert.match(told, /not accepted\. The last read call failed\./); assert.doesNotMatch(told, /Trying once more/);
  assert.equal(r.text().match(/\/goal resume/g).length, 1, 'the way on is said once');
  const [point] = r.bridge.planState('c').steps; assert.deepEqual([point.state, !!point.retry], ['pending', second], 'Pause uses up no try and gives none back');
});

test('Pause while the closing words of a goal that is over are written cuts nothing', live, async t => {
  let closing = false, pressed = false;
  const r = await rig(t, async (n, body, res) => {
    if (!calledComplete(body.messages.at(-1))) return finishGoal(body, res);
    res.writeHead(200, { 'content-type': 'text/event-stream' }); res.write(piece({ content: 'These are ' })); closing = true;
    await until(() => pressed, 'Pause never answered'); await wait(300); res.end(piece({ content: 'the closing words.' }) + piece({}, 'stop') + DONE);
  });
  const over = r.say('goalCommand', { line: 'make it work' });
  await until(() => closing, 'the goal is never complete'); await wait(200);
  await r.bridge.goalControl({ chatId: 'c', action: 'pause' }); pressed = true;
  assert.equal((await within(over, 15_000, 'no end')).goalPhase, 'complete'); assert.match(r.text(), /These are the closing words\./);
});

test('Pause at the last point, called complete although its last call failed: active before, paused after, and Resume does it again', live, async t => {
  let closing = null, failed = false;
  const r = await rig(t, async (n, body, res) => {
    const last = body.messages.at(-1), third = /write the third note/.test(textOf(body.messages.findLast(m => m.role === 'user'))) && r.bridge.planState('c').steps[1].state === 'done';
    if (!third || closing === 'over') return finishGoal(body, res);
    if (!failed) { failed = true; return call(res, 'read', { file_path: 'not-there.txt' }); }
    if (!/"phase"\s*:\s*"complete"/.test(textOf(last))) return finishGoal(body, res);
    closing = 'now'; return work(res);
  });
  const over = r.say('goalCommand', { line: POINTS });
  while (!closing) await wait(5);
  assert.equal((await r.bridge.goalState('c')).phase, 'active', 'the point is not accepted: the goal is not over');
  assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused');
  const end = await within(over, 15_000, 'the round works on'); closing = 'over';
  assert.deepEqual([end.goalPhase, r.bridge.planState('c').steps.map(x => x.state)], ['paused', ['done', 'done', 'pending']]);
  assert.equal((await r.say('goalCommand', { line: 'resume' })).goalPhase, 'complete');
});

test('Pause just as the goal of the next point is made says paused, also when it still reads that goal as active', live, async t => {
  const r = await rig(t, (n, body, res) => finishGoal(body, res)), made = Promise.withResolvers(), read = Promise.withResolvers();
  let creates = 0, reads = 0, pressed = null;
  const over = r.say('goalCommand', { line: POINTS });
  await between(r.bridge, async (method, send) => {
    if (method === 'goals/create' && ++creates === 2) {
      pressed = r.bridge.goalControl({ chatId: 'c', action: 'pause' }); await wait(200);   // Pause reads the goal of point 1, which is complete
      const done = await send(); made.resolve(); await read.promise; return done;           // the run learns of the new goal after Pause has read it
    }
    if (method === 'goals/get' && pressed && ++reads === 2) { await made.promise; const goal = await send(); read.resolve(); return goal; }
    return send();
  });
  while (!pressed) await wait(5);
  assert.equal((await pressed).goal.phase, 'paused');
  assert.equal((await within(over, 20_000, 'the points run on')).goalPhase, 'paused');
  assert.equal((await r.bridge.goalState('c')).phase, 'paused');
});

test('a Pause that the Harness refuses says so and asks once: the points go on; "/goal complete" ends a goal that rests', live, async t => {
  let asked = 0, refused = true, free = false;
  const r = await rig(t, async (n, body, res) => { while (!free && !res.destroyed) await wait(20); return finishGoal(body, res); }), press = () => r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  const over = r.say('goalCommand', { line: POINTS });
  await between(r.bridge, async (method, send) => { if (method !== 'goals/pause' || !refused) return send(); asked++; await wait(5); throw new Error('busy'); });
  while (!r.seen.length) await wait(5);
  await within(assert.rejects(press(), /Try again in a moment/), 5000, 'Pause never answers'); assert.equal(asked, 1);
  free = true; assert.equal((await within(over, 40_000, 'the points do not go on')).goalPhase, 'complete');
  assert.deepEqual(r.bridge.planState('c').steps.map(x => x.state), ['done', 'done', 'done']);
  refused = free = false; const from = r.seen.length, plain = r.say('goalCommand', { line: 'make it work' });
  while (r.seen.length === from) await wait(5);
  await press(); await within(plain, 15_000, 'the goal works on after Pause');
  await r.say('goalCommand', { line: 'complete' });
  const [raw] = await Promise.all([r.bridge._debug().rt.gw.rpc('goals/get', { agentId: r.bridge.sessionOf('c') })]);
  assert.equal(raw.phase, 'complete', 'in the Harness too, not only on the page');
});
