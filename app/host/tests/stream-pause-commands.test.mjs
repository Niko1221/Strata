// Pause while a command of the goal runs in the background: its end starts no work, also when a message of the person is answered meanwhile. The end of a command that the answer started is read.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { POINTS, between, call, chat, finishGoal, live, piece, rig, shell, sse, textOf, until, wait, within, work } from './helpers/stream-rig.mjs';

const NAMED = /Your queued message was not answered\./;
/** What came since the last reply of the assistant. */
const fresh = body => body.messages.slice(body.messages.findLastIndex(m => m.role === 'assistant') + 1).map(textOf).join('\n');
const answer = (res, text) => sse(res, piece({ content: text }, 'stop'));
const background = (res, command) => call(res, shell.name, { command, description: 'long work', run_in_background: true });
const pause = r => r.bridge.goalControl({ chatId: 'c', action: 'pause' });
const files = r => readdirSync(r.ws).filter(f => f.startsWith('m')).length;
/** The command ends by itself now; its notice lies in the conversation or in the inbox. */
async function endJob(r, id) { await r.bridge._debug().rt.gw.rpc('job/kill', { request: { sessionId: r.bridge.sessionOf('c'), jobId: id } }); await until(() => !chat(r.bridge)?.jobs.has(id), 'the command works on'); await wait(300); }

for (const how of ['it waited in the queue', 'it is sent after Pause', 'Pause comes while it is answered between two points', 'an earlier answer started it']) test(`a command of the goal that ends while a message is answered after Pause starts no work (${how})`, live, async t => {
  const points = /points/.test(how), earlier = /earlier/.test(how); let job = '', pressed = false, asked = 0, works = 0, m = 0, told = false;
  const r = await rig(t, async (n, body, res) => {
    if (/LATE/.test(fresh(body))) { asked++; if (points) { assert.equal((await pause(r)).goal.phase, 'paused'); pressed = true; } await endJob(r, job); return answer(res, 'The late answer.'); }
    if (pressed) { await wait(100); return ++m > 5 ? answer(res, 'Went on.') : call(res, 'write', { file_path: `m${m}.txt`, content: 'x' }); }
    if (/FIRST/.test(fresh(body))) { job = 'starts'; return background(res, shell.wait); }
    if (!job && !earlier) { job = 'starts'; return background(res, shell.wait); }
    if (earlier && job && !told) { told = true; return answer(res, 'It runs.'); }
    if (points || earlier && !told) { works++; return finishGoal(body, res); }
    await wait(150); works++; return call(res, 'write', { file_path: `s${n}.txt`, content: 'x' });
  });
  const over = r.say('goalCommand', { line: points || earlier ? POINTS : 'make it work' }); if (earlier) { await until(() => r.seen.length, 'no work'); r.bridge.queueMessage({ chatId: 'c', text: 'FIRST start the tests' }); await until(() => told, 'no answer'); works = 0; }
  await until(() => works && chat(r.bridge)?.jobs.size, 'no work'); [job] = chat(r.bridge).jobs.keys();
  if (/queue|points|earlier/.test(how)) r.bridge.queueMessage({ chatId: 'c', text: 'LATE how far are you?' });
  else await between(r.bridge, async (method, send) => { const got = await send(); if (method === 'goals/pause' && !asked) { await until(() => !chat(r.bridge).parentOpen, 'the round works on'); await r.bridge.steerMessage({ chatId: 'c', text: 'LATE how far are you?' }); } return got; });
  if (!points) { pressed = true; assert.equal((await pause(r)).goal.phase, 'paused'); }
  const end = await within(over, 25_000, 'the chat works on'); await wait(400);
  assert.deepEqual([end.type, end.goalPhase, asked, files(r)], ['done', 'paused', 1, 0], 'nothing is written after "paused"');
  assert.match(r.text(), /The late answer\./); assert.doesNotMatch(r.text(), NAMED);
  pressed = false; const from = r.seen.length, again = r.say('goalCommand', { line: 'resume' }); await until(() => r.seen.length > from, 'no round');
  assert.match(JSON.stringify(r.seen[from].body.messages), new RegExp(`background job ${job} `), 'Resume tells the end of the command');
  await r.bridge.stop('c'); await again;
});

for (const how of ['before the answer', 'in the answer, before it starts', 'while it runs']) test(`the end of a command that the answer to a message started is read, although the goal is paused (Pause ${how})`, live, async t => {
  const later = /while/.test(how), points = how !== 'before the answer'; let asked = false, read = 0, done = false, started = false;
  const r = await rig(t, async (n, body, res) => {
    const news = fresh(body);
    if (/LATE/.test(news)) { asked = true; if (points && !later) await pause(r); return background(res, shell.red); }
    if (asked && /^background job/m.test(news)) { await wait(600); if (!res.destroyed) read++; return answer(res, 'The end of my command.'); }
    if (asked) { await until(() => started ||= chat(r.bridge)?.jobs.size > 0 || /exit code/.test(news), 'no command'); if (later && !done) { done = true; await pause(r); } await until(() => started && !chat(r.bridge).jobs.size, 'the command works on'); await wait(300); return answer(res, 'It runs.'); }
    return points ? finishGoal(body, res) : work(res);
  });
  const over = r.say('goalCommand', { line: points ? POINTS : 'make it work' }); await until(() => r.seen.length && chat(r.bridge)?.parentOpen, 'no work');
  r.bridge.queueMessage({ chatId: 'c', text: 'LATE run the tests' }); if (!points) await pause(r);
  assert.equal((await within(over, 25_000, 'no end')).goalPhase, 'paused'); assert.equal(read, 1); assert.match(r.text(), /The end of my command\./);
});

for (const what of ['a command', 'a command that begins after Pause was pressed and', 'a helper']) test(`${what} that ends by itself while the Harness pauses the goal starts no work`, live, async t => {
  const helper = what === 'a helper', begins = /begins/.test(what); let started = false, pressed = false, end = false, ready = false, m = 0, waits = false;
  const r = await rig(t, async (n, body, res) => {
    if (/HELPJOB/.test(textOf(body.messages.find(x => x.role === 'user' && /HELPJOB|make it work/.test(textOf(x)))))) { ready = true; await until(() => end || res.destroyed, 'never'); return answer(res, 'Done.'); }
    if (pressed && !(begins && !started)) return ++m > 5 ? answer(res, 'Went on.') : call(res, 'write', { file_path: `m${m}.txt`, content: 'x' });
    if (begins && !pressed) { waits = true; await until(() => pressed, 'never'); }
    if (!started) { started = true; return helper ? call(res, 'subagent', { description: 'Helper', prompt: 'HELPJOB read' }) : background(res, shell.wait); }
    waits = true; return helper ? answer(res, 'I wait for it.') : work(res);
  });
  const over = r.say('goalCommand', { line: 'make it work' }); await until(() => waits && (helper ? ready : begins || chat(r.bridge)?.jobs.size), 'no work'); await wait(200);
  let met = 0; await between(r.bridge, async (method, send) => {
    if (begins && method === 'goals/pause' && !met) await until(() => chat(r.bridge)?.jobs.size, 'no command');
    const got = await send(); if (method !== 'goals/pause' || met++) return got;
    if (helper) { end = true; await until(() => [...chat(r.bridge).children.values()][0].noticed, 'no report'); } else await endJob(r, [...chat(r.bridge).jobs.keys()][0]);
    await wait(300); return got;   // the answer to goals/pause is slow, as on a busy computer
  });
  pressed = true; assert.equal((await pause(r)).goal.phase, 'paused');
  assert.equal((await within(over, 20_000, 'the chat works on')).goalPhase, 'paused'); await wait(300);
  assert.ok(met); assert.equal(files(r), 0, 'nothing is written after "paused"');
});

test('a Pause that the Harness refuses leaves no mark: the ends of a command and of a helper are read as before', live, async t => {
  let helper = false, job = false, end = false, waits = 0; const read = new Set();
  const r = await rig(t, async (n, body, res) => {
    if (/HELPJOB/.test(textOf(body.messages.find(x => x.role === 'user' && /HELPJOB|make it work/.test(textOf(x)))))) { await until(() => end || res.destroyed, 'never'); return answer(res, 'Done.'); }
    if (!job) { job = true; return background(res, shell.wait); }
    if (!helper) { helper = true; return call(res, 'subagent', { description: 'Helper', prompt: 'HELPJOB read' }); }
    const news = fresh(body); if (/^background job/m.test(news)) read.add('command'); if (/Background subagent \S+ finished/.test(news)) read.add('helper');
    if (read.size === 2) return finishGoal(body, res);
    waits++; return answer(res, 'I wait for it.');
  });
  const over = r.say('goalCommand', { line: 'make it work' }); await until(() => waits && chat(r.bridge)?.jobs.size && chat(r.bridge).children.size, 'no work');
  let refused = 0, cancels = 0; await between(r.bridge, async (method, send) => { if (method === 'session/cancel') cancels++; if (method === 'goals/pause' && !refused++) throw new Error('busy'); return send(); });
  await assert.rejects(pause(r), /Try again in a moment/);
  await endJob(r, [...chat(r.bridge).jobs.keys()][0]); end = true;
  assert.equal((await within(over, 40_000, 'the goal does not go on')).goalPhase, 'complete'); assert.deepEqual([refused, cancels, read.size], [1, 0, 2]);
});

test('Pause of a goal that rests, pressed while an ordinary message is answered, changes nothing in that answer', live, async t => {
  let stage = 'goal', asked = 0, read = 0;
  const r = await rig(t, async (n, body, res) => {
    const news = fresh(body);
    if (stage === 'goal') return work(res);
    if (/LATE/.test(news)) { asked++; return answer(res, 'The late answer.'); }
    if (/^background job/m.test(news)) { read++; return answer(res, 'The end of the command.'); }
    if (stage === 'chat') { stage = 'command'; return background(res, shell.wait); }
    await until(() => stage === 'ended' || res.destroyed, 'the command works on'); return answer(res, 'It runs.');
  });
  const goal = r.say('goalCommand', { line: 'make it work' }); await until(() => r.seen.length && chat(r.bridge)?.parentOpen, 'no work'); await pause(r); await within(goal, 15_000, 'the goal works on');
  const gw = r.bridge._debug().rt.gw, open = gw.openStream.bind(gw); let held = null, sent = null;
  gw.openStream = (method, args, on) => open(method, args, { ...on, onItem: item => { if (held && args.request?.address?.kind === 'session') held.push(() => on.onItem(item)); else on.onItem(item); } });
  stage = 'chat'; const over = r.say('runTurn', { message: 'hello' }); await until(() => stage === 'command' && chat(r.bridge)?.jobs.size, 'no command');
  await pause(r); await endJob(r, [...chat(r.bridge).jobs.keys()][0]); stage = 'ended'; await until(() => read, 'the end of the command is not read');
  // A message at the end of the answer, whose events come late: it is not taken for one that a cut round had in hand.
  await between(r.bridge, async (method, send) => {
    const got = await send();
    if (method === 'goals/get' && !sent && !chat(r.bridge)?.parentOpen) { held = []; sent = r.bridge.steerMessage({ chatId: 'c', text: 'LATE one more thing' }); await sent; setTimeout(() => { const all = held; held = null; for (const go of all) go(); }, 2500); }
    return got;
  });
  const end = await within(over, 25_000, 'no end'); assert.ok(sent);
  assert.deepEqual([end.type, asked, read], ['done', 1, 1]); assert.match(r.text(), /The end of the command\./); assert.match(r.text(), /The late answer\./); assert.doesNotMatch(r.text(), NAMED);
});
