// Pause while a helper works or the person writes: after "paused" nothing works for the goal any more, and every message is answered or named.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { POINTS, between, call, calledComplete, chat, finishGoal, live, piece, rig, shell, sse, textOf, until, wait, within, work } from './helpers/stream-rig.mjs';

const NAMED = /Your queued message was not answered\./g;
const forHelper = body => /HELPJOB/.test(textOf(body.messages.find(m => m.role === 'user' && /HELPJOB|write the first note|make it work/.test(textOf(m)))));
/** What came since the last reply of the assistant. */
const fresh = body => body.messages.slice(body.messages.findLastIndex(m => m.role === 'assistant') + 1).map(textOf).join('\n');

/** A goal whose assistant starts a helper that writes until it is stopped. `own` answers first; after `s.pressed` every other request of the assistant is work that nobody wants: it writes a file. */
async function helped(t, own = () => false) {
  const s = { helper: 0, wanted: 40, started: false, waits: false, pressed: false, before: [] };
  const r = s.r = await rig(t, async (n, body, res) => {
    if (await own(body, res, fresh(body))) return;
    if (forHelper(body)) { await wait(100); return ++s.helper > s.wanted ? sse(res, piece({ content: 'Done.' }, 'stop')) : call(res, 'write', { file_path: `h${s.helper}.txt`, content: 'x' }); }
    if (s.pressed) { await wait(300); return call(res, 'write', { file_path: `m${n}.txt`, content: 'x' }); }
    if (s.before.length) return call(res, ...s.before.shift());
    if (!s.started) { s.started = true; return call(res, 'subagent', { description: 'Helper', prompt: 'HELPJOB write files' }); }
    s.waits = true; return s.works ? work(res) : sse(res, piece({ content: 'I wait for it.' }, 'stop'));
  });
  s.files = () => readdirSync(r.ws).filter(f => f.startsWith('m')).length;
  s.go = async () => { s.over = r.say('goalCommand', { line: 'make it work' }); await until(() => s.waits && s.helper >= 2 && chat(r.bridge)?.parentOpen, 'no helper works'); };
  s.pause = async () => { s.pressed = true; assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused'); s.at = s.helper; };
  s.end = async () => {
    const end = await within(s.over, 25_000, 'the chat works on'); await wait(400);
    assert.deepEqual([end.type, end.goalPhase, s.files()], ['done', 'paused', 0], 'nothing is written after "paused"');
  };
  return s;
}
const late = r => r.bridge.steerMessage({ chatId: 'c', text: 'LATE how far are you?' });
const answer = (res, text = 'The late answer.') => sse(res, piece({ content: text }, 'stop'));

for (const cut of [false, true]) test(`a message that the round had in hand as Pause ended it, beside a helper: the report starts no work, the message is answered, and the chat is over soon${cut ? '; one before it, whose answer Pause cut, is named once' : ''}`, live, async t => {
  let asked = 0, first = false;
  const s = await helped(t, async (body, res, news) => {
    if (/LATE/.test(news)) return asked++, answer(res), true;
    if (!/FIRST/.test(news) || s.pressed) return false;
    first = true; while (!res.destroyed) await wait(20); return true;
  }), r = s.r; s.works = !cut; await s.go();
  if (cut) { await r.bridge.steerMessage({ chatId: 'c', text: 'FIRST one thing' }); await until(() => first && chat(r.bridge).asked, 'the first message is not read'); }
  let taken = 0; const sessionId = r.bridge.sessionOf('c');
  await between(r.bridge, async (method, send, rpc) => {
    // What a round has in hand as it ends is gone from the inbox and never comes into the conversation.
    if (method === 'goals/pause') for (const m of (await rpc('session/projections', { request: { sessionId, keys: ['inbox'] } })).values.inbox['next-step']) if (/^steer-/.test(m.source?.rpcId)) { taken++; await rpc('session/updateQueue', { request: { sessionId, itemId: m.id, action: { kind: 'remove' } } }); }
    return send();
  });
  await late(r); await s.pause(); const t0 = Date.now(); await s.end();
  assert.deepEqual([taken, asked, first], [1, 1, cut]); assert.match(r.text(), /The late answer\./); assert.equal(r.text().match(NAMED)?.length ?? 0, cut ? 1 : 0);
  assert.ok(Date.now() - t0 < 8500, `Resume was refused for ${Date.now() - t0} ms`);
  s.pressed = false; const from = r.seen.length, again = r.say('goalCommand', { line: 'resume' }); await until(() => r.seen.length > from, 'no round');
  assert.match(JSON.stringify(r.seen[from].body.messages), /was stopped before it finished/, 'the assistant knows that its helper was stopped');
  await r.bridge.stop('c'); await again;
});

for (const how of ['the answer is over', 'the answer just ends', 'the answer goes on', 'the answer gives that helper more work']) test(`a question that arrives while Pause stops a helper is answered, and the report of that helper starts no work (${how})`, live, async t => {
  const on = how === 'the answer goes on', more = /more work/.test(how); let asked = 0, reader = 0, stopped = '';
  const s = await helped(t, async (body, res, news) => {
    if (forHelper(body) && /READER/.test(JSON.stringify(body.messages.slice(1)))) { await wait(100); reader++; return reader < 4 ? call(res, 'write', { file_path: `r${reader}.txt`, content: 'x' }) : answer(res, 'Read.'), true; }
    // With 900 ms the report comes in the middle of the answer.
    if (/LATE/.test(news)) { asked++; if (how !== 'the answer is over') await wait(900); return on ? call(res, 'subagent', { description: 'Reader', prompt: 'HELPJOB READER' }) : more ? call(res, 'write', { file_path: 'a.txt', content: 'x' }) : answer(res), true; }
    if (more && !stopped && (stopped = /Background subagent ([0-9a-f-]{36}) was stopped/.exec(news)?.[1] ?? '')) return call(res, 'send_message', { agent_id: stopped, message: 'READER' }), true;
    if ((on || more) && asked && body.messages.at(-1).role === 'tool' || /started subagent/i.test(news) && asked) return answer(res, 'A helper reads for you.'), true;
    if ((on || more) && /finished and will do no further work/.test(news)) return answer(res), true;
    return false;
  }), r = s.r;
  await s.go(); let met = false;
  await between(r.bridge, async (method, send) => {
    if (method === 'subagents/interruptByParent' && !met) { met = true; await late(r); await until(() => how === 'the answer is over' ? /The late answer/.test(r.text()) && !chat(r.bridge).parentOpen : asked, 'no answer'); }
    return send();
  });
  await s.pause(); const at = s.helper; await s.end();
  assert.ok(met); assert.equal(asked, 1); assert.match(r.text(), /The late answer\./); assert.doesNotMatch(r.text(), NAMED);
  assert.equal(reader, on || more ? 4 : 0, 'the answer may use a helper'); assert.ok(s.helper - at <= 1); assert.equal(!!stopped, more);
});

test('a message whose answer Pause cuts beside a helper is named, and the report of the helper starts no work', live, async t => {
  let asked = 0; const s = await helped(t, async (body, res, news) => { if (!/LATE/.test(news) || s.pressed) return false; asked++; while (!res.destroyed) await wait(20); return true; }), r = s.r;
  await s.go(); await late(r); await until(() => asked && chat(r.bridge).asked, 'the message is not read');
  await s.pause(); await s.end();
  assert.equal(r.text().match(NAMED)?.length, 1); assert.ok(s.helper - s.at <= 1);
});

for (const how of ['before', 'after']) test(`a message that comes into the conversation right behind the report of a stopped helper, sent ${how} Pause, is answered`, live, async t => {
  let asked = 0; const s = await helped(t, async (body, res, news) => { if (!/LATE/.test(news)) return false; asked++; await wait(300); answer(res); return true; }), r = s.r; s.works = true; await s.go();
  let met = 0; const sessionId = r.bridge.sessionOf('c');
  await between(r.bridge, async (method, send, rpc) => {
    if (method !== 'goals/pause' || met++) return send();
    // The helper ends by itself just before Pause: its report lies in the inbox first, and the round that ends does not read it.
    await rpc('subagents/interruptByParent', { childSessionId: [...chat(r.bridge).children.keys()][0], parentSessionId: sessionId, mode: 'continuable' }); await until(() => [...chat(r.bridge).children.values()][0].noticed, 'no report');
    if (how === 'before') await late(r);
    const done = await send(); if (how === 'after') { await until(() => !chat(r.bridge).parentOpen, 'the round works on'); await late(r); } return done;
  });
  await s.pause(); await s.end();
  assert.ok(met); assert.equal(asked, 1); assert.match(r.text(), /The late answer\./); assert.doesNotMatch(r.text(), NAMED);
});

test('a command that ends while Pause stops a helper starts no work', live, async t => {
  const s = await helped(t), r = s.r; s.before = [[shell.name, { command: shell.wait, description: 'long work', run_in_background: true }]]; await s.go();
  let met = 0; const jobs = [...chat(r.bridge).jobs.keys()], sessionId = r.bridge.sessionOf('c'); assert.equal(jobs.length, 1);
  await between(r.bridge, async (method, send, rpc) => {
    if (method === 'subagents/interruptByParent' && !met++) { await rpc('job/kill', { request: { sessionId, jobId: jobs[0] } }); await until(() => !chat(r.bridge).jobs.size, 'the command works on'); await wait(900); }
    return send();
  });
  await s.pause(); await s.end(); assert.ok(met);
});

test('the end of the round of a report is asked for once when only the answer to that got lost, and not any more when the turn is over', live, async t => {
  for (const over of [false, true]) {
    const s = await helped(t, async (body, res, news) => { if (!/was stopped before it finished/.test(news)) return false; await wait(700); answer(res, 'It was stopped.'); return true; }), r = s.r; await s.go(); let cancels = 0;
    await between(r.bridge, async (method, send) => {
      if (method !== 'session/cancel' || cancels++) return send();
      if (over) void chat(r.bridge).finish(null); else { await send(); await until(() => !chat(r.bridge).parentOpen, 'the round works on'); }
      throw new Error('timeout');
    });
    await s.pause(); await s.end(); assert.equal(cancels, 1, over ? 'a new turn may have begun: its round is not ended' : 'the round is over');
  }
});

for (const method of ['subagents/interruptByParent', 'session/cancel']) test(`the Harness refuses ${method} once at Pause: asked again, and nothing works on`, live, async t => {
  const s = await helped(t), r = s.r; await s.go(); let refused = 0;
  await between(r.bridge, async (m, send) => { if (m === method && !refused) { refused++; throw new Error('busy'); } return send(); });
  await s.pause(); await s.end();
  assert.equal(refused, 1); assert.ok(s.helper - s.at <= 1, `${s.helper - s.at} more steps of the helper`);
});

test('the second try to end the round of a report does not cut the answer to a question that came meanwhile', live, async t => {
  let asked = 0, sent = false;
  const s = await helped(t, async (body, res, news) => {
    if (/LATE/.test(news)) { asked++; await wait(600); answer(res); return true; }
    if (!/was stopped before it finished/.test(news)) return false;
    await until(() => sent, 'the end of its round was not refused'); answer(res, 'It was stopped.'); return true;   // the round of the report goes on by one step, because the Harness refused
  }), r = s.r;
  await s.go(); let refused = 0;
  await between(r.bridge, async (method, send) => {
    if (method === 'session/cancel' && !refused) { refused++; await late(r); sent = true; await until(() => asked, 'the question is not read'); await wait(100); throw new Error('busy'); }
    return send();
  });
  await s.pause(); await s.end();
  assert.deepEqual([refused, asked], [1, 1]); assert.match(r.text(), /The late answer\./);
});

for (const how of ['a new helper', 'a helper that gets more work', 'a helper that gets more work before its report is read']) test(`${how} that the bridge hears of only after Pause is stopped too, and its report starts no work`, live, async t => {
  let first = '', more = false;
  const s = await helped(t, async (body, res, news) => {
    if (/hello/.test(news)) return answer(res, 'Hello.'), true;
    if (how === 'a new helper' || forHelper(body)) return false;
    const id = /Background subagent ([0-9a-f-]{36}) finished/.exec(news)?.[1];
    if (!id || more) return false;
    first = id; more = true; s.wanted = 99; return call(res, 'send_message', { agent_id: id, message: 'More work.' }), true;
  }), r = s.r;
  await r.say('runTurn', { message: 'hello' });   // the Harness runs: its streams can be held back
  const gw = r.bridge._debug().rt.gw, open = gw.openStream.bind(gw), early = /before/.test(how), theirs = []; let held = null, done = false, over = false;   // theirs: the second work of the helper, in its own stream
  const starts = e => early ? e?.type === 'agent/inbox/spliced' && /Background subagent/.test(JSON.stringify(e.data)) : how === 'a new helper' ? e?.type === 'subagent/catalog' : e?.type === 'tool/call' && e.data.name === 'send_message';
  gw.openStream = (method, args, on) => open(method, args, { ...on, onItem: item => {
    if (args.request?.address?.kind !== 'session') { if (early && over && !done) theirs.push(() => on.onItem(item)); else on.onItem(item); over ||= item.event?.type === 'turn/end'; return; }
    if (!held && !done && starts(item.event)) held = [];
    if (held) held.push(() => on.onItem(item)); else on.onItem(item);
  } });
  if (how !== 'a new helper') s.wanted = 1;
  s.over = r.say('goalCommand', { line: 'make it work' });
  await until(() => held && s.helper >= (how === 'a new helper' ? 2 : 4), 'no helper works');
  await s.pause(); done = true; const all = [...theirs, ...held]; held = null; for (const go of all) go();
  await s.end();
  assert.ok(s.helper - s.at <= 2, `${s.helper - s.at} more steps of the helper after Pause`); assert.equal(!!first, how !== 'a new helper');
});

test('a new helper that the bridge hears of only after Stop is stopped too', live, async t => {
  const s = await helped(t, async (body, res, news) => /hello/.test(news) ? (answer(res, 'Hello.'), true) : false), r = s.r;
  await r.say('runTurn', { message: 'hello' });   // the Harness runs: its streams can be held back
  const gw = r.bridge._debug().rt.gw, open = gw.openStream.bind(gw); let held = null, done = false, cancelled = false;
  gw.openStream = (method, args, on) => open(method, args, { ...on, onItem: item => { if (!done && args.request?.address?.kind === 'session' && item.event?.type === 'subagent/catalog') held ??= []; if (held && args.request?.address?.kind === 'session') held.push(() => on.onItem(item)); else on.onItem(item); } });
  s.over = r.say('goalCommand', { line: 'make it work' }); await until(() => held && s.helper >= 2, 'no helper works');
  await between(r.bridge, async (method, send) => { const got = await send(); if (method === 'session/cancel') cancelled = true; return got; });
  const stopped = r.bridge.stop('c'); await until(() => cancelled, 'Stop ends nothing'); await wait(100); done = true; const all = held; held = null, all.forEach(go => go()); const at = s.helper;
  assert.equal((await within(stopped, 15_000, 'Stop waits for the helper')).stopped, true); await s.over; await wait(500); assert.ok(s.helper - at <= 2, `${s.helper - at} more steps of the helper after Stop`);
});

test('Pause at any moment beside a helper and a message: nothing is written after "paused", and each message is answered or named', { ...live, timeout: 110_000 }, async t => {
  let state = 'idle', h = 0, steps = 0, extra = 0;
  const r = await rig(t, async (n, body, res) => {
    const news = fresh(body);
    if (forHelper(body)) { await wait(100); return call(res, 'write', { file_path: `h${++h}.txt`, content: 'x' }); }
    if (/LATE/.test(news)) { await wait(200); return answer(res); }
    if (state === 'start') { state = 'works'; return call(res, 'subagent', { description: 'Helper', prompt: 'HELPJOB write files' }); }
    if (state === 'paused') return call(res, 'write', { file_path: `m${++extra}.txt`, content: 'x' });   // at once
    if (n % 3) return call(res, 'write', { file_path: `s${++steps}.txt`, content: 'x' });
    return sse(res, piece({ content: 'I wait for it.' }, 'stop'));
  });
  const files = () => readdirSync(r.ws).filter(f => f.startsWith('m')).length;
  let seed = Number(process.env.STREAM_SEED) || Date.now() % 1e6, rounds = 0; const from = seed, random = n => (seed = (seed * 48271) % 2147483647) % n;
  for (const last = Date.now() + (Number(process.env.STREAM_MS) || 35_000); Date.now() < last; rounds++) {
    state = 'start'; const h0 = h, over = r.say('goalCommand', { line: rounds ? 'resume' : 'make it work' }), what = random(4), gap = random(what === 3 ? 60 : 400);
    await until(() => h > h0 + 1 && state === 'works' && chat(r.bridge)?.goalRun, 'no helper works'); await wait(random(150));
    const at = r.text().length, m0 = files(), pause = async () => { state = 'paused'; assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused'); };
    if (what === 1 || what === 2) { if (what === 1) await late(r); else r.bridge.queueMessage({ chatId: 'c', text: 'LATE and queued' }); await wait(gap); await pause(); }
    else { await pause(); if (what === 3) { await wait(gap); try { await late(r); } catch { /* over already */ } } }
    const end = await within(over, 25_000, 'the chat works on'); await wait(150);
    const told = r.text().slice(at), why = `seed ${from}, round ${rounds}, ${['no message', 'sent', 'queued', 'sent after Pause'][what]}, ${gap} ms`;
    assert.deepEqual([end.goalPhase, files() - m0], ['paused', 0], why);
    if (what === 1 || what === 2) assert.match(told, /The late answer\.|not answered/, why);
  }
  t.diagnostic(`${rounds} rounds, seed ${from}`);
  assert.ok(rounds >= 3);
});

for (const open of [true, false]) test(`Pause while a helper works (${open ? 'the goal is open' : 'its point was called complete'}): the helper ends too, and its report starts no work`, live, async t => {
  let helper = 0, main = 0, asked = false, waits = false, pressed = false, back = false, reads = 0;
  const r = await rig(t, async (n, body, res) => {
    const last = textOf(body.messages.at(-1));
    if (forHelper(body)) { await wait(200); return ++helper > 40 ? sse(res, piece({ content: 'Done.' }, 'stop')) : call(res, 'write', { file_path: `h${helper}.txt`, content: 'x' }); }
    if (back) return finishGoal(body, res);
    if (/QUEUED/.test(last)) return call(res, 'subagent', { description: 'Reader', prompt: 'HELPJOB' });
    if (/finished and will do no further work|It cannot receive follow-up/.test(last)) { reads++; return sse(res, piece({ content: 'The helper of the answer is done.' }, 'stop')); }
    if (pressed && !/started subagent/i.test(last)) { await wait(300); if (!res.destroyed) main++; return call(res, 'write', { file_path: `m${main}.txt`, content: 'x' }); }
    if (!asked) { asked = true; return call(res, 'subagent', { description: 'Helper', prompt: 'HELPJOB write files' }); }
    if (!open && !calledComplete(body.messages.at(-1))) return finishGoal(body, res);
    waits = true; return sse(res, piece({ content: 'I wait for it.' }, 'stop'));
  });
  const over = r.say('goalCommand', { line: POINTS });
  await until(() => waits && helper >= 3 && chat(r.bridge).parentOpen === open, 'no helper works');   // a goal round waits for its helper, a finished point does not
  if (open) r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED please answer with a helper' });
  const order = []; let done = false;
  await between(r.bridge, async (method, send) => { if (done || !['session/cancel', 'subagents/interruptByParent'].includes(method)) return send(); order.push(method); if (method === 'session/cancel') await wait(300); const got = await send(); order.push('over'); return got; });
  pressed = true; assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused'); done = true;
  if (!open) assert.deepEqual(order.slice(0, 3), ['session/cancel', 'over', 'subagents/interruptByParent'], 'first the round, then the helper: a cancel after it could swallow the report');
  const at = helper; helper = open ? 38 : helper;   // the helper of the answer needs two more steps
  const end = await within(over, 20_000, 'the helper works on');
  assert.ok(open || helper - at <= 1, `${helper - at} more steps of the helper after Pause`);
  assert.deepEqual([main, end.goalPhase], [0, 'paused']);
  if (open) { assert.equal(helper, 41, 'the helper of the answer is not stopped'); assert.equal(reads, 1); assert.match(r.text(), /The helper of the answer is done\./); }
  assert.deepEqual(r.bridge.planState('c').steps.map(x => x.state), [open ? 'pending' : 'done', 'pending', 'pending']);
  back = true; const from = r.seen.length; assert.equal((await r.say('goalCommand', { line: 'resume' })).goalPhase, 'complete');
  assert.match(JSON.stringify(r.seen[from].body.messages), /was stopped before it finished/, 'the assistant knows that its helper was stopped');
});

for (const how of ['the goal is open', 'its point was called complete', 'the round had it in hand', 'the Harness takes it slowly', 'then Stop']) test(`a message sent into the round just before Pause is answered once, and the chat ends (${how})`, live, async t => {
  let calls = 0; const open = how !== 'its point was called complete', lost = how === 'the round had it in hand', slow = how === 'the Harness takes it slowly', stop = how === 'then Stop'; let hook = null;
  const r = await rig(t, async (n, body, res) => {
    if (/QUEUED/.test(textOf(body.messages.at(-1)))) return sse(res, piece({ content: 'The queued answer.' }, 'stop'));
    if (body.messages.slice(-3).some(m => m.role === 'user' && /LATE/.test(textOf(m)))) return sse(res, piece({ content: 'The late answer.' }, 'stop'));
    if (!open && !calls && !calledComplete(body.messages.at(-1))) return finishGoal(body, res);
    if (++calls === 1) return call(res, 'write', { file_path: 'a.txt', content: 'x' });
    return work(res);
  });
  const over = r.say('goalCommand', { line: open ? 'make it work' : POINTS });
  await until(() => calls === 2 && chat(r.bridge)?.parentOpen, 'no work'); await wait(200);
  if (open && !lost) r.bridge.queueMessage({ chatId: 'c', text: 'QUEUED before it' });
  await between(r.bridge, (method, send, rpc) => hook ? hook(method, send, rpc) : send());
  if (slow) hook = async (method, send) => { const got = await send(); if (method === 'session/prompt') { hook = null; await wait(1500); } return got; };   // it lies in the inbox, and the bridge does not know it yet
  const sent = r.bridge.steerMessage({ chatId: 'c', text: 'LATE one more thing' }); if (slow) await wait(300); else await sent;
  if (lost) { hook = async (method, send, rpc) => { if (method === 'goals/pause') { const sessionId = r.bridge.sessionOf('c'); for (const m of (await rpc('session/projections', { request: { sessionId, keys: ['inbox'] } })).values.inbox['next-step']) await rpc('session/updateQueue', { request: { sessionId, itemId: m.id, action: { kind: 'remove' } } }); } return send(); }; const many = setInterval(() => chat(r.bridge)?.rearm(), 5); t.after(() => clearInterval(many)); }   // taken out of the inbox as the round ended, and never read; the end is looked at again and again
  if (stop) hook = async (method, send) => { if (method === 'session/projections') { hook = null; const stopped = r.bridge.stop('c'); await wait(100); void stopped; } return send(); };   // pressed while the message is taken back
  assert.equal((await r.bridge.goalControl({ chatId: 'c', action: 'pause' })).goal.phase, 'paused');
  const end = await within(over, 15_000, 'the chat shows work for ever');
  assert.deepEqual([end.type, end.goalPhase], ['done', 'paused']);
  if (stop) { await wait(1000); assert.ok(!hook, 'Stop was pressed'); assert.ok(!r.seen.some(x => /LATE|QUEUED/.test(textOf(x.body.messages.at(-1)))), 'after Stop nothing is answered'); return; }
  assert.equal(r.seen.filter(x => /LATE/.test(JSON.stringify(x.body.messages.slice(-3))) && !/QUEUED/.test(textOf(x.body.messages.at(-1)))).length, 1);
  assert.match(r.text(), /The late answer\./); assert.doesNotMatch(r.text(), NAMED);
  if (open && !lost) assert.ok(r.text().indexOf('The late answer.') < r.text().indexOf('The queued answer.'), 'what was sent into the round comes before what waits');
  assert.equal(r.frames.filter(f => ['agent-follow-up', 'queued-message'].includes(f.type) && f.state !== 'queued' && /LATE/.test(f.message.text)).length, 1, 'shown once');
});

test('a message that the Harness has taken, of which the bridge hears late, is asked once', live, async t => {
  let asked = 0, held = null;
  const r = await rig(t, async (n, body, res) => { if (/LATE/.test(fresh(body))) { asked++; await wait(300); return answer(res); } if (/hello/.test(fresh(body))) return answer(res, 'Hello.'); return work(res); });
  await r.say('runTurn', { message: 'hello' });   // the Harness runs: its streams can be held back
  const gw = r.bridge._debug().rt.gw, open = gw.openStream.bind(gw); let sends = 0;
  gw.openStream = (method, args, on) => open(method, args, { ...on, onItem: item => { if (held && args.request?.address?.kind === 'session') held.push(() => on.onItem(item)); else on.onItem(item); } });
  const from = r.seen.length, over = r.say('goalCommand', { line: 'make it work' }); await until(() => r.seen.length > from && chat(r.bridge)?.parentOpen, 'no work');
  await between(r.bridge, async (method, send) => {
    const got = await send(); if (method === 'session/prompt') sends++;
    if (method === 'goals/pause' && !held) { await until(() => !chat(r.bridge).parentOpen, 'the round works on'); held = []; await late(r); setTimeout(() => { const all = held; held = null; for (const go of all) go(); }, 3000); }
    return got;
  });
  await r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  assert.equal((await within(over, 20_000, 'the chat works on')).goalPhase, 'paused'); assert.deepEqual([sends, asked], [2, 1], 'sent again, and read once');
  assert.match(r.text(), /The late answer\./); assert.doesNotMatch(r.text(), NAMED);
});

for (const how of ['before its first word', 'in its first words', 'in its first call', 'after an answer that goes on to work', 'after it was carried out without a word']) test(`a message whose answer Pause cuts ${how} is ${/after/.test(how) ? 'answered: the chat says nothing more' : 'named'}`, live, async t => {
  let asked = 0;
  const r = await rig(t, async (n, body, res) => {
    if (asked === 2) return work(res);
    if (!asked && !/LATE/.test(JSON.stringify(body.messages.slice(-3)))) { await wait(150); return call(res, 'write', { file_path: `s${n}.txt`, content: 'x' }); }
    asked = 1;
    if (/first call/.test(how)) return call(res, shell.name, { command: shell.run(shell.wait), description: 'long work' });
    if (/without/.test(how)) { asked = 2; return call(res, 'write', { file_path: 'a.txt', content: 'x' }); }
    if (/after/.test(how)) { asked = 2; return sse(res, piece({ content: 'The late answer.', tool_calls: [{ index: 0, id: 'k1', type: 'function', function: { name: 'write', arguments: '{"file_path":"a.txt","content":"x"}' } }] }) + piece({}, 'tool_calls')); }
    if (/words/.test(how)) { res.writeHead(200, { 'content-type': 'text/event-stream' }); res.write(piece({ content: 'The la' })); }
    while (!res.destroyed) await wait(20);
  });
  const over = r.say('goalCommand', { line: 'make it work' }); await until(() => r.seen.length > 1, 'no work');
  await r.bridge.steerMessage({ chatId: 'c', text: 'LATE one more thing' }); await until(() => /after/.test(how) ? asked === 2 && existsSync(join(r.ws, 'a.txt')) : asked && (!/call/.test(how) || existsSync(join(r.ws, 'busy.txt'))), 'the message is not read'); await wait(200);
  await r.bridge.goalControl({ chatId: 'c', action: 'pause' });
  assert.equal((await within(over, 15_000, 'the chat shows work for ever')).goalPhase, 'paused');
  assert.equal((r.text().match(/Your queued message was not answered\./g) ?? []).length, /after/.test(how) ? 0 : 1);
});
