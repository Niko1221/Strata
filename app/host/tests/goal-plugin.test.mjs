// What the model meets inside one goal session, in the stand-in of goal-plugin-rig.mjs.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, parse } from 'node:path';
import { facts, fin, green, rig, sh, told, w, wire } from './goal-plugin-rig.mjs';
import { paths, stopKind, SWITCH, TOOLS } from '../server/agent/plugins/strata-goal.mjs';
import { TOOL_GROUPS } from '../server/agent/tools-catalog.mjs';

const read = { call: 'read', args: {} };
test('red, edit, green, finish: the start is saved first, the end before the goal is closed; the model reads little', async t => {
  const H = rig(t); await H.set(); wire.host = c => { if (c === 'end') assert.equal(H.goal.phase, 'active', 'on the disk first'); }; const r = await H.play(H.list(sh('dir'), green(w()), fin()));
  assert.equal(H.goal.phase, 'complete'); assert.deepEqual([r.label, r.files, r.note], ['look', ['a.js'], 'It works now.']); assert.match(r.why, /failed and passes now/); assert.equal(told.filter(x => x[0] !== 'gate')[0][0], 'start'); assert.equal(facts('start')[0].before.state, 'failed');
  assert.match(H.seen[0], /^Goal: Repair a\.js[\s\S]*It fails now[\s\S]*TypeError: x is 1[\s\S]*You have 40 steps/); assert.match(H.results[1], /^ran\nThe check passes now/); assert.equal(H.limit, 20_000, 'a quarter of what the session may write'); assert.deepEqual(H.restricted, TOOLS); assert.equal(H.seen.length, 1); assert.ok(H.seen[0].length < 1200, String(H.seen[0].length));
  assert.equal(await H.tools.get('finish').execute({ result: 'done' }, { agent: H.agent }), 'The goal has ended. Nothing more is changed.');
});
test('a check runs once for one state of the files', async t => { const H = rig(t); await H.set(); await H.play(H.list(green(w()), fin())); assert.equal(H.ran.length, 2, 'start and edit; finish asks nothing new'); });
test('a slow check runs at the start and for a claim, not after edits and not at a plain reply', async t => {
  const real = Date.now; let skew = 0; Date.now = () => real() + skew; t.after(() => { Date.now = real; }); const H = rig(t); H.onCheck = () => { skew += 6000; }; await H.set(); const seen = [], at = x => H => { seen.push(H.ran.length); return x; };
  const list = [at(w()), at(w('b.js')), at(sh('dir')), at(green(w('c.js'))), at(fin())]; let i = 0; await H.play(h => list[i++](h)); assert.deepEqual(seen, [1, 1, 1, 1, 1]); assert.equal(H.ran.length, 2); assert.equal(H.goal.phase, 'complete');
});
test('a finish is refused with the failure; the same three times ends it; nothing done in between is said', async t => {
  const H = rig(t); await H.set(); const r = await H.play(H.list(w(), fin(), fin(), fin())); assert.equal(H.goal.blockedReason.code, 'same-failure'); assert.match(H.results[1], /Not done yet[\s\S]*x is 1/); assert.match(H.results[2], /You changed nothing since/); assert.equal(H.results[3], 'The goal has ended.'); assert.equal(r.code, 'same-failure');
  assert.deepEqual(facts('claim').map(Boolean), [true, false, true, false, true, false]);
});
test('the person puts right what the check of a claim found: the next finish asks the check again and tells no old failure', async t => {
  const H = rig(t); await H.set(); await H.play(H.list(w(), fin(), green(read), fin())); assert.match(H.results[1], /Not done yet/); assert.equal(H.results[3], 'The goal has ended.'); assert.equal(H.goal.phase, 'complete');
});
test('finish: a wrong word, stuck without a try, stuck after one', async t => {
  const H = rig(t); await H.set(); const r = await H.play(H.list(fin('perhaps'), fin('stuck'), fin('stuck', 'I need the key of the shop.'))); assert.match(H.results[0], /must be "done" or "stuck"/); assert.match(H.results[1], /Try one way first/); assert.deepEqual([r.code, r.note], ['stuck', 'I need the key of the shop.']);
});
test('no file changed: asked once, then it is an answer with the words of the model', async t => {
  const H = rig(t, { check: null }); await H.set(); const r = await H.play(H.list({ call: 'read', args: {} }, { text: 'The port is 8080.' }, { text: 'DONE' }, { text: 'DONE' })); assert.equal(H.goal.phase, 'complete'); assert.deepEqual([r.label, r.note], ['answer', 'The port is 8080.']); assert.match(H.seen.at(-1), /No file was changed/);
});

test('the seven kinds of a reply without a call', () => {
  const k = (text, more) => stopKind({ message: { content: text ? [{ type: 'text', text }] : [] }, ...more }, ['write', 'finish']).kind;
  assert.equal(k('x', { stream: [{ chunk: { type: 'finish', reason: { kind: 'max-tokens' } } }] }), 'cut'); assert.equal(k(''), 'empty'); for (const x of ['DONE', 'Done.', '**done**']) assert.equal(k(x), 'done', x); assert.equal(k('Shall I go on?'), 'question'); assert.equal(k('好吗？'), 'question'); assert.equal(k('I have repaired it.'), 'words');
  for (const x of ['<tool_call>{"name": "write", "arguments": {}}</tool_call>', '<function=write>', '<invoke name="write">', '[write(file_path="a")]', '{"name":"finish"}']) assert.equal(k(x), 'call', x); assert.equal(k('I will write the file and finish.'), 'words'); assert.equal(k('It is not done yet, I go on'), 'words'); for (const x of ['The menu is NOT DONE.', 'NOT YET DONE', 'Die Seite ist noch nicht DONE', 'Next I write page 2, then I am DONE', 'All is well. DONE.']) assert.equal(k(x), 'words', x);
});
test('each kind gets one short sentence', async t => {
  const H = rig(t, { check: null }); await H.set(); await H.play(H.list({ text: '' }, sh('dir'), { text: 'Which port?' }, sh('dir'), { text: '<tool_call>{"name":"write"}' }, sh('dir'), { text: 'I am ready.' }, w(), { text: 'So it is.' }, { text: 'So it is.' }));
  const at = H.seen.slice(1); assert.match(at[0], /reply was empty/); assert.ok(at.some(x => /make the next tool call/.test(x))); assert.ok(at.some(x => /call of write as plain text/.test(x))); assert.ok(at.some(x => /answer only DONE/.test(x))); assert.ok(at.every(x => x.length < 200)); assert.equal(H.goal.phase, 'complete'); assert.equal((await H.get()).label, 'look');
});
test('a call of finish written as text counts, with its note; "stuck" as text does not', async t => {
  const H = rig(t); await H.set(); const r = await H.play(H.list({ text: '{"name":"finish","arguments":{"result":"stuck","note":"x"}}' }, green(w()), { text: '<tool_call>{"name":"finish","arguments":{"result":"done","note":"The port is right."}}</tool_call>' })); assert.equal(H.goal.phase, 'complete'); assert.equal(r.note, 'The port is right.');
});
test('"Run commands" switched off in the middle of a goal: from the next moment on neither a command nor the check starts, and the goal can still end', async t => {
  const settings = join(mkdtempSync(join(tmpdir(), 'noshell-')), 's.json'), put = no => writeFileSync(settings, JSON.stringify({ off: no ? ['shell'] : [] })); put(false); t.after(() => rmSync(dirname(settings), { recursive: true, force: true }));
  const H = rig(t, { config: { shell: true, settings } }); await H.set(); let ran = 0; const r = await H.play(H.list({ ...w(), does: () => { ran = H.ran.length; put(true); } }, sh('node make.js'), fin())); assert.ok(ran > 0, 'the check ran before'); assert.equal(H.ran.length, ran); assert.match(H.results[1], /Nothing was run: the person has just turned commands off/);
  assert.deepEqual([H.goal.phase, r.label], ['complete', 'look']); assert.match(r.why, /"Run commands" is turned off/);
});
test('commands switched off for a moment: a check that was not run then is asked again for the next claim, and the card never offers what cannot run', async t => {
  const settings = join(mkdtempSync(join(tmpdir(), 'noshell-')), 's.json'), put = no => writeFileSync(settings, JSON.stringify({ off: no ? ['shell'] : [] })); put(false); t.after(() => rmSync(dirname(settings), { recursive: true, force: true }));
  const H = rig(t, { config: { shell: true, settings } }); await H.set(); const r = await H.play(H.list(w(), fin(), { ...w('b.js'), does: () => put(true) }, { call: 'read', args: { file_path: 'a.js' }, does: () => put(false) }, fin(), green(w()), fin()));
  assert.match(H.results[4], /Not done yet/, 'red is red'); assert.deepEqual([H.goal.phase, r.label, r.level.state], ['complete', 'look', 'passed']);
  const card = async (shell, more) => { const X = rig(t, { config: { shell }, ...more }); await X.set(); await X.turn(X.list({ ...w('c.js'), does: () => X.emit('session/event', X.agent.session, { type: 'compaction/end', data: {} }) }, { text: 'So it is.' })); return X.seen; };
  assert.match((await card(true, { check: null }))[0], /If a test fits/); assert.doesNotMatch((await card(false, { check: null }))[0], /If a test fits/); const again = (await card(false)).findLast(x => /Goal: Repair/.test(x)); assert.match(again, /It cannot run yet: "Run commands" is turned off/); assert.doesNotMatch(again, /has not run since/);
});
test('talk ends after three replies without work, a second question at once; three empty replies of the provider end the turn, not the goal, and count for nothing later', async t => {
  let H = rig(t); await H.set(); await H.play(() => ({ text: 'I think about it.' })); assert.equal(H.goal.blockedReason.code, 'idle'); assert.equal(H.agent.session.log.length, 3);
  H = rig(t); await H.set(); await H.play(() => ({ text: 'Which one?' })); assert.equal(H.goal.blockedReason.code, 'question'); assert.equal(H.agent.session.log.length, 2);
  H = rig(t); await H.set(); for (let i = 1; i < 4; i++) { await H.turn(() => ({ fail: 'EMPTY_RESPONSE' })); assert.deepEqual([H.turns, H.goal.phase], ['failed', 'active']); assert.equal(H.seen.filter(x => /reply was empty/.test(x)).length, 1, 'told once, also behind a break: ' + i); } assert.equal(H.agent.session.log.filter(e => e.type === 'assistant/message').length, 0, 'no step for no reply'); assert.deepEqual(facts('end'), []);
  await H.play(H.list(green(w()), { fail: 'EMPTY_RESPONSE' }, fin())); assert.equal(H.goal.phase, 'complete'); assert.equal(H.seen.filter(x => /reply was empty/.test(x)).length, 2, 'again after a reply');
});
test('talk after finished work is "please look", not a failure', async t => {
  const H = rig(t, { check: null }); await H.set(); const r = await H.play(H.list(w(), { text: 'Shall I also do b?' }, { text: 'Shall I also do c?' }, { text: 'Shall I also do d?' }, { text: 'Hm?' })); assert.equal(H.goal.phase, 'complete'); assert.deepEqual([r.label, r.files], ['look', ['a.js']]);
});

test('the steps: a line at 12 and at 4, the end at 40, and the part before counts', async t => {
  const H = rig(t); await H.set({ calls: 10 }); let n = 0; const r = await H.play(() => (H.n = ++n, w(`f${n}.js`))); assert.equal(H.agent.session.log.length, 30); assert.deepEqual([r.code, r.files.length], ['steps-used', 30]);
  const left = H.results.filter(x => /steps left/.test(x)).map(x => /\[(\d+) steps left/.exec(x)[1]); assert.deepEqual(left, ['12', '4']); assert.match(H.results.find(x => /\[4 steps/.test(x)), /Leave files that run/); assert.match(H.seen[0], /You have 30 steps/);
});
test('at the limit a check that was green all the time is judged like a call of finish too', async t => { const H = rig(t, { state: 'green' }); await H.set({ max: 2 }); const r = await H.play(H.list(w(), w('b.js'))); assert.equal(H.goal.phase, 'complete', H.goal.blockedReason?.code); assert.equal(r.code, null); });
test('a claim that the app itself left behind a circle has no words of the model', async t => { const H = rig(t, { state: 'green' }); await H.set({ claimed: 'done', files: ['a.js'], acted: true }); const r = await H.play(H.list(fin())); assert.equal(H.goal.phase, 'complete'); assert.deepEqual([r.note, H.seen.length], ['', 0]); });
test('at the limit a goal that turned green is not thrown away', async t => { const H = rig(t); await H.set({ max: 2 }); const r = await H.play(H.list(w(), green(sh('repair')))); assert.equal(H.goal.phase, 'complete'); assert.equal(r.label, 'look'); });
test('tokens: a provider without cache numbers counts only what is new; with them, what was not cached', async t => {
  let n = 0; let H = rig(t); await H.set(); await H.play(() => ({ ...w(`f${++n}.js`), usage: { inputTokens: 20_000 + n * 500, outputTokens: 300 } })); assert.equal(H.goal.blockedReason.code, 'steps-used', 'a local model reaches its 40 steps');
  n = 0; H = rig(t); await H.set(); await H.play(() => ({ ...w(`f${++n}.js`), usage: { inputTokens: 50_000, cacheReadTokens: 1000, outputTokens: 10 } })); assert.equal(H.goal.blockedReason.code, 'tokens-used'); assert.equal(H.agent.session.log.length, 8);
  H = rig(t); await H.set(); await H.play(() => ({ ...w(`f${++n}.js`), usage: { inputTokens: 1, outputTokens: 27_000 } })); assert.equal(H.agent.session.log.length, 3);
});
test('cut replies: a shorter one is asked for, three in a row end it, work in between starts the count again', async t => {
  let H = rig(t); await H.set(); await H.play(() => ({ text: 'long', cut: true })); assert.equal(H.goal.blockedReason.code, 'cut-replies'); assert.equal(H.agent.session.log.length, 3); assert.match(H.seen[1], /too long and was lost/);
  H = rig(t); await H.set({ max: 8 }); let n = 0; await H.play(() => (++n % 3 ? { text: 'long', cut: true } : w(`f${n}.js`))); assert.equal(H.goal.blockedReason.code, 'steps-used');
});

test('after a summary the card stands there again, once, with the steps that are left', async t => {
  const H = rig(t); await H.set(); let n = 0; const model = () => { n++; if (n === 3) void H.emit('session/event', H.agent.session, { type: 'compaction/end', data: {} }); return n < 6 ? w(`f${n}.js`) : fin('stuck'); }; await H.play(model);
  const again = H.seen.filter(x => /start of this session was cut/.test(x)); assert.equal(again.length, 1); assert.match(again[0], /Goal: Repair a\.js[\s\S]*You have 37 steps/);
});
test('an edit whose check cannot run stays a good edit', async t => {
  const H = rig(t); await H.set(); let n = 0; wire.host = c => { if (c === 'gate' && ++n > 2) throw new Error('no answer'); }; await H.turn(H.list({ ...w(), does: () => {} }, { text: 'Hm, well.' })).catch(() => {}); assert.equal(H.results[0], 'ran'); assert.match(H.out[0], /check after an edit did not run/);
});
test('the host is away at the end: the goal stays open and the gate is asked again, not the model', async t => {
  const H = rig(t); await H.set(); let away = true; wire.host = c => { if (c === 'end' && away) throw new Error('no answer'); }; await H.turn(H.list(green(w()), fin())); assert.equal(H.goal.phase, 'active'); assert.match(H.results[1], /has not ended yet/); const n = H.agent.session.log.length;
  away = false; await H.play(() => assert.fail('no request')); assert.equal(H.goal.phase, 'complete'); assert.equal(H.agent.session.log.length, n);
});
test('taken up again: the values of the start are the saved ones, a claim goes to the gate first, files of before count', async t => {
  const H = rig(t, { state: 'green' }), before = { state: 'failed', tests: null, failed: [], key: 'k', first: 'x', excerpt: 'x', ms: 5, exit: 1 }; H.goal.roundsStarted = 1; await H.set({ start: { before, old: [] }, claimed: 'It works.', files: ['a.js'], acted: true, back: { why: 'The app ended suddenly', lastCall: 'finish' } });
  const r = await H.play(() => assert.fail('no request')); assert.equal(H.goal.phase, 'complete'); assert.deepEqual([r.label, r.note, r.files], ['look', 'It works.', ['a.js']]); assert.equal(facts('start').length, 0, 'measured once');
  const M = rig(t); M.goal.roundsStarted = 1; await M.set({ start: { before, old: [] }, claimed: 'It works.', files: ['a.js'], back: { why: 'The app was closed', lastCall: 'write a.js' } }); await M.turn(M.list(green(w()), fin())); assert.match(M.seen[0], /was interrupted: The app was closed[\s\S]*Not done yet/); assert.equal(M.goal.phase, 'complete');
});
test('a stop in the first check stores no wrong start, a stop in the last one does not park the goal', async t => {
  const H = rig(t); await H.set(); let stop = new AbortController(); H.signal = stop.signal; H.onCheck = () => stop.abort(); await assert.rejects(H.turn(() => assert.fail('no request'))); assert.equal(facts('start').length, 0); assert.equal(H.goal.phase, 'active');
  stop = new AbortController(); H.signal = stop.signal; H.onCheck = null; await H.turn(H.list({ text: 'Hm.' }, { ...w(), does: () => { H.n = 2; } }, { ...fin(), get args() { H.onCheck = () => stop.abort(); return { result: 'done', note: 'x' }; } })); assert.equal(H.goal.phase, 'active'); assert.equal(facts('end').length, 0); assert.equal(facts('start').length, 1);
});
test('an earlier check that turns red refuses the end; one that was red at the start is no gate', async t => {
  let H = rig(t); await H.set({ old: ['node old.js'] }); await H.play(H.list(green({ ...w() }), { ...sh('break'), does: h => { h.old = true; } }, fin(), { ...w('b.js'), does: h => { h.old = false; } }, fin())); assert.ok(H.results.some(x => /An earlier goal broke\. Its check `node old\.js`/.test(x))); assert.equal(H.goal.phase, 'complete');
  H = rig(t); H.old = true; await H.set({ old: ['node old.js'] }); assert.deepEqual((await H.play(H.list(green(w()), fin()))).label, 'look'); assert.deepEqual(facts('start')[0].old, []);
});
test('an earlier check that is red once and then green is unsteady: no goal of the app; one whose program is gone is asked no more', async t => {
  let H = rig(t, { check: null }); H.old = true; H.onCheck = () => { H.old = false; }; await H.set({ old: ['node old.js', 'node lost.js', 'node --test tests/lost.test.js'] }); wire.host = c => c === 'outside'; await H.play(H.list(w(), fin()));
  assert.deepEqual([facts('outside'), facts('start')[0].old, H.goal.phase], [[], [], 'complete']); assert.ok(H.ran.every(x => x === 'old.js'), H.ran.join());
  H = rig(t, { check: null }); H.old = true; await H.set({ old: ['node old.js'] }); wire.host = c => c === 'outside'; await H.play(() => assert.fail('no request')); assert.deepEqual([facts('outside').length, H.goal.blockedReason.code], [1, 'outside'], 'red twice');
  // Of two tests one is gone: the other one is asked and named to the model. When it is red the app starts no goal, whose check could never pass.
  for (const state of ['green', 'red']) {
    H = rig(t, { check: null, state }); mkdirSync(join(H.cwd, 'tests')); writeFileSync(join(H.cwd, 'tests/here.js'), ''); await H.set({ old: ['node --test tests/lost.js tests/here.js'] }); wire.host = c => c === 'outside'; await H.play(H.list(w(), fin()));
    assert.deepEqual([facts('outside'), facts('start')[0].old.length, H.goal.phase], [[], state === 'green' ? 1 : 0, 'complete']); assert.equal(H.seen[0].includes('Must stay green: `node --test tests/here.js`'), state === 'green', H.seen[0]);
  }
});
test('a background command: a reply waits for it, finish ends it', async t => {
  const H = rig(t, { check: null }); await H.set(); H.jobs.push({ id: 'j', owner: H.agent.id, status: 'running', ends: true }); await H.turn(H.list({ text: 'I wait for the build.' }, sh('x'), { text: '' }, w(), fin())); assert.match(H.seen[1], /background command has ended/); assert.equal(H.goal.phase, 'complete');
  const M = rig(t); await M.set(); M.jobs.push({ id: 'j', owner: M.agent.id, status: 'running' }); await M.play(M.list(green(w()), fin())); assert.equal(M.jobs[0].status, 'killed'); assert.equal(M.goal.phase, 'complete');
});
test('a background command: the saves hear of its start before the call that started it is closed, and of its end at once, also when the session was taken up again or goes', async t => {
  const H = rig(t), heard = [], set = () => H.set({ versions: { base: 0 } }), last = async () => { await new Promise(setImmediate); return heard.at(-1); }; wire.host = (call, id) => { if (['before', 'after'].includes(call)) heard.push(`${call} ${id}`); return call === 'after' ? [] : null; }; await set();
  const start = id => H.chain('tools/execute', [{ agent: H.agent, name: 'pwsh', callId: 'c-' + id, arguments: { command: 'serve' } }], async () => { H.jobs.push({ id, owner: H.agent.id, status: 'running' }); await H.news(); return { content: [] }; }); await start('j'); assert.deepEqual(heard, ['before c-j', 'before job-j', 'after c-j']);
  await set(); H.jobs[0].status = 'killed'; await H.news(); assert.equal(await last(), 'after job-j', 'nothing works in the session now'); await start('k'); await H.emit('agent/disposed', { agent: H.agent }); assert.equal(await last(), 'after job-k');
});
test('a session that is no goal is left alone; a note of the goals reaches it once', async t => {
  const H = rig(t); H.goal = null; await H.command({ agent: H.agent, rawInput: 'note Goal 1 reached: a' }); const mine = { id: 'm', role: 'user', content: [{ type: 'text', text: 'hello' }] }, on = m => H.chain('agent/pre-step', [{ agent: H.agent, step: 1, messages: m }], () => ({ kind: 'enter', messages: m }));
  assert.equal((await on([{ ...mine, source: { kind: 'goal', round: 1 } }])).messages.length, 1, 'kept for a message of the person'); const first = (await on([mine])).messages; assert.equal(first.length, 2); assert.match(first[0].content[0].text, /<app_note>[\s\S]*Goal 1 reached: a/); assert.equal((await on([mine])).messages.length, 1);
  assert.equal((await H.command({ agent: H.agent, rawInput: 'get' })).kind, 'error'); assert.equal(H.tools.size, 0); assert.equal(H.restricted, null);
});
test('it reads or looks, and tells what it saw, while the check is red: no claim and no "same failure"; after a change that did not help it is one', async t => {
  for (const look of [read, sh('dir')]) {
    const H = rig(t); await H.set(); await H.play(H.list(look, { text: 'I see. Now b.js.' }, look, { text: 'The fault is in c.js.' }, look, { text: 'Now I write the repair.' }, green(w()), fin())); assert.equal(H.goal.phase, 'complete'); assert.equal(facts('claim').filter(Boolean).length, 1);
    for (const x of H.seen.slice(1)) assert.match(x, /^Go on with the goal\. The check still fails: TypeError: x is 1$/);
  }
  const H = rig(t); await H.set(); await H.play(H.list(w(), { text: 'Repaired.' }, read, { text: 'I look.' }, w(), { text: 'Now.' }, w(), { text: 'Now it is.' })); assert.equal(H.goal.blockedReason.code, 'same-failure'); assert.equal(facts('claim').filter(Boolean).length, 3); assert.equal(H.agent.session.log.length, 8, 'a look in between is no claim');
});
test('only a command like dir ran: asked once, then "please look" with what was seen; a command that turned the check green is not asked', async t => {
  for (const o of [{ check: null }, { state: 'green' }]) {
    const H = rig(t, o); await H.set(); const r = await H.play(H.list(sh('dir'), fin('done', 'All is well.'), fin('done', 'All is well.'))); assert.match(H.results[1], /^Not done yet\. The app saw no changed file/); assert.equal(H.results.length, 3); assert.equal(r.label, 'look'); assert.match(r.why, o.check === null ? /Only commands ran/ : /green before and is green now/);
  }
  const H = rig(t); await H.set(); await H.play(H.list(green(sh('repair')), fin())); assert.equal(H.results.length, 2); assert.equal(H.goal.phase, 'complete');
});
test('the card after a summary knows that the goal itself made the check green', async t => {
  for (const [state, line] of [['red', /It failed at the start and passes now\./], ['green', /It passes already/]]) {
    const H = rig(t, { state }); await H.set(); let n = 0; await H.play(() => { n++; if (n === 2) void H.emit('session/event', H.agent.session, { type: 'compaction/end', data: {} }); return n === 1 ? green(w()) : n < 4 ? read : fin(); }); assert.match(H.seen.find(x => /was cut/.test(x)), line);
  }
});
test('a command that ends every program of Node is not run, because it would end the app; one that ends a single program is', async t => {
  const H = rig(t); await H.set(); const ask = async (command, name = 'pwsh') => (await H.chain('tools/pre-execute', [{ agent: H.agent, name, id: 'x', arguments: { command } }], () => ({ kind: 'allow' }))).kind;
  for (const c of ['taskkill /F /IM node.exe', 'taskkill /im "node.exe" /f 2>$null; npm start', 'Stop-Process -Name node -Force', 'Stop-Process -Force -ProcessName "node"', 'Get-Process node -ErrorAction SilentlyContinue | Stop-Process -Force', 'gps -Name node | kill', 'cd app; ps node | spps', 'Get-Process -Name node -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force }', 'Get-Process node | % { $_.Kill() }', '(Get-Process node).Kill()', 'taskkill /F /FI "IMAGENAME eq node.exe"', 'cmd /c "taskkill /f /im node.exe"', 'if ($?) { taskkill /IM node.exe }', '$x = taskkill /IM node.exe', 'Start-Process taskkill -ArgumentList "/F","/IM","node.exe"']) assert.equal(await ask(c), 'deny', c); for (const c of ['pkill node', 'pkill -9 node 2>/dev/null; npm start', 'killall node && echo ok', 'pkill -f node', 'pkill -x "node"', 'if pgrep node; then pkill node; fi', 'bash -c "pkill node"', 'sudo killall -9 node']) assert.equal(await ask(c, 'bash'), 'deny', c);
  for (const c of ['taskkill /F /PID 1234', 'taskkill /IM notepad.exe', 'Stop-Process -Id 1234', 'Get-Process node | Select-Object Id', "Get-Process node | Where-Object { $_.CommandLine -match 'server.js' } | Stop-Process", 'node server.js', 'Stop-Process -Name nodemon', 'git commit -m "never use taskkill /IM node.exe"', 'Select-String -Path README.md -Pattern "taskkill /IM node.exe"', 'Set-Content stop.txt "To stop: taskkill /F /IM node.exe"']) assert.equal(await ask(c), 'allow', c); for (const c of ['ps node ', ';ps node ', '\n ', 'taskkill ']) { const at = performance.now(); assert.equal(await ask(c.repeat(20_000)), 'allow'); assert.ok(performance.now() - at < 2000, 'a long command holds nothing up'); } for (const c of ['pkill -f "node server.js"', 'pkill -f node_modules/.bin/vite', 'kill 1234', 'ps aux | grep node']) assert.equal(await ask(c, 'bash'), 'allow', c);
});
test('"end all node" hears the short forms too, and lets through a text of several lines and a program whose name only begins with node', async t => {
  const H = rig(t); await H.set(); const ask = async c => (await H.chain('tools/pre-execute', [{ agent: H.agent, name: 'pwsh', id: 'x', arguments: { command: c } }], () => ({ kind: 'allow' }))).kind;
  for (const c of ['kill -Name node -Force', 'kill -name "node"', 'kill $(pgrep node)', 'kill -9 $(pidof node)', 'Stop-Process (Get-Process node)', 'Stop-Process -InputObject (Get-Process -Name node -ErrorAction SilentlyContinue) -Force', "bash <<EOF\npkill node\nEOF", "git commit -m @'\nfix\n'@; taskkill /F /IM node.exe", 'cat > a <<EOF\nx\nEOF\npkill node', 'cat <<< text\npkill node']) assert.equal(await ask(c), 'deny', c);
  for (const c of ["git commit -m @'\nNever type this:\ntaskkill /F /IM node.exe\n'@", 'Set-Content README.md @"\r\nStop all:\r\npkill node\r\n"@', "cat > README.md <<'EOF'\npkill node\nEOF", 'cat > stop.sh <<-EOF\n\tpkill node\n\tEOF', 'Stop-Process -Name node-red', 'taskkill /F /IM node-gyp.exe', 'Get-Process node-red | Stop-Process', 'kill (Get-Process node)[0].Id', 'kill $(pgrep -f "node server.js")', 'kill 1234']) assert.equal(await ask(c), 'allow', c);
  for (const c of ['kill (ps -a ', '<<a ', "@'\n", 'kill -name ']) { const at = performance.now(); assert.equal(await ask(c.repeat(10_000)), 'allow'); assert.ok(performance.now() - at < 2000, 'a long command holds nothing up'); }
});
test('in work that the app began by itself no file tool writes a file that may hold keys, and the reason is said; a goal of the person may', async t => {
  const ask = async (H, name, file_path) => H.chain('tools/pre-execute', [{ agent: H.agent, name, id: 'x', arguments: { file_path } }], () => ({ kind: 'allow' })), secret = ['src/tokens.json', '.env', 'conf\\api.key', '.aws/credentials'].slice(0, process.platform === 'win32' ? 4 : 2);
  for (const more of [{ by: 'look' }, { by: 'look', look: { wish: 'x', angle: 'words', rows: [] } }]) { const H = rig(t); await H.set(more); for (const f of secret) for (const tool of ['write', 'edit']) { const r = await ask(H, tool, f); assert.equal(r.kind, 'deny', f); assert.match(r.reason, /^Nothing was written: this file may hold keys\. The app does not change such files by itself\. Leave it as it is/); assert.equal(/finish with "stuck"/.test(r.reason), !more.look); } for (const f of ['src/tokens.mjs', '.env.example', 'a.js']) assert.equal((await ask(H, 'write', f)).kind, 'allow', f); assert.equal((await ask(H, 'read', secret[0])).kind, 'allow', 'to read it is another rule'); }
  const H = rig(t); await H.set({ by: 'person' }); for (const f of secret) assert.equal((await ask(H, 'write', f)).kind, 'allow', f);
});
test('after the end: a call is refused, a wake-up makes no request', async t => {
  const H = rig(t); await H.set(); await H.play(H.list(green(w()), fin())); const r = await H.chain('tools/pre-execute', [{ agent: H.agent, name: 'write', id: 'x' }], () => ({ kind: 'allow' })); assert.deepEqual([r.kind, r.reason], ['deny', 'The goal has ended. Nothing more is changed.']); await H.turn(() => assert.fail('a request')); assert.equal(H.turns, 'rejected');
  const M = rig(t); await M.set(); await M.play(M.list(w(), fin('stuck', 'the key'))); await M.turn(() => assert.fail('a request')); assert.equal(M.turns, 'rejected');
});
test('tokens: a summary counts too, and what is written into the cache', async t => {
  let n = 0, H = rig(t); await H.set(); await H.play(() => { if (++n === 2) void H.emit('session/event', H.agent.session, { type: 'compaction/summary', data: { usage: { inputTokens: 10, outputTokens: 80_000 } } }); return w(`f${n}.js`); }); assert.equal(H.goal.blockedReason.code, 'tokens-used'); assert.equal(H.agent.session.log.length, 2);
  H = rig(t); await H.set(); await H.play(() => ({ ...w(`f${++n}.js`), usage: { inputTokens: 1, cacheReadTokens: 0, cacheWriteTokens: 50_000, outputTokens: 1 } })); assert.equal(H.agent.session.log.length, 8);
});
test('the steps are used up and the check cannot run any more: the reason is told', async t => { const H = rig(t); await H.set({ max: 2 }); const r = await H.play(H.list(w(), { ...w('b.js'), does: h => { h.print = 'ENOSPC: no space left on device'; } })); assert.deepEqual([r.code, r.level.state], ['steps-used', 'unknown']); assert.match(r.note, /no space or memory left/); });
test('what the loop needs for the next part is told: the result at the end', async t => { const H = rig(t); await H.set({ max: 2 }); const { level, progress, code } = await H.play(H.list(w(), { ...w('b.js'), does: h => { h.n = 7; } })); assert.deepEqual([level, progress, code], [{ state: 'failed', tests: null, first: 'TypeError: x is 7' }, true, 'steps-used']); });
test('a check whose program is not there ends the goal with the reason', async t => { const H = rig(t); await H.set({ check: 'nosuchprogram a' }); const r = await H.play(H.list(w(), fin())); assert.equal(r.code, 'check-cannot-run'); assert.match(H.goal.blockedReason.message, /nosuchprogram/); assert.equal(H.agent.session.log.length, 2); });
test('commands of its own: finish waits for one that ends, and what it did later makes an old result old', async t => {
  let H = rig(t, { check: null }); await H.set(); H.jobs.push({ id: 'j', owner: H.agent.id, status: 'running', ends: true }); await H.play(H.list(w(), fin())); assert.ok(H.waits[0] > 50_000, 'not ended at once');
  H = rig(t); await H.set(); await H.play(H.list({ ...sh('start'), does: h => h.jobs.push({ id: 'j', owner: h.agent.id, status: 'running' }) }, { text: 'It runs.' }, { ...read, does: h => { h.jobs[0].status = 'done'; h.state = 'green'; } }, fin())); assert.equal(H.results.at(-1), 'The goal has ended.'); assert.equal(H.results.length, 3, 'not refused with the old failure');
});
test('a long output whose place the app named may be read and searched, no other file and no folder above it', async t => {
  const base = process.platform === 'win32' ? 'C:\\Users\\Somebody' : '/home/somebody', p = (...a) => [base, ...a].join(process.platform === 'win32' ? '\\' : '/'), out = p('data', 'out-1.txt'), err = p('data', 'err-1.log'), H = rig(t); await H.set();
  for (const line of [`Whole output: ${out} and ${err}. Use read with offset/limit.`, `Whole stdout: ${p('one.txt')}. The end of the stderr: ${p('two.txt')}.`, `[some output was dropped from memory; full output: ${p('job.log')}]`]) H.agent.session.log.push({ type: 'tool/result', data: { message: { content: [{ type: 'text', text: 'lines\n' + line }] } } });
  const yes = [out, err, p('one.txt'), p('two.txt'), p('job.log')], no = [parse(base).root, dirname(base), base, p('data'), p('data', 'out-1'), p('tax.txt'), '..'], calls = [...yes, ...no].flatMap(at => [{ call: 'read', args: { file_path: at } }, { call: 'grep', args: { pattern: 'x', path: at } }]); await H.turn(H.list({ calls }, fin('stuck', 'x')));
  assert.deepEqual(H.results.slice(0, calls.length).map((r, i) => [calls[i].args.file_path ?? calls[i].args.path, /outside the project/.test(r)]).filter(([, refused], i) => refused !== i >= 2 * yes.length), [], 'allowed or refused, but wrong');
});
const slowly = t => { const real = Date.now; let skew = 0; Date.now = () => real() + skew; t.after(() => { Date.now = real; }); return () => { skew += 6000; }; }, talk = (text, n = 9) => Array.from({ length: n }, () => ({ text }));
test('a command like dir and then only a plan or the same question ends no goal as reached; a command that turned the check green does', async t => {
  for (const [o, text, code] of [[{ check: null }, 'I would now add the page.', 'idle'], [{ check: null }, 'Which database should I use?', 'question'], [{ state: 'green' }, 'Which database should I use?', 'question']]) { const H = rig(t, o); await H.set(); const r = await H.play(H.list(sh('dir'), ...talk(text))); assert.deepEqual([H.goal.phase, r.code, r.label], ['blocked', code, null]); }
  for (const text of ['It is repaired.', 'Shall I also do b?']) { const H = rig(t); await H.set(); const r = await H.play(H.list(green(sh('repair')), ...talk(text))); assert.deepEqual([H.goal.phase, r.label, H.agent.session.log.length], ['complete', 'look', 3], text); }
  const H = rig(t); await H.set(); await H.play(H.list(sh('dir'), fin('stuck', 'too hard'), fin('stuck', 'too hard'))); assert.match(H.results[1], /Try one way first/); assert.equal(H.goal.blockedReason.code, 'stuck');
});
test('a slow check that has not run since a command: nothing is said of it, and the end runs it', async t => {
  const wait = slowly(t); let H = rig(t); H.onCheck = wait; await H.set(); let r = await H.play(H.list(green(sh('repair')), { text: 'I repaired it.' }, read, { text: 'All is well.' }, ...talk('It is repaired.'))); assert.ok(H.seen.slice(1).every(x => !/still fails/.test(x)), H.seen.slice(1).join('|')); assert.deepEqual([H.goal.phase, r.label, H.ran.length], ['complete', 'look', 2]);
  H = rig(t); H.onCheck = wait; await H.set(); let n = 0; await H.play(() => { if (++n === 2) void H.emit('session/event', H.agent.session, { type: 'compaction/end', data: {} }); return n === 1 ? green(sh('repair')) : n === 2 ? read : fin(); }); assert.match(H.seen.find(x => /was cut/.test(x)), /It has not run since the last change\. Before it:\n~~~\nTypeError: x is 1/);
  H = rig(t); H.onCheck = wait; await H.set(); r = await H.play(H.list(w(), { text: 'Repaired.' }, green(w()), { text: 'Repaired now.' })); assert.equal(r.label, 'look', 'a written file is a claim: the check runs');
});
test('commands that may be repairs, each with a sentence: all lines of the failure at the fourth time, the end at the eighth; a written file or another failure starts the count again', async t => {
  let H = rig(t); await H.set(); await H.play(H.list(...Array.from({ length: 20 }, () => [sh('repair'), { text: 'Now it is repaired.' }]).flat())); assert.equal(H.goal.blockedReason.code, 'same-failure'); assert.equal(H.agent.session.log.length, 16); assert.deepEqual(H.seen.slice(1).map(x => /^Not done yet[\s\S]*~~~\nTypeError: x is 1\n~~~/.test(x)), [false, false, false, true, false, false, false]); assert.equal(facts('claim').length, 0);
  for (const step of [w('b.js'), { ...sh('x'), does: h => { h.n++; } }]) { H = rig(t); await H.set(); const seven = Array.from({ length: 7 }, () => [sh('dir'), { text: 'I see.' }]).flat(); await H.play(H.list(...seven, step, ...seven, green(w()), fin())); assert.equal(H.goal.phase, 'complete'); }
  H = rig(t); await H.set(); await H.play(H.list(...Array.from({ length: 12 }, () => [read, { text: 'I see.' }]).flat(), green(w()), fin())); assert.equal(H.goal.phase, 'complete', 'reading is never a repair');
});
test('a reply that a stop cut is no step', async t => { const H = rig(t); await H.set({ max: 2 }); await H.play(() => { void H.emit('session/event', H.agent.session, { type: 'assistant/message', data: { interrupted: true } }); return w(); }); assert.equal(H.agent.session.log.length, 2); });
test('a file was written, an empty reply came, then a sentence: a claim, not "you have done nothing"', async t => { const H = rig(t); await H.set(); await H.turn(H.list(w(), { text: '' }, { text: 'Repaired.' }, fin('stuck', 'x'))); assert.ok(H.seen.every(x => !/done nothing since/.test(x))); assert.equal(facts('claim').filter(Boolean).length, 1); });
test('talk after worse work is no "please look": an earlier check broke, or the check is red', async t => {
  let H = rig(t, { check: null }); await H.set({ old: ['node old.js'] }); await H.turn(H.list({ ...w(), does: h => { h.old = true; } }, { text: '', cut: true })); await H.play(() => ({ text: '', cut: true })); assert.deepEqual([H.goal.phase, H.goal.blockedReason.code], ['blocked', 'cut-replies']); assert.equal((await H.get()).worse, 'old'); assert.equal(H.ran.filter(x => x === 'old.js').length, 3, 'the start, and the end with its repetition: the gate is not asked too');
  H = rig(t); H.print = 'TAP version 13\nnot ok 1 - one\nok 2 - two\n1..2\n# tests 2\n# pass 1\n# fail 1\n'; await H.set({ all: false }); await H.play(H.list(w(), fin(), { cut: true }, { cut: true }, { cut: true })); assert.match(H.results[1], /still fail, as before the goal: one/); assert.deepEqual([H.goal.phase, H.goal.blockedReason?.code, (await H.get()).label], ['blocked', 'cut-replies', null]);
});
test('the check behind an edit: after the last change of a reply, with 15 s, not when its program cannot run; run by the model itself it counts', async t => {
  let H = rig(t); await H.set(); await H.turn(H.list({ calls: [w('a.js'), w('b.js')] }, fin('stuck', 'x'))); assert.equal(H.ran.length, 2, 'the start, and once behind both edits'); assert.equal(H.results[0], 'ran'); assert.match(H.results[1], /\[check: /);
  H = rig(t); await H.set(); await H.play(H.list({ ...sh('node  t.js'), does: h => { h.state = 'green'; } }, fin())); assert.match(H.results[0], /The check passes now/); assert.equal(H.ran.length, 2);
  H = rig(t); await H.set({ check: 'nosuchprogram a' }); const gates = []; await H.turn(H.list(w(), { ...read, does: () => { gates.push(facts('gate').filter(Boolean).length); } }, fin('stuck', 'x'))); assert.deepEqual(gates, [1], 'the start, not the edit');
  const real = [globalThis.setInterval, performance.now]; let ticks = 0; t.after(() => { [globalThis.setInterval, performance.now] = real; }); performance.now = () => real[1].call(performance) + ticks * 5000; globalThis.setInterval = (f, ms, ...a) => (ms === 5000 ? real[0](() => { ticks++; f(); }, 1) : real[0](f, ms, ...a));      // five seconds are one tick
  H = rig(t); await H.set(); await H.turn(H.list({ ...w(), does: h => { h.hang = true; } }, { ...w('b.js'), does: h => { h.hang = false; } }, fin('stuck', 'x'))); assert.match(H.results[0], /did not end in time.*limit was 15 s/); assert.equal(H.ran.length, 3, 'a slow one is not asked behind the next edit, only at the end');
});
test('after a cut reply the goal is armed again; a command that goes on is waited for once', async t => {
  let H = rig(t); await H.set(); await H.turn(H.list({ cut: true })); assert.equal(H.goal.activation, 'armed');
  H = rig(t, { check: null }); await H.set(); H.jobs.push({ id: 'j', owner: H.agent.id, status: 'running' }); await H.play(H.list({ text: 'I wait.' })); assert.deepEqual(H.waits.filter(ms => ms > 5000).map(ms => Math.round(ms / 60_000)), [5]); assert.equal(H.goal.blockedReason.code, 'idle');
});
test('one of ten files is written, then a plan whose last word is DONE: asked once; said again without work, or DONE alone, it is a claim; with a red check no such word ends it', async t => {
  for (const o of [{ check: null }, { state: 'green' }]) for (const plan of ['Next I write the other nine pages, then I am DONE', 'Die Seite ist noch nicht DONE']) { const H = rig(t, o); await H.set(); const r = await H.play(H.list(w('1.html'), { text: plan }, w('2.html'), { text: plan }, w('3.html'), { text: 'All three are there. DONE' }, { text: 'DONE' })); assert.deepEqual([H.goal.phase, r.files.length, r.note, facts('claim').filter(Boolean).length], ['complete', 3, 'All three are there. DONE', 1], plan); assert.ok(H.seen.slice(1).every(x => /answer only DONE/.test(x))); }
  let H = rig(t, { check: null }); await H.set(); await H.play(H.list(w(), { text: 'It is written. DONE' }, { text: 'It is written. DONE' })); assert.deepEqual([H.goal.phase, H.agent.session.log.length], ['complete', 3]);
  H = rig(t); await H.set(); await H.play(H.list(green(w()), { text: 'Repaired. DONE' }, { text: 'DONE' })); assert.deepEqual([H.goal.phase, H.agent.session.log.length], ['complete', 3]);
  H = rig(t); await H.set(); await H.play(H.list(w(), { text: 'All of it is DONE' }, { text: 'DONE' }, { text: 'DONE' })); assert.deepEqual([H.goal.phase, H.goal.blockedReason?.code], ['blocked', 'same-failure']);
  H = rig(t, { check: null }); await H.set(); const r = await H.play(H.list(read, { text: 'The port is 8080. DONE' }, { text: 'DONE' }, { text: 'DONE' })); assert.deepEqual([r.label, r.note], ['answer', 'The port is 8080. DONE']);
});
test('a slow check that stays red behind commands with a sentence each: it runs at the fourth and the eighth, then it is over', async t => {
  const H = rig(t); H.onCheck = slowly(t); await H.set(); await H.play(H.list(...Array.from({ length: 20 }, () => [sh('repair'), { text: 'Now it is repaired.' }]).flat())); assert.deepEqual([H.goal.blockedReason.code, H.agent.session.log.length, H.ran.length], ['same-failure', 16, 3]); assert.deepEqual(H.seen.slice(1).map(x => /^Not done yet/.test(x)), [false, false, false, true, false, false, false]);
});
test('what stands from before: a command counts as work, the level and "the same words again" decide about a part; a reply may take a quarter of what the session has left; a command of another agent is left alone', async t => {
  let H = rig(t, { check: null }); await H.set({ acted: true }); await H.turn(H.list(fin(), fin('stuck'))); assert.match(H.results[0], /saw no changed file/);
  for (const [n, stand, progress] of [[7, false, true], [1, false, true], [1, true, false]]) { H = rig(t); H.n = 1; await H.set({ max: 1, stand, level: { state: 'failed', tests: null, first: 'TypeError: x is 1' }, start: { before: { state: 'failed', tests: null, failed: [], key: 'k', first: 'TypeError: x is 9', excerpt: 'x', ms: 5, exit: 1 }, old: [] } }); assert.equal((await H.play(H.list({ ...w(), does: h => { h.n = n; } }))).progress, progress, `${n} ${stand}`); }
  const most = async maxTokens => (await H.chain('agent/request', [{ agent: H.agent }], () => ({ maxTokens }))).maxTokens, wrote = outputTokens => H.emit('session/event', H.agent.session, { type: 'assistant/attempt', data: { usage: { inputTokens: 1, outputTokens } } });
  assert.equal(await most(4096), 4096); H = rig(t); await H.set(); assert.equal(await most(32_000), 20_000); await wrote(40_000); assert.equal(await most(32_000), 10_000); await wrote(30_000); assert.equal(await most(32_000), 8192, 'the last replies can still write a file');
  H = rig(t, { check: null }); await H.set({ look: { angle: 'words', wish: 'x' } }); assert.equal(await most(32_000), 12_500, 'a second look has 50,000');
  H = rig(t, { check: null }); await H.set(); H.jobs.push({ id: 'j', owner: 'another', status: 'running' }); await H.play(H.list(w(), fin())); assert.deepEqual([H.goal.phase, H.jobs[0].status, H.waits], ['complete', 'running', undefined]);
});

test('a find whose check was green when the look began: it is the check of the goal, no longer one that must stay green; an old one stays', async t => {
  const H = rig(t, { set: { by: 'look', byModel: true, start: { before: { state: 'failed', failed: [], tests: null, first: 'x' }, old: ['node t.js', 'node old.js'] } } }); await H.set(); await H.play(H.list(green(w()), fin()));
  assert.match(H.seen[0], /Check: `node t\.js`\nIt fails now/); assert.match(H.seen[0], /Must stay green: `node old\.js`\n/); assert.equal(H.goal.phase, 'complete');
});
test('the check of a goal that is also one of an earlier goal is saved with those that must stay green, when it was green at the start: other words may bring another check', async t => {
  for (const [state, old, saved] of [['green', ['node old.js', 'node t.js'], ['node old.js', 'node t.js']], ['red', ['node old.js', 'node t.js'], ['node old.js']], ['green', ['node old.js'], ['node old.js']]]) {
    const H = rig(t, { state }); await H.set({ old }); await H.turn(H.list({ text: 'So it is.' })); assert.deepEqual(facts('start')[0].old, saved, `${state}, ${old}`); assert.match(H.seen[0], /Must stay green: `node old\.js`\n/, 'its own check is not said twice');
  }
});
test('a goal that is paused while its end is written stays paused; one that cannot be armed again behind a cut reply is in the log', async t => {
  for (const last of [fin(), fin('stuck', 'I need the key.')]) { const H = rig(t); await H.set(); wire.host = what => { if (what === 'end') H.goal.phase = 'paused'; return null; }; await H.turn(H.list(green(w()), last)); assert.equal(facts('end').length, 1); assert.equal(H.goal.phase, 'paused'); }
  const H = rig(t); await H.set(); Object.defineProperty(H.goal, 'activation', { get: () => 'off', set: x => { if (x === 'armed') throw new Error('gone'); } }); await H.turn(H.list({ cut: true })); assert.deepEqual(H.out, ['strata-goal: the goal could not go on behind a cut reply: gone']);
});

test('all tests of the project get one minute before a look, which has six: then it begins', async t => {
  const H = rig(t, { check: null }), file = 'all.test.mjs'; writeFileSync(join(H.cwd, file), "import test from 'node:test';\n"); H.hang = true; let time = 0, begun = null;
  wire.host = call => ({ list: [[file, 'h']], texts: [['h', "import test from 'node:test';"]], packages: [] })[call] ?? null; t.mock.timers.enable({ apis: ['setInterval'] }); t.mock.method(performance, 'now', () => time);
  await H.set({ look: { angle: 'words', wish: 'x' }, versions: { base: 1, changes: H.cwd } }); const turn = H.turn(() => { begun ??= time; H.goal.phase = 'blocked'; return { text: 'x' }; }); while (begun === null && time < 400_000) { await new Promise(setImmediate); time += 500; t.mock.timers.tick(500); } await turn;
  assert.deepEqual(H.ran, [file]); assert.ok(begun >= 60_000 && begun < 90_000, String(begun)); assert.match(H.seen[0], /Somebody else has just done this goal/);
});

test('a reply takes at most a quarter of the window: at 32K a longer thought was gone behind the next summary', async t => {
  for (const [window, most] of [[16_384, 4095], [32_768, 8191], [65_536, 16_383], [131_072, 20_000], [null, 20_000]]) { const H = rig(t, { window }); await H.set(); await H.play(H.list(green(w()), fin())); assert.equal(H.limit, most, String(window)); }
});

test('changed files for a person: work first, fifty names at most, output is counted by its folder', () => {
  const work = Array.from({ length: 60 }, (_, i) => ({ path: `src/${i}.ts` })), made = ['web/dist/a.js', 'web/dist/b.js', 'bin/run.ps1'].map(path => ({ path, output: path.slice(0, path.lastIndexOf('/') + 1) }));
  assert.deepEqual(paths([...work, ...made]).slice(49), ['src/49.ts', 'web/dist/ (2)', 'bin/run.ps1']); assert.deepEqual([paths(), paths(null)], [[], []]);
});

test('web pages, search, files, finding and jobs switched off in the middle of a goal: the next call of such a tool does nothing and says so, the others go on; switched on again it counts again', async t => {
  const settings = join(mkdtempSync(join(tmpdir(), 'off-')), 's.json'), put = (...off) => writeFileSync(settings, JSON.stringify({ off })); put(); t.after(() => rmSync(dirname(settings), { recursive: true, force: true }));
  const web = { call: 'web_fetch', args: { url: 'https://example.invalid' } }, H = rig(t, { config: { shell: true, settings } }); await H.set(); await H.play(H.list({ ...web, does: () => put('fetch', 'files') }, web, w(), sh('dir'), { call: 'web_search', args: { queries: ['x'] }, does: () => put() }, green(w()), fin()));
  for (const i of [1, 2]) assert.match(H.results[i], /^Nothing was done: the person has just turned this tool off\./, String(i)); for (const i of [0, 3, 4]) assert.match(H.results[i], /^ran/, String(i)); assert.equal(H.goal.phase, 'complete');
  writeFileSync(settings, '{"off":['); const B = rig(t, { config: { shell: true, settings } }); await B.set(); await B.play(B.list(web, green(w()), fin())); assert.match(B.results[0], /^ran/, 'a file that cannot be read switches nothing off'); assert.equal(B.goal.phase, 'complete');
  assert.deepEqual(TOOLS.filter(x => !SWITCH[x]), ['result_range'], 'every tool of a goal has its switch'); assert.deepEqual([...new Set(Object.values(SWITCH))].filter(g => !TOOL_GROUPS.some(x => x.id === g)), []);
});
