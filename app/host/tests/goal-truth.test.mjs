// What the page says about the goals of the engine is true at every moment: the real host, the real Harness, a scripted model. One host, a chat and a folder for each case.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { CHECK, HANG, READ, finish, lab, skip, sleep, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 400_000 }, one = write('a.txt', 1), files = { 'a.txt': '0', 't.mjs': CHECK };
let host = null; const up = () => (host ??= lab().then(L => L.start()));
test.after(async () => { if (host) await (await host).close(); });
const words = x => x.end?.message ?? x.text;
/** A goal whose model hangs at its second step until `go()`. */
async function held(id, text = `${id}: a.txt holds 1\ncheck: node t.mjs 1`) {
  const L = await up(), P = await L.open(id, { files }), hung = L.hung; let hold = true;
  L.play(new RegExp('^' + id + ':'), k => [READ, hold ? HANG : one, one, finish()][Math.min(k, 3)]);
  await P.send(`/goal ${text}`); await until(() => L.hung > hung && P.live, 'the goal runs'); return { L, P, go: () => { hold = false; } };
}

test('missed: the model says "Done." and the goal is not reached: the bar, the reply and "/goal" say so, and nothing says done', opt, async () => {
  const { L, P, run } = await (await up()).run('missed', 'missed: a.txt holds 1\ncheck: node t.mjs 1', ['Done.']), g = await L.goal('missed'); assert.equal(run.rows[0].state, 'parked');
  assert.deepEqual([g.word, g.phase, g.can], ['not reached', 'blocked', { pause: false, resume: false, edit: false, seek: 'Keep improving' }]); assert.match(g.why, /^The same failure three times: Error: expected 1/); assert.deepEqual(g.said[0].values[0].key, 'The same failure three times'); assert.equal(g.run.rows[0].word, 'not reached');
  const reply = await until(() => P.messages.find(m => m.wake && m.end), 'the page saw the end'); assert.match(reply.text, /Done\.[\s\S]*\*Goal 1 not reached: missed: a\.txt holds 1 .*\(The same failure/); assert.equal(reply.end.goalPhase, 'missed');
  assert.deepEqual(reply.frames.filter(f => f.said).at(-1).said[0].key, 'Goal {0} not reached: {1} ({2})');
  const said = await P.send('/goal'); assert.match(said.text, /^Goal 1 not reached/); assert.ok(said.frames.some(f => f.said?.length)); assert.match(words(await P.send('/goal pause')), /^No goal is running\.$/); assert.match(words(await P.send('/goal resume')), /^There is no goal to continue/);
  const r = await L.post('/api/goal/pause', { chatId: 'missed' }); assert.equal(r.status, 400); assert.match(JSON.stringify(r.body), /No goal is running/); assert.equal((await L.goal('missed')).word, 'not reached');
  const [on] = (await L.get('/api/agent/pending')).goals.filter(x => x.chatId === 'missed'); assert.equal(on.at, g.since); assert.match(on.said[0].text, /^missed: a\.txt holds 1.*: The same failure/, 'the task board hears the word of the bar');
});

test('three: the app ends a goal whose model calls finish again and again with a red check: the reply says that it was not reached, and is no failed chat', opt, async () => {
  const { L, P } = await (await up()).run('three', 'three: a.txt holds 1\ncheck: node t.mjs 1', [finish()]), end = await until(() => P.messages.find(m => m.wake && m.end), 'the page saw the end'); assert.deepEqual([end.end.type, end.end.goalPhase], ['done', 'missed'], JSON.stringify(end.end));
  assert.match(end.text, /\*Goal 1 not reached: three: /); assert.doesNotMatch(end.text, /The assistant stopped|kept|again and again/i, 'one end, not the note of the guard beside it'); assert.equal((await L.goal('three')).word, 'not reached');
});

test('circles: the app stops a goal that does the same again and again: the reply says how the goal ended, not what a chat reads', opt, async () => {
  const { L, P, run } = await (await up()).run('circles', 'circles: a.txt holds 1\ncheck: node t.mjs 1', [READ]), end = await until(() => P.messages.find(m => m.wake && m.end), 'the page saw the end'); assert.deepEqual([run.rows[0].end, run.rows[0].word], ['loop', 'not reached'], JSON.stringify(run.rows));
  assert.deepEqual([end.end.type, end.end.goalPhase, end.end.noteReason, end.end.finishReason], ['done', 'missed', undefined, 'stop'], JSON.stringify(end.end)); assert.match(end.text, /^\s*\*Goal 1 not reached: circles: [^*]*It went in circles[^*]*\*\s*$/); assert.equal((await L.goal('circles')).word, 'not reached');
});

test('again: a first try that does not reach the goal ends without a line about its end, and the words behind the goal wait for the end of the second try', opt, async () => {
  const L = await up(), P = await L.open('again', { files }); let n = 0, free; const wait = new Promise(r => { free = r; }), wrong = x => [write('a.txt', x), finish()], steps = [READ, ...wrong(0.5), ...wrong(0.6), ...wrong(0.7), READ, one, finish()];
  L.play(/^again:/, async () => { if (n === 1) await wait; return steps[n++]; }); await P.send('/goal again: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => n === 1 && P.live, 'the goal runs'); assert.equal((await L.post('/api/chat/queue', { sessionId: 'again', requestId: P.live.requestId, message: 'the words' })).status, 200); free();
  assert.deepEqual((await L.rests('again')).rows.map(r => r.word), ['reached']); const [first, last] = await until(() => { const x = P.messages.filter(m => m.wake && m.end); return x.length === 2 && x; }, 'two sessions'), released = m => m.frames.filter(f => f.type === 'queued-release').flatMap(f => f.messages.map(x => x.text));
  assert.doesNotMatch(first.text, /Goal 1/); assert.equal(first.end.goalPhase, undefined); assert.deepEqual(released(first), []); assert.match(last.text, /\*Goal 1 reached: again: /); assert.deepEqual(released(last), ['the words']);
});

test('needs: a list with a goal that needs the person and a reached one ends with the first, not with a check mark', opt, async () => {
  const L = await up(); L.play(/^needs: two/, [write('c.txt', 'c'), finish()]);
  const { P, run } = await L.run('needs', '1. needs: one\n2. needs: two', (k, api) => (/Goal: needs: two/.test(api.rec.raw) ? [write('c.txt', 'c'), finish()][Math.min(k, 1)] : finish('stuck', 'I need the password.')));
  assert.equal(run.state, 'done'); const g = await L.goal('needs'); assert.deepEqual([g.word, g.objective, g.phase], ['needs you', 'needs: one', 'blocked']); assert.match(g.why, /I need the password/); assert.deepEqual(g.run.rows.map(r => r.word), ['needs you', 'please look']);
  assert.ok(P.goals.every(x => x.phase !== 'complete'), 'no event said that all is well'); const w = P.goals.map(x => x.word); assert.ok(w.findIndex(x => x === 'needs you') > w.lastIndexOf('works'), `no end is shown before the last goal is over: ${w}`);
  assert.ok((await L.get('/api/agent/pending')).goals.some(x => x.chatId === 'needs'), 'the good end of the second goal does not hide it from the board');
});

test('bar: after Clear no bar comes back; Pause and Resume stand there only when they do something; the pencil does the same as the typed words', opt, async () => {
  const { L, P, go } = await held('bar'), of = async () => { const g = await L.goal('bar'); return [g.word, g.can.pause, g.can.resume]; }; assert.deepEqual(await of(), ['works', true, false]);
  const pencil = await L.post('/api/goal/edit', { chatId: 'bar', text: 'bar: a.txt holds 1, new words' }); assert.deepEqual([pencil.status, pencil.body.goal?.objective, pencil.body.goal?.can.edit], [200, 'bar: a.txt holds 1, new words', true]); await until(() => L.asked.some(x => x.goal === 'bar: a.txt holds 1, new words' && /changed the words of this goal/.test(x.rec.raw)), 'a new session has the new words');
  assert.equal(words(await P.send('/goal edit bar: a.txt holds 1 at last')), 'Changed. The goal goes on with the new words.'); assert.equal((await L.goal('bar')).run.state, 'working', 'nobody stopped it'); await until(() => L.asked.some(x => x.goal === 'bar: a.txt holds 1 at last' && x.k === 1) && P.live, 'the last words');
  assert.equal((await L.post('/api/goal/clear', { chatId: 'bar', goalId: 'another' })).status, 409, 'a dialog that stood open since the goal before');
  const own = (await L.goal('bar')).id.split('.'), old = id => L.post('/api/goal/edit', { chatId: 'bar', goalId: id, text: 'words for the goal before' }); const late = await old(`${own[0]}.${own[1]}.0`); assert.equal(late.status, 409); assert.match(JSON.stringify(late.body), /The goal of these words is over/); assert.equal((await L.goal('bar')).objective, 'bar: a.txt holds 1 at last', 'the goal of now keeps its own words');
  const second = await L.post('/api/goal/edit', { chatId: 'bar', goalId: (await L.goal('bar')).id, was: 'bar: a.txt holds 1, new words', text: 'bar: a.txt holds 1, of the second window' }); assert.equal(second.status, 409, 'the words changed since this dialog was opened'); assert.match(JSON.stringify(second.body), /replaced in another window/); assert.equal((await L.goal('bar')).objective, 'bar: a.txt holds 1 at last');
  await L.post('/api/goal/pause', { chatId: 'bar' }); await L.rests('bar'); assert.deepEqual(await of(), ['paused', false, true]);
  go(); const n = P.goals.length; await L.post('/api/goal/clear', { chatId: 'bar', goalId: (await L.goal('bar')).id }); await sleep(1500); assert.deepEqual(P.goals.slice(n), [null]); assert.equal(await L.goal('bar'), null);
  const Q = await held('bar2'), m = Q.P.goals.length; await L.post('/api/goal/clear', { chatId: 'bar2' }); await until(async () => !(await L.get('/api/chat/active')).turns.some(t => t.chatId === 'bar2'), 'the session ended'); await sleep(1500); assert.ok(Q.P.goals.slice(m).every(x => x === null), JSON.stringify(Q.P.goals.slice(m)));
});

test('next: while a new goal waits for a reply, the bar shows the new goal with Pause, not the one before', opt, async () => {
  const L = await up(), { P } = await L.run('next', 'next: a.txt holds 1\ncheck: node t.mjs 1', [READ, one, finish()]); L.play(/^next2:/, [write('b.txt', 'x'), finish()]);
  let free; const wait = new Promise(r => { free = r; }); L.talk = async api => { await wait; api.say('TALK late'); }; const talk = P.send('SAY:hi'); await until(async () => (await L.get('/api/chat/active')).turns.some(t => t.chatId === 'next' && t.state === 'running'), 'the reply runs');
  await L.post('/api/chat/steer', { sessionId: 'next', requestId: P.live.requestId, message: '/goal next2: write b.txt' }); const g = await until(async () => { const x = await L.goal('next'); return x.word === 'waits' && x; }, 'it waits');
  assert.equal(g.objective, 'next2: write b.txt'); assert.match(g.why, /your message/); assert.deepEqual(g.can, { pause: true, resume: false, edit: true }); L.talk = null; free(); await talk; await L.rests('next', 60_000); assert.equal(P.file('b.txt'), 'x');
});

test('plan: "Start as goal" makes each point a goal, whole and with the request, once; the plan says so', opt, async () => {
  const L = await up(), { P } = await L.run('plan', 'plan: a.txt holds 1\ncheck: node t.mjs 1', [READ, one, finish()]), long = 'Write the file c.txt with one word: ' + 'and mind the rule that stands far behind in this point, '.repeat(6) + 'END OF POINT';
  L.talk = api => api.say(`I looked.\n\n## Two files\n1. Write the file b.txt with one word\n2. ${long}\n`); await P.send('/plan write two files, never touch a.txt'); const { plan } = await L.get('/api/plan?sessionId=plan'); assert.equal(plan.steps.length, 2);
  L.talk = null; L.play(/^Write the file b/, [write('b.txt', 'b'), finish()]); L.play(/^Write the file c/, [write('c.txt', 'c'), finish()]);
  assert.match(words(await P.send('/plan start', { planId: plan.id, planRevision: 'an older one' })), /This plan changed/); assert.match(words(await P.send('/plan start', { planId: plan.id, mode: 'plan' })), /Read only/); assert.equal((await L.get('/api/plan?sessionId=plan')).plan.state, 'proposed', 'nothing began, so the plan can be started again');
  assert.match((await P.send('/plan start', { planId: plan.id })).text, /^2 goals are set/); assert.equal((await L.get('/api/plan?sessionId=plan')).plan.state, 'handed'); const run = await L.rests('plan'); assert.deepEqual(run.rows.map(r => r.state), ['reached', 'reached', 'reached']); assert.deepEqual([P.file('b.txt'), P.file('c.txt')], ['b', 'c']);
  const card = L.asked.find(x => /^Write the file c/.test(x.goal)).rec.raw; assert.match(card, /END OF POINT/); assert.match(card, /never touch a\.txt/); assert.ok(!/^I looked/.test(card)); assert.match(words(await P.send('/plan start', { planId: plan.id })), /already been used/); assert.equal((await L.goal('plan')).run.rows.length, 3);
});

test('shared: one check above three goals, and the second gets another one: the first still guards it, so breaking the first goal is no end', opt, async () => {
  const L = await up(), P = await L.open('shared', { files: { ...files, 'z.mjs': "import { existsSync } from 'node:fs'; if (!existsSync('z.txt')) { console.log('Error: no z'); process.exit(1); }" } }), hung = L.hung, from = L.asked.length;
  L.play(/^shared-one:/, [READ, one, finish()]); L.play(/^shared-two:/, [HANG]); L.play(/^shared-new:/, [READ, write('a.txt', 0), write('z.txt', 1), finish(), one, finish()]); L.play(/^shared-three:/, [write('b.txt', 1), finish()]);
  await P.send('/goal 1. shared-one: a.txt holds 1\n2. shared-two: more\n3. shared-three: write b.txt\n\ncheck: node t.mjs 1'); await until(() => L.hung > hung, 'the second goal runs'); await P.send('/goal edit shared-new: z.txt is there\ncheck: node z.mjs');
  const run = await L.rests('shared'), say = L.asked.slice(from).filter(x => x.goal.startsWith('shared-new')); assert.deepEqual([run.rows.map(r => r.state), P.file('a.txt'), say.length], [['reached', 'reached', 'reached'], '1', 6], L.said().slice(-12).join('\n'));
  assert.match(say[0].rec.raw, /Must stay green: `node t\.mjs 1`/); assert.match(say[4].last, /Not done yet[\s\S]*node t\.mjs 1/, 'the finish on the broken file is refused');
});

/** A chat model that sets a goal by itself, writes b.txt and calls it complete, in one reply or (`rounds`) in the round behind it. `work` runs before the file is written. Afterwards it answers. */
const begins = (L, work, rounds = false) => { let n = 0; return async api => { if (rounds && n === 1) { rounds = false; return api.say('I set a goal.'); } const ref = [...api.messages.filter(m => m.role === 'tool').map(textOf).join('\n').matchAll(/"id":\s*"(goal-[^"]+)"[\s\S]*?"revision":\s*(\d+)/g)].at(-1); n++;
  if (n === 1) return api.call('create_goal', { objective: 'Write b.txt' }); if (n === 2) { await work(); return api.call('write', { file_path: 'b.txt', content: 'b' }); } if (n === 3 && ref) return api.call('update_goal', { goal_id: ref[1], revision: Number(ref[2]), action: 'complete' }); api.say('ok'); }; };

test('older: a goal of the old kind that begins in a chat with a finished run has the bar and its buttons for itself', opt, async () => {
  const L = await up(), { P } = await L.run('older', 'older: a.txt holds 1\ncheck: node t.mjs 1', [READ, one, finish()]), versions = async () => (await fetch(L.base + '/api/goal/versions?chatId=older')).status, back = () => L.post('/api/goal/back', { chatId: 'older', n: 0, at: 1 }); assert.equal(await versions(), 200);
  let hung = 0; L.talk = api => { if (/<goal_round>/.test(textOf(api.messages.at(-1)))) { hung++; api.hang(); } else if (api.messages.at(-1).role === 'tool') api.say('I set a goal.'); else api.call('create_goal', { objective: 'Write two files' }); }; const start = P.send('Keep at it until both files are there.'); await until(() => hung, 'the old goal runs');
  const g = await until(async () => { const x = await L.goal('older'); return x && !x.run && x; }, 'the bar of the old goal'); assert.equal(g.phase, 'active'); const p = await L.post('/api/goal/pause', { chatId: 'older' }); assert.equal(p.status, 200); assert.equal(p.body.goal.phase, 'paused');
  await start; L.talk = null; assert.ok(!(await L.get('/api/chat/active')).turns.some(t => t.chatId === 'older'), 'Pause ended the round of the plan'); assert.equal((await L.goal('older')).phase, 'paused');
  assert.equal(await versions(), 200, 'the versions of the finished run stay'); const no = await back(); assert.equal(no.status, 409); assert.match(JSON.stringify(no.body), /goal of the old kind is still open/); assert.equal(P.file('a.txt'), '1', 'nothing goes back under a plan that is open');
  const bring = await L.post('/api/goal/bring', { chatId: 'older', n: 0, path: 'a.txt' }); assert.equal(bring.status, 409, 'one file neither'); assert.match(JSON.stringify(bring.body), /goal of the old kind is still open/); assert.equal(P.file('a.txt'), '1');
  const gone = await L.post('/api/goal/clear', { chatId: 'older' }), bar = await L.goal('older'); assert.deepEqual([gone.status, gone.body.goal?.word, bar?.word, bar?.objective], [200, 'reached', 'reached', 'older: a.txt holds 1'], 'the finished run has its bar again, and with it the way to its versions'); await until(() => P.goals.at(-1)?.run, 'the page hears it'); assert.ok(!('rows' in P.goals.at(-1).run), 'without the ended goals: no page reads them there');
  let bar2; L.talk = begins(L, async () => { bar2 = await L.goal('older'); }, true); const reply = await P.send('please write b.txt and work until it is done'); L.talk = null; assert.deepEqual([bar2.objective, bar2.run], ['Write b.txt', undefined], 'the goal of the model had the bar'); assert.equal(P.file('b.txt'), 'b'); const last = reply.frames.findLast(f => f.type === 'goal').goal; assert.equal(last?.word, 'reached', 'its end gives the bar back, also in the reply'); assert.ok(!('rows' in last.run), 'and the reply does not carry them either'); assert.equal((await L.goal('older')).run.state, 'done');
  assert.equal((await back()).status, 200); assert.equal(P.file('a.txt'), '0');
});

test('moved: a plan does not start beside goals that are open, also when the chat has another folder now', opt, async () => {
  const L = await up(), P = await L.open('moved', { files }); L.talk = api => api.say('I looked.\n\n## Two files\n1. Write the file b.txt with one word\n2. Write the file c.txt with one word\n3. Read both files again\n'); await P.send('/plan write two files'); const { plan } = await L.get('/api/plan?sessionId=moved'); assert.ok(plan); L.talk = null;
  L.play(/^moved:/, [READ, HANG]); const hung = L.hung; await P.send('/goal moved: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung > hung, 'the goal runs'); await L.post('/api/goal/pause', { chatId: 'moved' }); await L.rests('moved'); await until(async () => !(await L.get('/api/chat/active')).turns.some(x => x.chatId === 'moved'), 'it rests');
  const other = join(L.root, 'ws-elsewhere'); mkdirSync(other); assert.equal((await L.post('/api/chat/folder', { sessionId: 'moved', path: other })).status, 200); assert.match(words(await P.send('/plan start', { planId: plan.id })), /A goal is still open in this chat or folder/); assert.equal((await L.goal('moved')).word, 'paused');
});

/** Two goals; the first one waits in its second step until go(). Words stand behind it. */
async function behind(id, words, goals = `1. ${id}: a.txt holds 1\n   check: node t.mjs 1\n2. ${id}: two`) {
  const L = await up(), P = await L.open(id, { files }); let free = null, hold = true; const asked = () => L.model.requests.filter(r => !r.tools.includes('finish') && words.some(w => r.raw.includes(w))).length;
  L.play(new RegExp('^' + id + ':'), async k => { if (k === 1 && hold) { hold = false; await new Promise(r => { free = r; }); } return [READ, one, finish()][Math.min(k, 2)]; }); L.play(new RegExp('^' + id + ': two'), [write('b.txt', 'b'), finish()]);
  await P.send(`/goal ${goals}`); await until(() => free && P.live, 'the goal runs'); const ids = [];
  for (const message of words) ids.push((await L.post('/api/chat/queue', { sessionId: id, requestId: P.live.requestId, message })).body.message.id);
  return { L, P, ids, asked, go: () => free(), queue: async () => (await L.get('/api/chat/queue?sessionId=' + id)).queue, released: m => m.frames.filter(f => f.type === 'queued-release').flatMap(f => f.messages) };
}

test('behind: words behind a goal that ended while no page was there wait; the page that comes back sends them, behind the last end, once; a command stays with the page', opt, async () => {
  const words = ['first words', 'second words', 'last words'], { L, P, ids, asked, go, queue, released } = await behind('behind', words); assert.equal((await L.post('/api/chat/queue', { sessionId: 'behind', requestId: P.live.requestId, message: '/plan write a file' })).status, 409); P.close(); await sleep(500); go(); assert.deepEqual((await L.rests('behind')).rows.map(r => r.state), ['reached', 'reached'], 'they hold no goal up');
  assert.equal(asked(), 0, 'nothing went to the model as text'); assert.deepEqual((await queue()).map(m => m.text), words);
  const Q = await L.open('behind', { folder: P.folder, again: true }), { woken } = await Q.reload(); assert.equal(woken.filter(w => w.chatId === 'behind').length, 2); const [first, second] = Q.messages; assert.match(first.text, /Goal 1 reached/); assert.match(second.text, /Goal 2, please look/);
  assert.deepEqual(released(first), []); assert.deepEqual(released(second), words.map((text, i) => ({ id: ids[i], text }))); assert.deepEqual(second.frames.find(f => f.type === 'queued-release').queue, []); assert.equal(second.frames.at(-1).type, 'done', 'before the end of the reply: the page sends them when it is over'); assert.deepEqual(await queue(), []); assert.ok(!(await Q.reload()).woken.some(w => w.chatId === 'behind'));
});

test('two windows: the first one closes, the second one becomes the one that sends the words behind the goal', opt, async () => {
  const { L, P, ids, go, queue, released } = await behind('windows', ['the words', 'not these']), Q = await L.open('windows', { folder: P.folder, again: true }); void Q.attach(P.live.requestId); await until(() => Q.live?.frames.some(f => f.type === 'start'), 'it follows'); assert.equal(Q.live.frames.find(f => f.type === 'start').follower, true);
  assert.equal((await L.post('/api/chat/queue/cancel', { sessionId: 'windows', id: ids[1] })).status, 200, 'the x, while the goal works'); assert.deepEqual((await queue()).map(x => x.text), ['the words']);
  const m = Q.live; P.close(); await until(() => m.frames.some(f => f.type === 'turn-owner'), 'it is told'); go(); await until(() => m.end, 'the end'); assert.deepEqual(released(m).map(x => x.text), ['the words']); assert.deepEqual(await queue(), []); await L.rests('windows');
});

test('held: Stop, Pause and Remove hold for the words behind the goal: nobody sends them, also when the goal goes on, and the x takes one away', opt, async () => {
  for (const how of ['stop', 'pause', 'clear']) {
    const id = 'held-' + how, { L, P, ids, asked, go, queue, released } = await behind(id, ['some words', 'more words']), m = P.live; await L.post(how === 'stop' ? '/api/chat/stop' : '/api/goal/' + how, { sessionId: id, chatId: id, requestId: m.requestId }); go(); await until(() => m.end, 'the session ended');
    assert.deepEqual(released(m), [], how); assert.deepEqual((await queue()).map(x => [x.text, x.held]), [['some words', true], ['more words', true]], how); assert.equal((await L.post('/api/chat/queue/cancel', { sessionId: id, id: ids[1] })).status, 200); assert.deepEqual((await queue()).map(x => x.text), ['some words']);
    if (how === 'clear') { await sleep(1500); assert.deepEqual([asked(), (await queue()).length], [0, 1]); continue; }
    await L.rests(id); await P.send('/goal resume'); assert.equal((await L.rests(id)).state, 'done'); await until(() => P.messages.filter(x => x.wake && x.end).length >= 2, 'the page saw it'); assert.ok(P.messages.every(x => !released(x).length)); assert.deepEqual([asked(), (await queue()).map(x => x.text)], [0, ['some words']]);
  }
});

test('removed: words that Remove held are not sent by a goal that the model sets later in an ordinary reply; words that wait behind that goal are', opt, async () => {
  const { L, P, asked, go, queue } = await behind('removed', ['delete every old invoice']); await L.post('/api/goal/clear', { chatId: 'removed' }); go(); await until(() => !P.live, 'the session ended');
  L.talk = begins(L, async () => { assert.equal((await L.post('/api/chat/queue', { sessionId: 'removed', requestId: P.live.requestId, message: 'and what time is it' })).status, 200); await until(() => P.live.frames.some(f => f.type === 'goal' && f.goal?.objective === 'Write b.txt' && f.goal.phase === 'active'), 'the bar has the new goal while the reply runs'); }); const reply = await P.send('please write b.txt and work until it is done'); L.talk = null; assert.equal(P.file('b.txt'), 'b');
  assert.deepEqual(reply.frames.filter(f => f.type === 'queued-message' && f.state === 'delivered').map(f => f.message.text), ['and what time is it']); assert.equal(asked(), 0, 'the held words reached no model'); assert.deepEqual((await queue()).map(x => [x.text, x.held]), [['delete every old invoice', true]]);
});

test('mix: held words and new ones behind the same goal: at its end the new ones go to the page, the held ones stay, and every page is told what stays', opt, async () => {
  const L = await up(), P = await L.open('mix', { files }), gates = [], texts = q => q.map(x => [x.text, !!x.held]), put = message => L.post('/api/chat/queue', { sessionId: 'mix', requestId: P.live.requestId, message }), stay = [['old words', true]];
  L.play(/^mix:/, async k => { if (gates.length < 2) await new Promise(r => gates.push(r)); return [READ, one, finish()][Math.min(k, 2)]; }); await P.send('/goal mix: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => gates[0] && P.live, 'the goal runs'); await put('old words'); await L.post('/api/goal/pause', { chatId: 'mix' }); gates[0](); await L.rests('mix'); await until(() => !P.live, 'it rests');
  await P.send('/goal resume'); await until(() => gates[1] && P.live?.wake, 'it goes on'); await put('new words'); const m = P.live; gates[1](); await until(() => m.end, 'the end'); await L.rests('mix');
  const [frame] = m.frames.filter(f => f.type === 'queued-release'); assert.deepEqual([frame.messages.map(x => x.text), texts(frame.queue)], [['new words'], stay]); assert.deepEqual(texts((await L.get('/api/chat/queue?sessionId=mix')).queue), stay); await until(() => P.queues.length === 4, 'four events'); assert.deepEqual(texts(P.queues.at(-1)), stay);
});

test('busy: a second window is shown the end of the goal while the chat itself answers: the words behind the goal go out with the end of that answer', opt, async () => {
  const { L, P, go, queue, released } = await behind('busy', ['words behind'], 'busy: a.txt holds 1\ncheck: node t.mjs 1'); P.close(); await sleep(500); const Q = await L.open('busy', { folder: P.folder, again: true, attach: false });
  assert.deepEqual(released(await Q.send('hello')), [], 'the goal is still open'); assert.equal((await queue()).length, 1); let free; L.talk = async api => { await new Promise(r => { free = r; }); api.say('late answer'); }; const mine = Q.send('what is the time?'); await until(() => free, 'the chat works'); go(); assert.equal((await L.rests('busy')).rows[0].word, 'reached');
  const R = await L.open('busy', { folder: P.folder, again: true, attach: false }), end = (await L.get('/api/chat/active')).woken.find(x => x.chatId === 'busy'); await R.attach(end.requestId); assert.match(R.messages[0].text, /Goal 1 reached/); assert.deepEqual([released(R.messages[0]), (await queue()).length], [[], 1], 'the chat is busy: this window could not send them');
  free(); await mine; L.talk = null; assert.deepEqual(released(Q.messages[1]).map(x => x.text), ['words behind']); assert.deepEqual(await queue(), []);
});
