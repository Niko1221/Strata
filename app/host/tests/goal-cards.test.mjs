// What a person does while a goal of the engine works: cards of two sessions at once, a message to it, a message behind it, a page that goes and comes back.
import test from 'node:test';
import assert from 'node:assert/strict';
import { CHECK, READ, bench, finish, lab, skip, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 600_000 };

test('cards of the goal and of the chat at the same time: each answer reaches its own session', opt, async t => {
  const L = await bench(t, { modes: ['bypass', 'manual'], files: { 'a.txt': '0', 't.mjs': CHECK } }), cards = [], see = who => f => { if (f.type === 'agent-tool' && f.tool.state === 'proposed') cards.push({ who, ...f.tool }); };
  L.play(/./, [READ, write('a.txt', 1), finish()]); L.talk = api => (api.messages.some(m => m.role === 'tool') ? api.say('TALK ok') : api.call(...write('b.txt', 'b')));
  L.goals.command('c', 'a.txt holds 1\ncheck: node t.mjs 1', { dir: L.dir, opts: { mode: 'manual' } });
  const wake = await until(() => L.wakes[0], 'the goal wakes the page', 90_000); assert.equal(wake.chat, 'c'); void L.agent.attach({ chatId: 'c', requestId: wake.requestId, onFrame: see('goal'), signal: new AbortController().signal });
  await until(() => cards.some(c => c.who === 'goal'), 'the card of the goal', 60_000);
  const talk = L.agent.runTurn({ chatId: 'c', requestId: 'req-talk', workspacePath: L.dir, message: 'write b', mode: 'manual', onFrame: see('chat') }); await until(() => cards.some(c => c.who === 'chat'), 'the card of the chat', 60_000);
  const [g, c] = ['goal', 'chat'].map(who => cards.findLast(x => x.who === who)), say = (card, requestId, decision) => L.agent.approve({ chatId: 'c', requestId, callId: card.id, approvalKey: card.approvalKey, decision });
  const waits = L.agent.pendingAll(); assert.ok(waits.every(x => x.chatId === 'c')); assert.equal(waits.flatMap(x => x.pending).length, 2); assert.equal(L.agent.pendingFor('c').length, 2);
  await assert.rejects(async () => say(g, 'req-talk', 'approve'), /no longer waiting|changed/, 'the key of one session opens nothing in the other'); assert.equal(L.file('a.txt'), '0');
  await say(c, 'req-talk', 'deny'); await talk; assert.equal(L.file('b.txt'), null); assert.equal(L.file('a.txt'), '0', 'the answer to the chat let nothing of the goal through');
  // from here on every card of the goal is allowed
  let from = cards.length; const next = setInterval(() => { for (; from < cards.length; from++) if (cards[from].who === 'goal') void say(cards[from], wake.requestId, 'approve').catch(() => {}); }, 100); t.after(() => clearInterval(next));
  await say(g, wake.requestId, 'approve'); const run = await L.rests('c'); assert.equal(run.rows[0]?.state, 'reached', JSON.stringify(run)); assert.equal(L.file('a.txt'), '1');
});

test('a message to the goal, one behind it, a reload in the middle, an end that nobody saw', opt, async () => {
  const L = await lab(); let hold = true;
  try {
    await L.start(); const P = await L.open('use', { files: { 'a.txt': '0', 't.mjs': CHECK } }), post = (path, message) => L.post('/api/chat/' + path, { sessionId: 'use', requestId: P.live.requestId, message });
    L.play(/use:/, async (k, api) => { if (k !== 1) return [READ, null, finish()][Math.min(k, 2)]; L.hung++; await until(() => !hold || api.closed(), 'let go', 120_000); return write('a.txt', 1); });
    await P.send('SAY:first words'); await P.send('/goal use: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.hung && P.live?.frames.some(f => f.type === 'agent-tool'), 'the goal works and the page sees its cards');
    assert.equal((await post('steer', 'please hurry')).status, 200); const q = await post('queue', 'SAY:queued words'); assert.equal(q.status, 200, JSON.stringify(q.body));
    // the page is loaded again: it finds the goal's turn under its own name and follows it
    P.close(); const Q = await L.open('use', { again: true }), a = await Q.reload(); assert.deepEqual([...new Set(a.turns.map(x => x.chatId))], ['use']); await until(() => Q.live, 'the new page follows');
    Q.close(); await new Promise(r => setTimeout(r, 500)); hold = false; assert.equal((await L.rests('use', 90_000)).rows[0].state, 'reached');           // and goes away before the end
    assert.ok(L.asked.some(x => /please hurry/.test(x.rec.raw)), 'the message reached the goal');
    await L.killHost(); await L.start(); const R = await L.open('use', { again: true }), woken = (await R.reload()).woken; assert.equal(woken.length, 1); assert.match(R.messages.map(m => m.text).join(), /Goal 1 reached: use: a\.txt holds 1/); assert.ok(!L.model.requests.some(r => /SAY:queued words/.test(r.raw)), 'nobody sent the words behind the goal'); assert.deepEqual(R.messages[0].frames.findLast(f => f.type === 'queued-release')?.messages.map(m => m.text), ['SAY:queued words'], 'the page that comes back gets them');
    assert.equal((await R.reload()).woken.length, 0, 'shown once'); assert.match((await R.send('SAY:again')).text, /TALK ok/); const last = L.model.requests.at(-1).raw; assert.match(last, /first words/, 'the chat goes on in its own session'); assert.match(last, /Goal 1 reached/);
    assert.doesNotMatch(last, /please hurry/);
  } finally { await L.close(); }
});
