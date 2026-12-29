// The person's chat goes first: on a model with one slot a goal stops at its next step and goes on behind the reply; a chat that needs another Harness gets it.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { CHECK, HANG, READ, bench, finish, skip, sleep, textOf, until, write } from './helpers/goal-rig.mjs';
const opt = { skip, timeout: 300_000 }, files = { 'a.txt': '0', 't.mjs': CHECK }, GOAL = 'a.txt holds 1\ncheck: node t.mjs 1', local = slots => m => [{ id: 'inst-1', label: 'Scripted', baseUrl: m, modelId: 'scripted-model', context: 32768, slots }];
const kinds = (L, from) => L.model.requests.slice(from).filter(r => r.tools.length).map(r => (r.tools.includes('finish') ? 'goal' : 'chat')), chat = L => L.agent.runTurn({ chatId: 'talk', workspacePath: L.dir, choice: { instanceId: 'inst-1' }, mode: 'bypass', message: 'look three times', history: [], onFrame: f => L.frames.push(f), signal: new AbortController().signal });
const TOOLS = off => ({ search: { provider: 'builtin', key: '' }, webWithoutAsking: false, browserEnabled: false, browserPath: null, browserCli: null, servers: {}, hasInstructionTools: false, hasCommandTools: false, runAsAdminEnabled: false, blockedFolders: [], toolFile: null, off: new Set(off ? ['fetch'] : []) });
/** A goal of nine files. A chat of three looks begins behind the second one. */
async function both(t, slots, more = {}) {
  let url = ''; const L = await bench(t, { files, ...more, localInstances: () => local(slots)(url) }); url = L.model.url; L.frames = []; const seen = L.seen = new Set(); let talk = null;
  L.talk = async api => { const n = api.messages.filter(m => m.role === 'assistant').length; if (slots === 1 || more.tools) await sleep(700); else if (n === 1) await until(() => kinds(L, talk.from).filter(x => x === 'goal').length >= 2, 'the goal works beside the chat', 60_000); return n < 3 ? api.call(...READ) : api.say('Looked.'); };
  L.play(/./, async k => { if (k === 2) { if (!talk) { talk = { from: L.model.requests.length, end: chat(L) }; if (slots === 1) await sleep(1500); else if (!more.tools) await until(() => kinds(L, talk.from).includes('chat'), 'the chat asks'); } } return !k ? READ : k < 8 ? write('b.txt', k) : k === 8 ? write('a.txt', 1) : finish(); });
  L.goals.command('c', GOAL, { dir: L.dir, opts: { mode: 'bypass', choice: { instanceId: 'inst-1' } } });
  const run = await until(() => { const v = L.goals.view('c'); seen.add(`${v.word}: ${v.why ?? ''}`); return ['done', 'paused'].includes(v.run.state) && v.run; }, () => 'the run rests: ' + [...seen].join(' | ') + L.logs.slice(-6).join('\n') + JSON.stringify(L.frames.slice(-3)), 60_000); const out = await talk.end; return { L, run, talk: kinds(L, talk.from), out, seen: [...seen] };
}

test('one slot: the goal waits at its next step until the reply is there, the bar says why, and nothing is used up', opt, async t => {
  const { run, talk, seen } = await both(t, 1), last = talk.lastIndexOf('chat'); assert.equal(talk.filter(x => x === 'chat').length, 4);
  assert.ok(talk.slice(0, last).filter(x => x === 'goal').length <= 1, talk.join(' ')); assert.ok(talk.slice(last).includes('goal')); assert.ok(seen.includes('waits: Your chat goes first'), seen.join(' | '));
  assert.deepEqual([run.state, run.rows[0].state, run.rows[0].steps, run.rows[0].part], ['done', 'reached', 10, 1], JSON.stringify(run.rows));
});
test('two slots: both work at the same time', opt, async t => {
  const { L, run, talk, seen } = await both(t, 2), last = talk.lastIndexOf('chat'); assert.ok(talk.slice(0, last).filter(x => x === 'goal').length >= 2, talk.join(' ')); assert.ok(!seen.some(s => /goes first/.test(s))); assert.equal(run.rows[0].state, 'reached', JSON.stringify(run.rows) + L.asked.at(-1).last);
});
test('a chat with new Tools settings gets its new Harness while a goal works; the goal goes on in its session', opt, async t => {
  let off = false; const { L, run, out } = await both(t, 2, { tools: () => TOOLS(off), restartWaitMs: 20_000, onWake: () => { off = true; } });
  assert.ok(!out?.error && !L.frames.some(f => f.type === 'error'), JSON.stringify(L.frames.filter(f => f.type === 'error'))); assert.deepEqual([run.rows[0].state, run.rows[0].part, L.goals.rows.goals(run.id)[0].tries.length], ['reached', 1, 1]); assert.equal(L.goals.get('c').ends, 0, 'no accident'); assert.equal(new Set(L.agent.sessionInventory().filter(s => s.sessionId.startsWith('session-goal-')).map(s => s.sessionId)).size, 1);
  const goal = L.model.requests.filter(r => r.tools.includes('finish')); assert.ok(goal[0].tools.includes('web_fetch')); assert.ok(!goal.at(-1).tools.includes('web_fetch'), 'the new settings count for the goal too'); assert.ok(goal.some(r => /This goal was interrupted: Another chat went first/.test(r.raw)), goal.map(r => /was interrupted[^\\]{0,80}/.exec(r.raw)?.[0]).join(' | ') + L.logs.join('\n'));
});
/** One slot. A chat of the person begins in the middle of a goal; L.talk plays it. */
async function beside(t, talk, more = {}, mode = 'bypass') {
  let url = ''; const L = await bench(t, { files: { ...files, 'long.mjs': "import { existsSync } from 'node:fs'; setInterval(() => existsSync('go.txt') && process.exit(0), 100);" }, localInstances: () => local(more.slots ?? 1)(url), ...more }); url = L.model.url; L.frames = []; L.talk = talk;
  L.play(/./, async (k, api) => { if (k === 1 && !L.end) { L.begin?.(); L.end = L.agent.runTurn({ chatId: 'talk', workspacePath: L.dir, choice: { instanceId: 'inst-1' }, mode, message: 'look', history: [], onFrame: f => L.frames.push(f), signal: new AbortController().signal }).then(r => r, e => ({ error: e.message })); if (L.first) return L.first; await sleep(1500); } return !k ? READ : k < 4 ? write('b.txt', k) : k === 4 ? write('a.txt', 1) : finish(); });
  L.start = () => L.goals.command('c', GOAL, { dir: L.dir, opts: { mode: 'bypass', choice: { instanceId: 'inst-1' } } }); L.turn = () => L.agent._debug().chats.get('talk')?.turn; L.ahead = () => L.agent.goesFirst({ instanceId: 'inst-1' }); L.reached = async () => assert.equal((await L.rests('c', 45_000)).rows[0].state, 'reached'); return L;
}
const once = api => !api.messages.some(m => m.role === 'assistant');
for (const [what, mode, call] of [['a question', 'bypass', ['ask_user_question', { questions: [{ id: 'q1', question: 'Which colour?', header: 'Colour', options: [{ label: 'red', description: 'r' }, { label: 'blue', description: 'b' }], multiSelect: false }] }]], ['a card', 'manual', ['write', { file_path: 'x.txt', content: '1' }]]]) test(`one slot: a chat that waits for the person with ${what} holds no goal up while its page is open`, opt, async t => {
  const L = await beside(t, api => (once(api) ? api.call(...call) : api.say('Done.')), {}, mode); L.start(); await until(() => !!L.end, 'the chat'); await L.reached(); assert.ok(L.turn(), 'the chat still waits'); assert.ok(!L.frames.some(f => f.type === 'done')); await L.agent.stop('talk'); await L.end;
});
test('one slot: a command of the chat that runs for over a minute holds no goal up; a request that is silent for as long does', opt, async t => {
  let free = null; const L = await beside(t, async api => { if (once(api)) return api.call(process.platform === 'win32' ? 'pwsh' : 'bash', { command: 'node long.mjs', description: 'long' }); await new Promise(r => { free = r; }); return api.say('Done.'); });
  L.start(); await until(() => L.frames.some(f => f.type === 'agent-tool' && f.tool.state === 'running'), 'the command', 30_000); assert.equal(L.ahead(), 'wait', 'its next request comes soon'); assert.equal(L.agent.goesFirst({ instanceId: 'inst-2' }), null, 'a goal on another model'); const asked = L.asked.length; await sleep(1500); assert.ok(L.asked.length <= asked + 1);
  L.turn().lastActivity -= 61_000; assert.equal(L.ahead(), null); L.turn().compacting = true; assert.equal(L.ahead(), 'wait', 'the chat is summed up'); L.turn().compacting = false; const long = setInterval(() => { if (L.turn()) L.turn().lastActivity = Date.now() - 61_000; }, 200); try { await L.reached(); } finally { clearInterval(long); } assert.ok(L.turn(), 'the command still runs'); writeFileSync(join(L.dir, 'go.txt'), ''); await until(() => free, 'the chat asks again', 30_000); L.turn().lastActivity -= 61_000; assert.equal(L.ahead(), 'wait', 'the model reads its prompt'); free(); await L.end; assert.equal(L.ahead(), null);
});
test('one slot: a helper of the chat whose request is silent for over a minute holds the goal up too', opt, async t => {
  let free = null; const L = await beside(t, async api => { if (api.messages.some(m => m.role === 'user' && /HELPER please/.test(textOf(m)))) { await new Promise(r => { free = r; }); return api.say('Seen.'); } return once(api) ? api.call('subagent', { description: 'Look', prompt: 'HELPER please' }) : api.say('I wait.'); });
  L.start(); await until(() => free && L.turn() && !L.turn().asking, () => 'the helper works, the chat waits: ' + L.frames.map(f => f.type).join(), 30_000); L.turn().lastActivity -= 61_000; assert.equal(L.ahead(), 'wait'); assert.equal(L.agent.goesFirst({ instanceId: 'inst-2' }), null, 'a goal on another model'); free(); await L.end; await L.reached();
});
test('new Tools settings while one step of the goal takes longer than the chat waits: the step is cut, the chat is answered, the goal goes on and nothing is used up', opt, async t => {
  let off = false; const L = await beside(t, api => api.say('Here.'), { slots: 2, restartWaitMs: 3000, tools: () => TOOLS(off) }); L.first = HANG; L.begin = () => { off = true; }; L.start(); await until(() => !!L.end, 'the chat'); const out = await L.end;
  assert.ok(!out?.error && !L.frames.some(f => f.type === 'error'), JSON.stringify([out?.error, L.frames.filter(f => f.type === 'error')])); await L.reached(); assert.deepEqual([L.goals.get('c').ends, L.goals.get('c').fails, L.goals.rows.goals(L.goals.get('c').id)[0].tries.length], [0, 0, 1]);
});
test('new Tools settings while a goal and another chat of the person work: the chat is refused as before, and no step of the goal is cut', opt, async t => {
  let off = false, free = null; const L = await beside(t, async api => { await new Promise(r => { free = r; }); return api.say('Here.'); }, { slots: 2, restartWaitMs: 3000, tools: () => TOOLS(off) }); L.first = HANG; L.begin = () => { off = true; };
  const other = L.agent.runTurn({ chatId: 'other', workspacePath: L.dir, choice: { instanceId: 'inst-1' }, mode: 'bypass', message: 'look', history: [], onFrame: () => {}, signal: new AbortController().signal }); await until(() => free, 'the other chat asks', 30_000);
  L.start(); await until(() => !!L.end, 'the chat'); const { error } = await L.end; assert.match(error ?? '', /new Tools settings are not in use yet/); assert.ok(!L.model.requests.some(r => /Another chat went first/.test(r.raw))); assert.equal(L.goals.get('c').state, 'working'); await L.goals.pause('c'); free(); await other;
});
test('Stop of the person while the session ends for another chat, or for new words of the goal: the goal stays stopped', async t => {
  for (const how of ['chat', 'edit']) {
    const root = mkdtempSync(join(tmpdir(), 'first-')); let o = null, end = null, talks = null; const chain = createGoalChain({ root: join(root, 'data'), ahead: () => talks, stopGoal: async () => { o.onCall('stop'); }, runGoal: x => { o = x; return new Promise(r => { end = r; }); } });
    chain.command('c', 'a', { dir: root, opts: { mode: 'bypass' } }); const pass = chain.tick(); await sleep(20);
    if (how === 'chat') { talks = 'stop'; o.onCall('first'); talks = null; } else chain.command('c', 'edit b', { dir: root, opts: { mode: 'bypass' } }); assert.equal(chain.get('c').state, 'working', 'our own stop'); o.onCall('stop'); assert.equal(chain.get('c').state, 'paused', how); end({ end: 'stopped' }); await pass; await sleep(30); assert.deepEqual([chain.get('c').state, chain.get('c').why, chain.working()], ['paused', 'You stopped it', null], how);
    chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 });
  }
});
test('between two goals, and for a chat that begins while the next one waits: the end of the reply starts it at once', async t => {
  const root = mkdtempSync(join(tmpdir(), 'first-')), calls = []; let talks = null, clock = 1e6;
  const chain = createGoalChain({ root: join(root, 'data'), now: () => clock, ahead: () => talks, runGoal: async o => { calls.push(o.goal.seq); talks = 'wait'; assert.equal(o.onCall('first'), true); assert.equal(chain.view('c').why, 'Your chat goes first'); assert.equal(chain.view('c').since, null, 'not since the start of the goal'); talks = null; assert.equal(o.onCall('first'), false); assert.equal(chain.view('c').word, 'works'); if (o.goal.seq === 1) talks = 'wait'; return { end: 'ended', phase: 'complete', label: 'look', why: 'seen', files: [] }; } });
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); chain.command('c', '1. a\n2. b', { dir: root, opts: { mode: 'bypass' } });
  for (let i = 0; i < 5; i++) { await chain.tick(); await sleep(5); } assert.deepEqual(calls, [1]); assert.equal(chain.view('c').why, 'Your chat goes first');
  talks = null; await chain.tick(); assert.deepEqual(calls, [1]); await chain.tick('talk'); await sleep(20); assert.deepEqual(calls, [1, 2]);
});
