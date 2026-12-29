// What a person reads at the end of a goal, what a goal survives and what it does not accept, and a goal that the model began in an ordinary message: it is run, paused and ended like a typed one.
// One Harness for all tests: each chat has its own case, the scripted model finds it by the word CASE:<name> in the conversation.
import test, { after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { goalRefusal, goalVerb } from '../server/agent/agent-bridge.mjs';
import { openBridge, skip, until, wait } from './helpers/goals-rig.mjs';

const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join(' ');
const words = out => out.filter(f => f.type === 'delta').map(f => f.text).join('');
const all = out => words(out) + ' ' + (out.at(-1).message ?? '');
const ways = out => (all(out).match(/\/goal resume/g) ?? []).length;
const CONTINUE = /say .?continue|send your message again/i;
const win = process.platform === 'win32', shell = (command, more = {}) => ({ call: [win ? 'pwsh' : 'bash', { command, description: 'Run it', ...more }] });
const goalIn = results => results.findLast(x => /"id"\s*:\s*"goal-/.test(x));
const claim = g => ({ call: ['update_goal', { goal_id: /"id"\s*:\s*"([^"]+)"/.exec(g)[1], revision: Number(/"revision"\s*:\s*(\d+)/.exec(g)[1]), action: 'complete' }] });
/** get_goal, update_goal complete, closing words. */
const finish = c => !c.results.length ? { call: ['get_goal', {}] } : /"phase"\s*:\s*"complete"/.test(c.results.at(-1)) ? { say: 'Done.' } : /"id"\s*:\s*"goal-/.test(c.results.at(-1)) ? claim(c.results.at(-1)) : { call: ['get_goal', {}] };
/** The model sets the goal itself. After that `next` decides. */
const own = next => c => (c.inGoal ? next(c) : c.results.length ? { say: 'I set a goal.' } : { call: ['create_goal', { objective: 'write the report', max_goal_rounds: 12 }] });

const isDone = results => /"phase"\s*:\s*"complete"/.test(results.at(-1) ?? '');
const REFUSE = { status: 400, error: 'the model file is damaged' };
const cases = {}, seen = {};
let shared, close;
after(() => close?.());
async function open() {
  if (shared) return shared;
  const server = createServer(async (req, res) => {
    const json = (code, body) => { res.writeHead(code, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    if (req.method === 'GET') return json(200, req.url.endsWith('/models') ? { object: 'list', data: [{ id: 'scripted-model', object: 'model' }] } : { ok: true });
    let raw = ''; for await (const c of req) raw += c;
    if (req.url.endsWith('/count_tokens')) return json(404, { error: 'no count' });
    const body = JSON.parse(raw), messages = body.messages ?? [], name = /CASE:(\w+)/.exec(raw)?.[1];
    let act = { say: 'A title' };
    if (body.tools?.length && cases[name]) {
      const at = messages.findLastIndex(m => m.role === 'user' && (/<goal_round>/.test(textOf(m)) || /ASK/.test(textOf(m)))), ask = textOf(messages[at]);
      const n = seen[name] = (seen[name] ?? 0) + 1;
      act = cases[name]({ n, ask, raw, inGoal: /<goal_round>/.test(ask), round: Number(/Round: (\d+)\//.exec(ask)?.[1] ?? 0), results: messages.slice(at + 1).filter(m => m.role === 'tool').map(textOf), tools: messages.filter(m => m.role === 'tool').map(textOf) });
    }
    if (act.status) return json(act.status, { error: { message: act.error, type: 'server_error' } });
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    const line = x => { if (!res.destroyed) res.write(`data: ${JSON.stringify({ id: 'c', object: 'chat.completion.chunk', created: 0, model: body.model, ...x })}\n\n`); };
    const send = (delta, finish = null) => line({ choices: [{ index: 0, delta, finish_reason: finish }] });
    send({ role: 'assistant', content: act.cut ?? act.say ?? '' });
    for (let i = 0; i < (act.slow ?? 0) && !res.destroyed; i++) { send({ content: `w${i} ` }); await wait(40); }
    if (act.call) send({ tool_calls: [{ index: 0, id: `call_${name}_${seen[name]}`, type: 'function', function: { name: act.call[0], arguments: JSON.stringify(act.call[1]) } }] });
    send({}, 'cut' in act ? 'length' : act.call ? 'tool_calls' : 'stop');
    line({ choices: [], usage: { prompt_tokens: Math.ceil(raw.length / 4), completion_tokens: 10, total_tokens: Math.ceil(raw.length / 4) + 10 } });
    res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const dir = mkdtempSync(join(tmpdir(), 'goal-words-')), bar = {}, wakes = [];
  const r = openBridge({ url: `http://127.0.0.1:${server.address().port}/v1` }, dir, { onGoal: (chatId, goal) => { bar[chatId] = goal?.phase ?? null; }, onWake: chatId => wakes.push(chatId) });
  close = (async () => { await r.bridge.close(); server.closeAllConnections?.(); await new Promise(done => server.close(done)); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return shared = { ...r, bar, wakes, phase: async chatId => (await r.view(chatId))?.phase };
}
const O = { skip, timeout: 90_000 };
const ASK = name => `ASK CASE:${name} keep at it until the report is done`;

test('each sentence that pauses a goal or a step names the way on and is there in ten languages', () => {
  const read = p => readFileSync(new URL(p, import.meta.url), 'utf8'), bridge = read('../server/agent/agent-bridge.mjs') + read('../server/agent/turn-guard.mjs');
  const catalogs = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'].map(l => ({ ...JSON.parse(read(`../src/locales/${l}.json`)), ...JSON.parse(read(`../src/locales/dmg-${l}.json`)) }));
  for (const start of ['The model sent empty replies', 'The model server gave an error, so I', 'The disk is full, so I', 'The plan step is paused until the assistant has read the required line', 'The plan step is paused until the assistant has read the corrected file', 'This goal made no new progress', 'This goal kept running into the same errors', 'The goal is paused. Type']) {
    const [id, text] = Object.entries(catalogs[0]).find(([, v]) => v.startsWith(start)) ?? [];
    assert.ok(id && bridge.includes(text), start); assert.match(text, /Type \/goal resume to go on\.$/);
    for (const c of catalogs) assert.ok(c[id]?.includes('/goal resume') && c[id].includes('{0}') === text.includes('{0}'), start);
  }
});

test('a full disk that ends a goal is named as that, a server that says it of its own disk is not', () => {
  const end = (message, code) => goalRefusal({ kind: 'error', error: { message, code } });
  for (const text of ['ENOSPC: no space left on device, write', 'EFBIG: file too large, write', 'EDQUOT: disk quota exceeded, write']) assert.deepEqual(end(text), { message: 'The disk is full, so I paused the goal. Make some room. Type /goal resume to go on.', key: 'The disk is full, so I paused the goal. Make some room. Type /goal resume to go on.', values: [], details: text });
  assert.match(end('500: {"message":"ENOSPC: no space left on device, write"}').message, /^The model server gave an error/);
});

test('a goal of the model whose replies are cut: resumed, then one sentence, and the end says paused', O, async () => {
  cases.cut = own(() => ({ cut: 'I am writing the' })); cases.once = own(c => (c.n === 3 ? { cut: 'I am writing the' } : finish(c)));
  const r = await open(), x = r.say('cut', ASK('cut')); await x.done;
  assert.equal(await r.phase('cut'), 'paused'); assert.equal(ways(x.out), 1, all(x.out)); assert.doesNotMatch(all(x.out), CONTINUE);
  assert.match(all(x.out), /length limit/); assert.equal(x.out.at(-1).goalPhase, 'paused', 'the board and the sound go by this'); assert.equal(seen.cut, 5, 'create_goal, its closing words, one round and two more tries');
  const y = r.say('once', ASK('once')); await y.done;
  assert.equal(await r.phase('once'), 'complete', 'one cut reply does not end it'); assert.equal(y.out.at(-1).goalPhase, 'complete');
  assert.deepEqual([r.bar.cut, r.bar.once], ['paused', 'complete'], 'the bar follows a goal of the model too');
});

test('empty replies end a goal, its own and a typed one, with one sentence that names them', O, async () => {
  const work = c => (c.round < 2 ? { say: 'Part one is written.' } : {});
  cases.empty = own(() => ({})); cases.typedempty = work;
  const r = await open();
  for (const [chat, x] of [['empty', ASK('empty')], ['typedempty', '/goal CASE:typedempty write the report']].map(([chat, line]) => [chat, r.say(chat, line)])) {
    await x.done; const last = x.out.at(-1);
    assert.equal(await r.phase(chat), 'paused'); assert.equal(ways(x.out), 1, all(x.out)); assert.doesNotMatch(all(x.out), CONTINUE);
    assert.equal(last.key, 'The model sent empty replies, so I paused the goal. Type /goal resume to go on.'); assert.equal(last.message, last.key);
    assert.doesNotMatch(all(x.out), /no new progress/);
  }
});

test('a goal of the model that only talks is paused like a typed one', O, async () => {
  cases.talk = own(c => ({ say: 'Still at it, part ' + c.n })); const r = await open(), x = r.say('talk', ASK('talk')); await x.done;
  assert.equal(x.out.at(-1).noteReason, 'goal-stalled'); assert.equal(x.out.at(-1).goalPhase, 'paused'); assert.doesNotMatch(all(x.out), CONTINUE);
  // create_goal, its closing words, four rounds of talk; a fifth may have begun. The message that set the goal counts as work.
  assert.ok(seen.talk >= 6 && seen.talk <= 7, `${seen.talk} requests`);
});

test('a goal of the model whose calls keep failing is paused by the guard of goals', O, async () => {
  const r = await open(); cases.failing = own(c => ({ call: ['read', { file_path: join(r.ws, `missing-${c.n % 2}.txt`) }] }));
  const x = r.say('failing', ASK('failing')); await x.done;
  assert.equal(x.out.at(-1).noteReason, 'goal-failures', all(x.out)); assert.equal(await r.phase('failing'), 'paused'); assert.equal(ways(x.out), 1);
});

test('the model sets and completes its goal in one message: an answer that is cut after it is carried on, and the cut is told', O, async () => {
  const LONG = 'Here is the long report that you asked for, part one of';
  const once = more => c => (c.inGoal ? finish(c) : !c.results.length ? { call: ['create_goal', { objective: 'write the report' }] } : isDone(c.results) ? more(c) : claim(goalIn(c.results)));
  cases.cutafter = once(() => ({ cut: LONG })); cases.cutonce = once(c => (c.n === 3 ? { cut: LONG } : { say: ' three: the end.' }));
  cases.cutrefused = once(c => (c.n === 3 ? { cut: LONG } : REFUSE)); cases.cutblank = once(() => ({ cut: '' }));
  const r = await open(), z = r.say('cutrefused', ASK('cutrefused')), b = r.say('cutblank', ASK('cutblank')), x = r.say('cutafter', ASK('cutafter')), y = r.say('cutonce', ASK('cutonce')); await x.done; await y.done;
  assert.equal(seen.cutafter, 5, 'asked to carry on twice'); assert.match(all(x.out), /length limit/); assert.match(all(x.out), /Say .continue/i); assert.equal(x.out.at(-1).goalPhase, 'complete');
  assert.match(words(y.out), /part one of[\s\S]*three: the end\.[\s\S]*The assistant says the goal is done/); assert.doesNotMatch(words(y.out), CONTINUE);
  // The rest of the answer is refused: that is no good end. A cut without a word gives nothing to carry on from: the goal ends with its closing line.
  await z.done; assert.equal(z.out.at(-1).type, 'error', all(z.out));
  await b.done; assert.equal(seen.cutblank, 3); assert.match(all(b.out), /The assistant says the goal is done[\s\S]*length limit/);
});

test('a goal that is complete ends as done, also when its closing words are refused or empty', O, async () => {
  cases.norefuse = c => (isDone(c.results) ? REFUSE : finish(c)); cases.noempty = c => (isDone(c.results) ? {} : finish(c));
  cases.byperson = c => (c.n === 1 ? { say: 'Part one.' } : REFUSE);
  const r = await open(), runs = ['norefuse', 'noempty', 'byperson'].map(chat => [chat, r.say(chat, `/goal CASE:${chat} write the notes`)]);
  await until(() => seen.byperson >= 2, 'the refusal'); await wait(500); await r.bridge.goalControl({ chatId: 'byperson', action: 'complete' });
  for (const [chat, x] of runs) {
    await x.done; assert.equal(await r.phase(chat), 'complete');
    assert.equal(x.out.at(-1).type, 'done', chat + ': ' + x.out.at(-1).message); assert.equal(x.out.at(-1).goalPhase, 'complete', chat); assert.doesNotMatch(all(x.out), /400:|paused/);
  }
});

test('the person pauses while a refusal is waited out: the end does not say that the server was the reason', O, async () => {
  cases.waitpause = c => (c.n === 1 ? { say: 'Part one.' } : REFUSE);
  const r = await open(), x = r.say('waitpause', '/goal CASE:waitpause write the notes'); await until(() => seen.waitpause >= 2, 'the refusal'); await wait(500);
  await r.bridge.goalControl({ chatId: 'waitpause', action: 'pause' }); await x.done;
  assert.equal(x.out.at(-1).type, 'done', x.out.at(-1).message); assert.equal(x.out.at(-1).goalPhase, 'paused');
  assert.match(all(x.out), /The goal is paused\. Type \/goal resume to go on\./); assert.doesNotMatch(all(x.out), /gave an error/);
});

test('Stop of an ordinary message does not wait long for the state of a saved goal', O, async () => {
  cases.deafstop = () => ({ slow: 400 });
  const r = await open(), x = r.say('deafstop', '/goal CASE:deafstop write the notes'); await until(() => seen.deafstop, 'round 1'); await wait(300); await r.stop('deafstop'); await x.done;
  const id = r.bridge.sessionOf('deafstop'), gw = r.bridge._debug().rt.gw, rpc = gw.rpc, n = seen.deafstop, y = r.say('deafstop', 'ASK a question'); await until(() => seen.deafstop > n, 'the question'); await wait(300);
  gw.rpc = function (m, args, ...more) { return m === 'goals/get' && args?.agentId === id ? new Promise(() => {}) : rpc.call(this, m, args, ...more); };
  const t = Date.now(); try { await r.bridge.stop('deafstop'); await y.done; } finally { gw.rpc = rpc; }
  assert.ok(Date.now() - t < 14_000, `Stop took ${Date.now() - t} ms`);   // one unanswered question to the Harness takes 15 s
});

test('a refusal of the model server is told in words, also after three rounds of talk; the raw text is a detail', O, async () => {
  cases.refuse = c => (c.round <= 3 ? { say: 'Thinking about part ' + c.round } : { status: 400, error: 'the model file is damaged' });
  cases.queued = c => (/a note/.test(c.ask) ? { say: 'Noted.' } : c.n === 1 ? { slow: 25 } : { status: 400, error: 'the model file is damaged' });
  cases.refusedtoo = c => (c.n === 1 ? { slow: 25 } : REFUSE);
  const r = await open(); r.bridge.keepQueue('refuse', [{ id: 'h', text: 'ASK old words', held: true }]);   // words that Remove held go nowhere, so the last frame says why it ended
  const x = r.say('refuse', '/goal CASE:refuse write the notes'), q = r.say('queued', '/goal CASE:queued write the notes'), both = r.say('refusedtoo', '/goal CASE:refusedtoo write the notes'); await until(() => seen.queued && seen.refusedtoo, 'round 1');
  for (const chatId of ['queued', 'refusedtoo']) r.bridge.queueMessage({ chatId, text: 'ASK a note' });
  await x.done; const last = x.out.at(-1);
  assert.equal(last.type, 'error'); assert.equal(await r.phase('refuse'), 'paused'); assert.equal(ways(x.out), 1, all(x.out));
  assert.equal(last.message, 'The model server gave an error, so I paused the goal. It said: “the model file is damaged”. Type /goal resume to go on.');
  assert.deepEqual(last.values, ['the model file is damaged']); assert.match(last.details, /^400: \{/);
  assert.doesNotMatch(all(x.out), /no new progress/);
  // A queued message is answered after the end of the goal: the reason stands in the text then, the last frame belongs to the answer.
  await q.done;
  assert.match(words(q.out), /It said: “the model file is damaged”\. Type \/goal resume to go on\.[\s\S]*Noted\./); assert.equal(ways(q.out), 1); assert.equal(q.out.at(-1).type, 'done');
  // The queued message is refused too: each of the two is told once.
  await both.done;
  assert.equal(ways(both.out), 1, all(both.out)); assert.match(words(both.out), /Your queued message was not answered\. “the model file is damaged”/); assert.doesNotMatch(all(both.out), /400:/);
  assert.deepEqual(both.out.filter(f => f.type === 'queued-release').map(f => [f.messages.length, f.queue]), [[1, []]], 'the page is told what stays'); assert.deepEqual(r.bridge.takeQueue('refuse').queue.map(m => m.text), ['ASK old words']);
  assert.equal(both.out.at(-1).type, 'done'); assert.equal(both.out.at(-1).goalPhase, 'paused');
});

test('a goal of the model that cannot be read any more is paused; nothing goes on unseen', O, async () => {
  let deaf = null; const r = await open();
  cases.unread = own(c => { if (c.round >= 2) deaf ??= r.bridge.sessionOf('unread'); return c.results.length ? { say: `Round ${c.round} done.` } : { call: ['write', { file_path: join(r.ws, `u${c.round}.txt`), content: 'x' }], slow: 5 }; });
  const run = r.say('unread', ASK('unread')); await until(() => r.bridge._debug().rt?.gw, 'the Harness');
  const gw = r.bridge._debug().rt.gw, rpc = gw.rpc;
  gw.rpc = function (m, args, ...more) { return m === 'goals/get' && args?.agentId === deaf ? Promise.reject(new TypeError('fetch failed')) : rpc.call(this, m, args, ...more); };
  try { await run.done; } finally { gw.rpc = rpc; }
  assert.match(all(run.out), /The goal could not be read, so I paused it\. Type \/goal resume to go on\./);
  const n = seen.unread; await wait(1500); assert.ok(seen.unread - n <= 0, 'rounds ran after the end');
});

test('the state of a goal cannot be read for a moment between two rounds: the run is followed to its end', O, async () => {
  let deaf = null, lost = 0; const r = await open();
  cases.glitch = c => { if (c.round === 2) deaf ??= r.bridge.sessionOf('glitch'); return c.round > 2 ? finish(c) : c.results.length ? { say: `Round ${c.round} done.` } : { call: ['write', { file_path: join(r.ws, `g${c.round}.txt`), content: 'x' }] }; };
  await r.say('glitch', 'ASK hello').done; const gw = r.bridge._debug().rt.gw, rpc = gw.rpc, run = r.say('glitch', '/goal CASE:glitch write it');
  gw.rpc = function (m, args, ...more) { return m === 'goals/get' && args?.agentId === deaf && ++lost <= 2 ? Promise.reject(new TypeError('fetch failed')) : rpc.call(this, m, args, ...more); };
  try { await run.done; } finally { gw.rpc = rpc; }
  assert.ok(lost > 2, 'it was asked again'); assert.equal(run.out.at(-1).goalPhase, 'complete', all(run.out)); assert.equal(await r.phase('glitch'), 'complete');
});

test('Edit and Remove of a goal that another window has replaced change nothing', O, async () => {
  cases.replaced = () => ({ slow: 400 }); const r = await open(), begin = async line => { const n = seen.replaced ?? 0, x = r.say('replaced', line); await until(() => seen.replaced > n, 'round 1'); await wait(300); await r.stop('replaced'); await x.done; return r.view('replaced'); };
  const old = await begin('/goal CASE:replaced write the first report'); await r.bridge.goalControl({ chatId: 'replaced', action: 'clear', goalId: old.id });
  const now = await begin('/goal CASE:replaced write the second report'); assert.notEqual(now.id, old.id);
  for (const more of [{ action: 'edit', text: 'something else' }, { action: 'clear' }]) await assert.rejects(r.bridge.goalControl({ chatId: 'replaced', goalId: old.id, ...more }), { code: 'goal-changed' }, more.action);
  assert.deepEqual([(await r.view('replaced'))?.id, (await r.view('replaced')).objective], [now.id, now.objective]);
});

test('after Pause a command that ends starts nothing: also after a question, and for a goal of the model', O, async () => {
  const r = await open(), build = shell(win ? 'Start-Sleep -Seconds 9; Write-Output BUILD_OVER' : 'sleep 9; echo BUILD_OVER', { run_in_background: true }), late = name => join(r.ws, name + '.txt');
  const goOn = (c, name) => (existsSync(late(name)) ? { say: 'I went on.' } : { call: ['write', { file_path: late(name), content: 'x' }] });
  cases.asked = c => (/How far/.test(c.ask) && !c.results.length && c.n < 4 ? { say: 'It still builds.' } : c.n === 1 ? build : c.n === 2 ? { say: 'The build runs.' } : goOn(c, 'asked'));
  cases.mine = c => (c.n === 1 ? { call: ['create_goal', { objective: 'build it' }] } : c.n === 2 ? build : c.n === 3 ? { say: 'The build runs.' } : goOn(c, 'mine'));
  const a = r.say('asked', '/goal CASE:asked build it'), b = r.say('mine', ASK('mine'));
  await until(() => seen.asked >= 2 && seen.mine >= 3, 'both builds run'); await wait(500);
  for (const chatId of ['asked', 'mine']) await r.bridge.goalControl({ chatId, action: 'pause' });
  await a.done; await b.done;
  const q = r.say('asked', 'ASK How far are you?'); await q.done; assert.match(words(q.out), /It still builds/);
  await until(() => ['asked', 'mine'].every(id => !r.bridge._debug().chats.get(id).running?.jobs.length), 'both builds end'); await wait(2500);
  assert.deepEqual([existsSync(late('asked')), existsSync(late('mine'))], [false, false], 'a paused goal worked on'); assert.deepEqual(r.wakes.filter(id => ['asked', 'mine'].includes(id)), []);
  assert.deepEqual([r.bar.asked, r.bar.mine], ['paused', 'paused']);
});

test('after Pause the person starts a command of his own: its end wakes the chat, the end of the command of the goal does not', O, async () => {
  const r = await open(), file = name => join(r.ws, name), until0 = name => shell(win ? `for ($i = 0; $i -lt 300 -and -not (Test-Path ${name})) { Start-Sleep -Milliseconds 200; $i++ }` : `for i in $(seq 300); do [ -e ${name} ] && break; sleep 0.2; done`, { run_in_background: true });
  cases.two = c => (/also run/.test(c.ask) ? (c.results.length ? { say: 'Reply ' + c.n + '.' } : until0('mine.go')) : c.n === 1 ? until0('goal.go') : { say: 'The build runs.' });
  const jobs = () => r.bridge._debug().chats.get('two').running?.jobs.length;
  const x = r.say('two', '/goal CASE:two build it'); await until(() => seen.two >= 2, 'the build runs'); await wait(500);
  await r.bridge.goalControl({ chatId: 'two', action: 'pause' }); await x.done;
  const y = r.say('two', 'ASK also run my long command'); await y.done; const n = seen.two; assert.equal(jobs(), 2);
  writeFileSync(file('goal.go'), ''); await until(() => jobs() === 1, 'the build ends'); await wait(2500);
  assert.deepEqual([seen.two - n, r.wakes.filter(id => id === 'two').length], [0, 0], 'the paused goal worked on');
  writeFileSync(file('mine.go'), ''); await until(() => r.wakes.includes('two') && seen.two > n && !r.bridge.isRunning('two'), 'the end of his own command is answered');
  assert.equal(r.bar.two, 'paused'); assert.equal(r.bridge._debug().chats.get('two').endedCommands?.length, 1, 'the next message tells the end of the build, and only that');
});

test('a paused goal and a change of the mode that failed: also the end of the own command of the person starts nothing', O, async () => {
  const r = await open(), file = join(r.ws, 'unsure.go');
  const own1 = shell(win ? 'for ($i = 0; $i -lt 300 -and -not (Test-Path unsure.go)) { Start-Sleep -Milliseconds 200; $i++ }' : 'for i in $(seq 300); do [ -e unsure.go ] && break; sleep 0.2; done', { run_in_background: true });
  cases.unsure = c => (/also run/.test(c.ask) ? (c.results.length ? { say: 'Reply.' } : own1) : { slow: 400 });
  const x = r.say('unsure', '/goal CASE:unsure build it'); await until(() => seen.unsure, 'round 1'); await wait(300); await r.stop('unsure'); await x.done;
  await r.say('unsure', 'ASK also run my long command').done; const id = r.bridge.sessionOf('unsure'), gw = r.bridge._debug().rt.gw, rpc = gw.rpc, n = seen.unsure;
  gw.rpc = function (m, args, ...more) { return m === 'commands/execute' && args?.agentId === id ? Promise.reject(new Error('no answer')) : rpc.call(this, m, args, ...more); };
  try { await assert.rejects(r.bridge.setMode('unsure', 'plan')); } finally { gw.rpc = rpc; }
  writeFileSync(file, ''); await until(() => !r.bridge._debug().chats.get('unsure').running?.jobs.length, 'the command ends'); await wait(2500);
  assert.deepEqual([seen.unsure - n, r.wakes.includes('unsure')], [0, false], 'nobody knows which mode the chat is in');
});

test('the person accepts a failing test in a message: the goal bar says complete, not paused', O, async () => {
  cases.accept = c => (/I accept/.test(c.ask) ? finish(c) : c.results.length ? { slow: 400 } : shell(`${win ? 'Write-Output' : 'echo'} '1 failed'; exit 1`));
  const r = await open(), x = r.say('accept', '/goal CASE:accept make every test pass');
  await until(() => seen.accept >= 2, 'the test ran'); await wait(300); await r.stop('accept'); await x.done; assert.equal(r.bar.accept, 'paused');
  const y = r.say('accept', 'ASK I accept the one failing test. Mark the goal as complete now.'); await y.done;
  assert.equal(await r.phase('accept'), 'complete'); assert.equal(r.bar.accept, 'complete');
  assert.equal(y.out.findLast(f => f.type === 'goal')?.goal.phase, 'complete');
  const status = r.say('accept', '/goal complete'); await status.done;
  assert.equal(words(status.out).trim(), 'This goal is over. Start a new one with /goal and what you want done.');
});

test('a model that claims again and again after the end: the goal is complete, nobody says paused', O, async () => {
  cases.again = c => (!c.results.length ? { call: ['write', { file_path: `again${c.round}.txt`, content: 'x' }] } : goalIn(c.results) ? claim(c.results.find(x => /"id"\s*:\s*"goal-/.test(x))) : { call: ['get_goal', {}] });
  const r = await open(), x = r.say('again', '/goal CASE:again write it'); await x.done;
  assert.equal(await r.phase('again'), 'complete'); assert.equal(x.out.at(-1).goalPhase, 'complete'); assert.equal(r.bar.again, 'complete');
  assert.doesNotMatch(all(x.out), /paused it/); assert.match(all(x.out), /The assistant says the goal is done\. Nothing checked it\./);
  assert.equal(x.out.at(-1).noteReason, undefined);
});

/** A list of 14 points, with a rule before it, one behind it and one long point. The model writes a file for each point; it asks for the id of the goal only when nobody has told it. */
let listed; const list = () => listed ??= (async () => {
  const line = 'CASE:list RULE-FIRST no umlauts.\n\n' + Array.from({ length: 14 }, (_, i) => `${i + 1}. write part ${i + 1} ${'with care '.repeat(i === 4 ? 50 : 1)}and end-${i + 1}`).join('\n') + '\n\nRULE-LAST never touch prices.json.', sent = [];
  cases.list = c => {
    sent.push(c.raw); const step = /You are on step (\d+) of/.exec(c.ask)?.[1], ref = /goal_id (\S+?), revision (\d+)/.exec(c.ask);
    if (!c.results.length) return { call: ['write', { file_path: `list${step}.txt`, content: 'x' }] };
    return ref && !isDone(c.results) ? { call: ['update_goal', { goal_id: ref[1], revision: Number(ref[2]), action: 'complete' }] } : finish({ results: c.results.slice(1) });
  };
  const r = await open(), x = r.say('list', '/goal ' + line); await x.done; return { r, line, sent, plan: r.bridge.planState('list') };
})();

test('a list of 14 points: all are done, and every request holds every word of the person', O, async () => {
  const { r, line, sent, plan } = await list();
  assert.deepEqual([plan.state, plan.steps.length, plan.steps.filter(s => s.state === 'done').length], ['done', 14, 14]); assert.ok(existsSync(join(r.ws, 'list14.txt')));
  for (const word of line.split(/\s+/)) assert.equal(sent.filter(raw => !raw.includes(word)).length, 0, 'requests without ' + word);
});

test('a step of a list takes three requests: the work, "complete" and the closing words', O, async () => {
  const { sent, plan } = await list(); assert.ok(sent.length <= 3 * plan.steps.length, `${sent.length} requests for ${plan.steps.length} steps`);
});

test('"complete" with nothing behind it goes back once and is told as not checked; behind a red test it is refused until the test is green; honest work is not asked twice', O, async () => {
  const back = {}, note = (name, c) => { if (/not been checked yet|goal is not complete/i.test(c.results.at(-1) ?? '')) back[name] = (back[name] ?? 0) + 1; return c; };
  const sum = right => ({ call: ['write', { file_path: `sum${right}.test.mjs`, content: `import test from 'node:test'; import a from 'node:assert'; test('sum', () => a.equal(1 + 1, ${right}));\n` }] }), run = n => shell(`node --test --test-isolation=none sum${n}.test.mjs`);
  cases.bare = c => finish(note('bare', c));
  cases.red = c => { note('red', c); return [sum(3), run(3)][c.results.length] ?? (back.red ? [{ call: ['write', { file_path: 'sum3.test.mjs', content: sum(2).call[1].content }] }, run(3)][c.results.length - c.results.findIndex(x => /goal is not complete/i.test(x)) - 1] : null) ?? finish({ results: c.results.slice(back.red ? c.results.findIndex(x => /goal is not complete/i.test(x)) + 3 : 2) }); };
  cases.honest = c => [sum(2), run(2)][note('honest', c).results.length] ?? finish({ results: c.results.slice(2) });
  const r = await open(), x = Object.fromEntries(['bare', 'red', 'honest'].map(name => [name, r.say(name, `/goal CASE:${name} make the sum right`)]));
  for (const run of Object.values(x)) await run.done;
  assert.deepEqual(back, { bare: 1, red: 1 }); assert.equal(seen.honest, 5);
  assert.match(all(x.bare.out), /The assistant says the goal is done\. Nothing checked it\./); for (const name of ['red', 'honest']) assert.match(all(x[name].out), /The assistant says the goal is done\. “.*” ended without an error\. The assistant changed nothing after it\./, name);
});

test('one cut reply and one empty reply do not end a goal of the person', O, async () => {
  cases.bumps = c => (c.n === 1 ? { call: ['write', { file_path: 'bumps.txt', content: 'x' }] } : c.n === 2 ? { cut: 'I am writing the' } : c.n === 3 ? {} : finish({ results: c.results.filter(x => /goal/.test(x)) }));
  const r = await open(), x = r.say('bumps', '/goal CASE:bumps write the notes'); await x.done;
  assert.equal(await r.phase('bumps'), 'complete', all(x.out)); assert.equal(x.out.at(-1).goalPhase, 'complete');
});

test('a goal that has used its rounds goes on after /goal resume', O, async () => {
  cases.limit = c => (c.round <= 2 ? { say: 'Part ' + c.round } : c.results.length ? finish({ results: c.results.slice(1) }) : { call: ['write', { file_path: 'limit.txt', content: 'x' }] });
  const r = await open(), out = [];
  await r.bridge.runTurn({ chatId: 'limit', workspacePath: r.ws, mode: 'bypass', goal: { action: 'create', objective: 'CASE:limit write the notes', maxRounds: 2 }, onFrame: f => out.push(f) });
  assert.equal(await r.phase('limit'), 'blocked');
  const x = r.say('limit', '/goal resume'); await x.done; assert.equal(await r.phase('limit'), 'complete', all(x.out));
  assert.match(all(out), /the most steps it was allowed\. Type \/goal resume to go on\./);
});

test('the limit of rounds holds: work and a cut reply in each round do not raise it, only the person does; a round that the server refused is given back', O, async () => {
  cases.circle = c => (c.n > 24 ? {} : c.results.length ? { cut: 'I think about it' } : shell(`echo look${c.n}`)); cases.last = c => (c.n === 1 ? REFUSE : c.results.length ? finish({ results: c.results.slice(1) }) : { call: ['write', { file_path: 'last.txt', content: 'x' }] });
  const r = await open(), run = async (chatId, maxRounds) => { const out = []; await r.bridge.runTurn({ chatId, workspacePath: r.ws, mode: 'bypass', goal: { action: 'create', objective: `CASE:${chatId} write the notes`, maxRounds }, onFrame: f => out.push(f) }); return out; };
  const [out] = await Promise.all([run('circle', 3), run('last', 1)]), goal = await r.bridge.goalState('circle');
  assert.deepEqual([seen.circle, goal.phase, goal.maxRounds], [6, 'paused', 3], all(out)); assert.equal(ways(out), 1, all(out)); assert.equal(await r.phase('last'), 'complete');
});

test('"/goal pause", "/goal stop", "/goal complete" and "/goal clear" typed during a round, sent or queued, end it; the model never reads them, nor "/goal"', O, async () => {
  const r = await open(), read = [];
  await Promise.all(['steer', 'queue'].flatMap(how => ['pause', 'stop', 'complete', 'clear'].map(async verb => {
    const chatId = how + verb; cases[chatId] = c => { if (/"\/goal(?: (?:status|pause|stop|complete|clear)!?)?"/.test(c.raw)) read.push(chatId); return { slow: 100 }; };
    const x = r.say(chatId, `/goal CASE:${chatId} write the notes`); await until(() => /w5 /.test(words(x.out)), chatId);
    for (const text of ['/goal', '/goal status']) { const said = await r.bridge[how + 'Message']({ chatId, text }); assert.match(said.text, /^Working on the goal "CASE/); assert.equal(said.said[0].key, 'Working on the goal "{0}".'); }
    await r.bridge[how + 'Message']({ chatId, text: '/goal ' + verb + (how === 'queue' ? '!' : '') }); await until(() => !r.bridge.isRunning(chatId), chatId + ' ends', 15_000); await x.done;
    assert.equal((await r.bridge.goalState(chatId))?.phase, { pause: 'paused', stop: 'paused', complete: 'complete' }[verb], chatId); assert.equal(seen[chatId], 1, chatId);
  })));
  assert.deepEqual(read, []);
});

test('a sign behind the word of a command does not make a goal of it, a name with a dot does', () => {
  const read = Object.entries({ '': '', pause: 'pause', 'pause.': 'pause', 'Stop!': 'pause', 'stop it, please': 'new', 'stop it!': 'pause', 'clear!!': 'clear', 'status .': 'status', 'edit the words': 'edit', edit: 'edit', 'resume.': 'resume', 'complete it now.': 'complete' });
  for (const [text, verb] of [...read, ...['.env needs a new key', '... go on', 'stop.py does not end', 'edit.js is slow', 'clear-cache must work', 'pause the old server', '暂停'].map(x => [x, 'new'])]) assert.equal(goalVerb(text), verb, text);
});

test('two messages queued behind a goal are asked once each when it ends, with the page open and closed', O, async () => {
  const r = await open(), asked = {};
  await Promise.all(['qopen', 'qshut'].map(async chatId => {
    cases[chatId] = c => { const note = /note (one|two)/.exec(c.ask)?.[1]; if (note) { (asked[chatId] ??= []).push(note); return { say: 'Noted ' + note + '.' }; } return c.n === 1 ? { slow: 25 } : c.results.length ? finish({ results: c.results.slice(1) }) : { call: ['write', { file_path: chatId + '.txt', content: 'x' }] }; };
    const page = new AbortController(), x = r.say(chatId, `/goal CASE:${chatId} write the notes`, { signal: page.signal }); await until(() => /w5 /.test(words(x.out)), chatId);
    for (const n of ['one', 'two']) r.bridge.queueMessage({ chatId, text: 'ASK note ' + n });
    if (chatId === 'qshut') page.abort(); await x.done; await until(() => !r.bridge.isRunning(chatId), chatId + ' ends');
  }));
  assert.deepEqual(asked, { qopen: ['one', 'two'], qshut: ['one', 'two'] });
});
