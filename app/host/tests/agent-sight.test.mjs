// What the model still knows after a summary, after a first message that never arrived, and after a change of model.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';
import { createAgentBridge } from '../server/agent/agent-bridge.mjs';
import { guardGoals, shortGoal } from '../server/agent/goal-guards.mjs';
import { parsePoints, stepObjective } from '../server/agent/plan.mjs';
import { carriedFacts } from '../server/agent/plugins/strata-compaction.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const skip = !process.env.STRATA_HARNESS_DIR || !resolveHarness({ env: process.env }).ok ? 'no Harness' : false;
const textOf = m => typeof m?.content === 'string' ? m.content : (m?.content ?? []).map(p => p.text ?? '').join('\n');
const allOf = q => q.messages.map(textOf).join('\n');

/** brain(q) -> { say } or { calls: [[name, args]] }. Four characters are one token. */
async function engine(t, brain, model = 'scripted-model') {
  const requests = [];
  const server = createServer(async (req, res) => {
    const json = body => { res.writeHead(200, { 'content-type': 'application/json' }); res.end(JSON.stringify(body)); };
    let raw = ''; for await (const c of req) raw += c;
    if (req.method === 'GET') return json(req.url.endsWith('/models') ? { object: 'list', data: [{ id: model, object: 'model' }] } : { ok: true });
    const body = JSON.parse(raw), messages = body.messages ?? [];
    if (req.url.endsWith('/count_tokens')) return json({ input_tokens: Math.ceil(textOf(messages[0]).length / 4) + 12 });
    const q = { raw, messages, kind: messages.some(m => /evolving goals/.test(textOf(m))) ? 'summary' : (body.tools ?? []).length ? 'work' : 'title' }; requests.push(q);
    const a = q.kind === 'summary' ? { say: 'Summary: work was asked for and is under way. The files are read one after the other.' } : q.kind === 'title' ? { say: 'Title' } : brain(q);
    const send = (delta, finish_reason = null, usage) => res.write(`data: ${JSON.stringify({ id: 'c' + requests.length, object: 'chat.completion.chunk', created: 0, model, choices: usage ? [] : [{ index: 0, delta, finish_reason }], ...(usage ? { usage } : {}) })}\n\n`);
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    send({ role: 'assistant', content: a.say ?? '' });
    (a.calls ?? []).forEach(([name, args], i) => send({ tool_calls: [{ index: i, id: `call_${requests.length}_${i}`, type: 'function', function: { name, arguments: JSON.stringify(args) } }] }));
    send({}, a.calls ? 'tool_calls' : 'stop');
    send(null, null, { prompt_tokens: Math.ceil(raw.length / 4), completion_tokens: 20, total_tokens: Math.ceil(raw.length / 4) + 20 }); res.end('data: [DONE]\n\n');
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  t.after(() => new Promise(r => { server.closeAllConnections(); server.close(r); }));
  return { requests, of: kind => requests.filter(q => q.kind === kind), instance: (more = {}) => ({ id: model, label: model, baseUrl: `http://127.0.0.1:${server.address().port}/v1`, modelId: model, context: 32768, slots: 2, ...more }) };
}

function png(side) {
  const chunk = (type, data) => { const body = Buffer.concat([Buffer.from(type), data]), size = Buffer.alloc(4), sum = Buffer.alloc(4); size.writeUInt32BE(data.length); sum.writeUInt32BE(crc32(body)); return Buffer.concat([size, body, sum]); };
  const head = Buffer.alloc(13); head.writeUInt32BE(side, 0); head.writeUInt32BE(side, 4); head[8] = 8;
  return Buffer.concat([Buffer.from('89504e470d0a1a0a', 'hex'), chunk('IHDR', head), chunk('IDAT', deflateSync(Buffer.alloc((side + 1) * side))), chunk('IEND', Buffer.alloc(0))]);
}

function rig(t, instances) {
  const dir = mkdtempSync(join(tmpdir(), 'sight-')), ws = join(dir, 'ws'); mkdirSync(ws);
  const r = { ws, bridge: createAgentBridge({ dataDir: dir, localInstances: () => instances, connections: () => [], env: process.env, startTimeoutMs: 90_000 }) };
  r.send = async (chatId, message, more = {}) => { const frames = [], base = { chatId, workspacePath: ws, mode: 'bypass', onFrame: f => frames.push(f), ...more };
    try { await (more.line !== undefined ? r.bridge.goalCommand(base) : r.bridge.runTurn({ ...base, message })); } catch (e) { frames.push({ type: 'error', message: e.message }); } return frames; };
  t.after(async () => { await r.bridge.close(); try { rmSync(dir, { recursive: true, force: true, maxRetries: 3 }); } catch { /* best effort */ } });
  return r;
}

test('beside a summary the rules of a list always stand; points in the middle go, and the text says so', async () => {
  const request = 'FIRST RULE: write <plain> words.\n' + Array.from({ length: 36 }, (_, i) => `${i + 1}. chapter ${i + 1}: ${'say "what" it is. '.repeat(12)}`).join('\n') + '\nLAST RULE: never touch rules.md.';
  const plan = { source: 'goal', title: 'T', request, amended: 'CHANGED: also the index.', steps: Array.from({ length: 36 }, (_, i) => ({ text: `chapter ${i + 1}` })) };
  const on = []; guardGoals({ on: (name, run) => on.push({ name, run }), get: () => null });
  const log = [], session = { header: {}, log, surface: { nodes: [] }, get seq() { return log.length; }, eventAt: seq => log[seq] };
  const add = (type, data, seen = true) => { log.push({ type, data, seq: log.length }); if (seen) session.surface.nodes.push(log.length - 1); };
  const summary = room => { const text = carriedFacts(session, room); session.surface.nodes = []; add('user/message', { source: { kind: 'compact-checkpoint' }, content: [{ type: 'text', text }] }); return text; };
  const enter = async (kind, i) => { const text = `<goal_round>\nObjective: ${JSON.stringify(stepObjective(plan, i))}\nRound: 1/64\n</goal_round>`;
    const d = await on.find(x => x.name === 'agent/pre-step').run({ agent: { session } }, async () => ({ kind: 'enter', messages: [{ source: { kind }, content: [{ type: 'text', text }] }] }));
    add('user/message', d.messages[0]); return d.messages[0].content[0].text; };
  const tool = async (name, i) => (await on.find(x => x.name === 'tools/execute').run({ name, agent: { session } }, async () => ({ value: { goal: { id: 'g', objective: stepObjective(plan, i) } } }))).value.goal.objective;
  const goal = (i, phase = 'active') => add('goal/change', { goal: { id: 'g' + i, revision: 1, phase, objective: stepObjective(plan, i) } }, false);
  goal(0); assert.match(await enter('goal', 0), /chapter 20/);
  for (const [k, room] of [300, 1100, 2900].entries()) {
    const i = k * 2 + 1; goal(i); const now = await enter('goal', i);
    const said = summary(room); assert.ok(said.length < room * 8 + 2500, `${said.length} characters for ${room} tokens`);
    for (const word of ['FIRST RULE', 'LAST RULE', 'CHANGED: also the index', `You are on step ${i + 1} of 36`, 'Do only this step']) assert.ok(said.includes(word), `${word} at ${room}`);
    assert.equal(/Points \d+ to 35 are left out here to save room\. get_goal shows the whole text\./.test(said), !said.includes('35. chapter 35'));
    const next = await enter('goal', i + 1); goal(i + 1);
    for (const text of [now, next]) if (!text.includes('LAST RULE')) assert.match(text, /The request itself, for its rules only, stands earlier in this conversation\./);
    assert.ok(!next.includes('LAST RULE'), 'the summary carries the rules: the next step does not write them again');
    if (!said.includes('35. chapter 35')) assert.ok((await tool('get_goal', i + 1)).includes('35. chapter 35'), 'get_goal shows what the summary left out');
    const over = await enter('tool-goal', i + 1); assert.ok(over.length < 900 && over.includes(`step ${i + 2} of 36`), 'the end of a step does not repeat its long text');
  }
  goal(7, 'complete'); assert.match(summary(1100), /^Goal \(reported complete\).*LAST RULE/m, 'the closing words are still to come');
  goal(8, 'complete'); add('turn/end', {}, false); assert.doesNotMatch(summary(1100), /LAST RULE/, 'a goal that is over is not carried on');
});

test('rules with numbers of their own are no points, and long rules or long points leave the words around the points whole', () => {
  const words = n => 'name every heading and leave the tables as they are. '.repeat(Math.round(n / 53)), tasks = (n, size) => Array.from({ length: n }, (_, i) => `${i + 1}. chapter ${i + 1}: ${words(size)}`).join('\n');
  const goal = (request, i = 0) => stepObjective({ source: 'goal', title: 'T', request, steps: parsePoints(request)?.steps ?? [{ text: 'x' }, { text: 'y' }] }, i);
  const holds = (request, most, ...rules) => { const text = shortGoal(goal(request), most); for (const rule of rules) assert.ok(text.includes(rule), `${rule.slice(0, 30)} at ${most}: ${text}`); return text; };
  const rules = Array.from({ length: 8 }, (_, i) => `${i + 1}. RULE-${i + 1} never touch file${i + 1}.md`).join('\n');
  assert.match(holds(`Write it.\n${tasks(9, 500)}\n\nRules:\n${rules}`, 3000, rules), /\[Points \d to 8 are left out here/);
  holds(`Rules:\n${rules}\n\nWork:\n${tasks(9, 500)}\n\nEND RULE.`, 3000, rules, 'END RULE.');
  for (const lead of ['', '### ', '- ']) {
    const dated = `Write it.\n${tasks(12, 400).replace(/^/gm, lead)}\n\nRULE-A: keep rules.md. All is due on 13. January. RULE-B: plain words.`;
    assert.equal(parsePoints(dated).steps.length, 12, 'a date is no step');
    assert.match(holds(dated, 3000, 'RULE-A', 'RULE-B', '12. chapter 12'), /\[Points \d+ to 11 are left out here/);
  }
  const inner = Array.from({ length: 6 }, (_, i) => `${i + 1}. part ${i + 1}: ${words(300)}\n   1. OPEN-${i + 1} it\n   2. close it\n   3. name it`).join('\n');
  assert.match(holds(`${inner}\n\nEND RULE.`, 1800, 'OPEN-1', 'OPEN-6', 'END RULE.'), /\[Points [23] to 5 are left out here/);
  const front = `${words(4000)}RULE-M in the middle. ${words(4000)}`, back = `${words(1500)}RULE-N behind it. ${words(1500)}`;
  for (const n of [2, 3, 5]) holds(`${front}\n${tasks(n, 1500)}\n\n${back}`, 4500, front.trim(), back.trim());
  const few = `Write it.\n${tasks(3, 4300)}\n\nEND RULE.`, own = goal(few).length - few.length;
  assert.ok(holds(few, 4500, 'Write it.', 'END RULE.', words(4300).trim()).length < own + 3500, "the step's own words are whole, the request takes the rest of the room");
});

test('a long goal without a list is written once; an edit of it is written again, and a summary on a small window keeps start and end', async () => {
  const words = middle => 'START RULE. ' + 'Look at every part with care. '.repeat(80) + middle + ' Look again.'.repeat(80) + ' END RULE.';
  const short = shortGoal(words('x'), 1000); assert.ok(short.length < 1200); assert.match(short, /^START RULE[\s\S]*The middle is left out here to save room\. get_goal shows the whole text\.[\s\S]*END RULE\.$/);
  const on = []; guardGoals({ on: (name, run) => on.push({ name, run }), get: () => null });
  const nodes = [], session = { surface: { nodes }, eventAt: seq => seq };
  const enter = async text => { const d = await on.find(x => x.name === 'agent/pre-step').run({ agent: { session } }, async () => ({ kind: 'enter', messages: [{ source: { kind: 'goal' }, content: [{ type: 'text', text: `Objective: ${JSON.stringify(text)}\nRound: 2/9` }] }] })); nodes.push({ type: 'user/message', data: d.messages[0] }); return d.messages[0].content[0].text; };
  assert.match(await enter(words('x')), /END RULE/);
  const again = await enter(words('x')); assert.ok(again.length < 700); assert.match(again, /START RULE.*stands earlier in this conversation\.\)"\nRound: 2\/9/);
  assert.match(await enter(words('now without the index')), /now without the index.*END RULE/);
  assert.ok((await enter('Make every test pass.')).includes('"Make every test pass."')); assert.ok((await enter('Make every test pass.')).includes('"Make every test pass."'), 'a short goal stays in each round');
});

test('with one real Harness', { skip }, async main => {
  const brains = {}, model = name => engine(main, q => brains[name](q), name), e = await model('small'), a = await model('plain'), b = await model('eyes');
  const r = rig(main, [e.instance({ context: 16384 }), a.instance({ vision: false }), b.instance({ vision: true })]), at = id => ({ choice: { instanceId: id } });

  await main.test('a long list on a small window: every request holds the first and the last rule', async () => {
    brains.small = q => {
      const m = q.messages, round = m.findLastIndex(x => x.role === 'user' && /^<goal_round>/.test(textOf(x))), over = m.findLastIndex(x => x.role === 'user' && /^<goal_complete>/.test(textOf(x)));
      if (over > round) return { say: 'Finished and checked.' };
      const ref = /goal_id (\S+?), revision (\d+)/.exec(round >= 0 ? textOf(m[round]) : m.map(textOf).findLast(s => /Goal \(goal_id/.test(s)) ?? '');
      if (m.slice(round + 1).filter(x => x.role === 'tool').length < 2 && round >= 0) return { calls: [['read', { file_path: `part${e.requests.length % 8}.txt` }]] };
      return { calls: [['update_goal', { goal_id: ref[1], revision: Number(ref[2]), action: 'complete' }]] };
    };
    for (let i = 0; i < 8; i++) writeFileSync(join(r.ws, `part${i}.txt`), Array.from({ length: 100 }, (_, k) => `line ${k} of part ${i} with a few plain words`).join('\n'));
    await r.send('g', null, { ...at('small'), line: 'FIRST RULE: plain words. ' + Array.from({ length: 4 }, (_, i) => `${i + 1}. chapter ${i + 1}: ${'name every heading and leave the tables as they are. '.repeat(34)}`).join('\n') + '\n\nLAST RULE: never touch rules.md. All is due on 5. January.' });
    assert.equal(r.bridge.planState('g').state, 'done'); assert.ok(e.of('summary').length > 1, 'the chat was summarised');
    assert.deepEqual(e.of('work').map(q => /FIRST RULE/.test(allOf(q)) && /LAST RULE/.test(allOf(q))).filter(x => !x), []);
  });

  await main.test('the earlier conversation goes along until the first message has arrived', async () => {
    brains.plain = () => ({ say: 'plain answer' });
    const history = [{ role: 'user', content: 'My secret word is PAPAYA.' }, { role: 'assistant', content: 'I will remember it.' }], knows = () => allOf(a.of('work').at(-1)).split('PAPAYA').length - 1;
    assert.equal((await r.send('large', 'x '.repeat(90_000), { ...at('plain'), history })).at(-1).code, 'CONTEXT_MESSAGE_TOO_LARGE');
    const { gw } = r.bridge._debug().rt, rpc = gw.rpc.bind(gw); let broken = 2;
    gw.rpc = (m, ...a) => m === 'session/selectModel' && broken-- > 0 ? Promise.reject(Object.assign(new Error('a moment of trouble'), { code: 'x' })) : rpc(m, ...a);
    assert.equal((await r.send('refused', 'one', { ...at('plain'), history })).at(-1).type, 'error'); gw.rpc = rpc;
    const session = r.bridge.sessionOf('large');
    await r.send('refused', 'What is my word?', { ...at('plain'), history, historySinceAgent: [] }); assert.equal(knows(), 1, 'refused once');
    await r.send('refused', 'And now?', { ...at('plain'), history, historySinceAgent: [] }); assert.equal(knows(), 1, 'it is carried once');
    await r.send('large', 'What is my word?', { ...at('plain'), history, historySinceAgent: [] }); assert.equal(knows(), 1, 'too large at first');
    assert.equal(r.bridge.sessionOf('large'), session);
    // A goal as the first message: its note carries the talk. When that note is refused, the next message does.
    brains.plain = q => { const at = q.messages.findLastIndex(m => m.role === 'user' && /^<goal_(?:round|complete)>/.test(textOf(m))), ref = /goal_id (\S+?), revision (\d+)/.exec(textOf(q.messages[at])); return ref && q.messages.at(-1).role === 'user' && /^<goal_round>/.test(textOf(q.messages[at])) && !q.messages.some(m => textOf(m).includes('What is my word?')) ? { calls: [['update_goal', { goal_id: ref[1], revision: Number(ref[2]), action: 'blocked', reason: 'It waits for a word.' }]] } : { say: 'plain answer' }; };
    for (const [chat, refusals] of [['told', 0], ['untold', 1]]) {
      let left = refusals; gw.rpc = (m, q, ...more) => m === 'commands/execute' && /^\/strata-note/.test(q.line) && left-- > 0 ? Promise.reject(Object.assign(new Error('a moment of trouble'), { code: 'x' })) : rpc(m, q, ...more);
      await r.send(chat, null, { ...at('plain'), line: 'Write a word.', history }); gw.rpc = rpc; assert.equal(knows(), 1 - refusals, `${chat}: the goal`);
      for (const ask of ['What is my word?', 'And now?']) { await r.send(chat, ask, { ...at('plain'), history, historySinceAgent: [] }); assert.equal(knows(), 1, `${chat}: ${ask}`); }
    }
    // The message is in the session although nobody saw it leave the queue.
    const open = gw.openStream.bind(gw); gw.openStream = (m, q, on) => open(m, q, m === 'session/follow' ? { ...on, onItem: item => on.onItem(item.event?.type === 'agent/inbox/spliced' ? { ...item, event: { ...item.event, type: 'test/unseen' } } : item) } : on);
    for (const ask of ['What is my word?', 'And now?']) { await r.send('unseen', ask, { ...at('plain'), history, historySinceAgent: [] }); assert.equal(knows(), 1, 'unseen: ' + ask); }
    gw.openStream = open;
  });

  await main.test('a model that reads pictures goes on in the session of the text model, and sees pictures', async () => {
    const steps = [{ calls: [['todo_write', { todos: [{ content: 'TASK-ONE draw the roof', status: 'in_progress' }] }]] }, { say: 'Begun.' }, { calls: [['read_image', { file_path: 'shot.png' }]] }, { say: 'Seen.' }];
    brains.plain = brains.eyes = () => steps.shift() ?? { say: 'ok' };
    writeFileSync(join(r.ws, 'shot.png'), png(64));
    await r.send('c', 'Draw the pagoda', at('plain')); const session = r.bridge.sessionOf('c');
    await r.send('c', 'Look at the picture', { ...at('eyes'), history: [{ role: 'user', content: 'Draw the pagoda' }, { role: 'assistant', content: 'Begun.' }], historySinceAgent: [] });
    assert.equal(r.bridge.sessionOf('c'), session);
    assert.match(b.of('work')[0].raw, /TASK-ONE/, 'the task list is still there');
    assert.match(b.of('work').at(-1).raw, /data:image\//, 'the picture reaches the model');
  });

  await main.test('a picture that was shown without the agent does not go along by itself: the talk says that there was one, and that it can be attached again', async () => {
    const talk = (n, text) => [{ id: 'u' + n, role: 'user', content: [{ type: 'text', text }, { type: 'image_url', image_url: { url: 'data:image/png;base64,' + png(30 + n).toString('base64') } }] }, { id: 'a' + n, role: 'assistant', content: 'A blue bar.' }];
    const words = list => list.map(({ id, role, content }) => ({ id, role, content: Array.isArray(content) ? content[0].text : content })), seen = of => (of.of('work').at(-1).raw.match(/data:image\//g) ?? []).length;
    let over = false; brains.plain = brains.eyes = q => { const ref = /goal_id (\S+?), revision (\d+)/.exec(allOf(q)); return ref && !over ? (over = true, { calls: [['update_goal', { goal_id: ref[1], revision: Number(ref[2]), action: 'complete' }]] }) : { say: 'Built.' }; };
    const first = talk(1, 'Here is my mock-up.'), later = [...first, { role: 'user', content: 'Build it.' }, { role: 'assistant', content: 'Built.' }];
    await r.send('shown', 'Build it.', { ...at('eyes'), history: first, historySinceAgent: words(first).map(m => ({ ...m, pictures: m.role === 'user' ? 1 : 0 })) }); assert.equal(seen(b), 0); assert.match(b.of('work').at(-1).raw, /Earlier picture pixels omitted\. Ask to reattach if needed\.\] Here is my mock-up\./);
    await r.send('shown', 'Go on.', { ...at('eyes'), history: later, historySinceAgent: [] }); assert.equal(seen(b), 0);
    const footer = talk(2, 'And this is the footer.'); await r.send('shown', 'Build that too.', { ...at('eyes'), history: [...later, ...footer], historySinceAgent: words(footer).map(m => ({ ...m, pictures: m.role === 'user' ? 1 : 0 })) }); assert.equal(seen(b), 0); assert.match(b.of('work').at(-1).raw, /reattach if needed\.\] And this is the footer\./, 'the talk between two answers of the agent');
    await r.send('shown to a goal', null, { ...at('eyes'), line: 'Build it like in my mock-up.', history: first }); assert.ok(b.of('work').at(-1).raw.includes('Build it like in my mock-up.')); assert.equal(seen(b), 0, 'a goal');
    assert.equal((await r.send('blind', 'Build it.', { ...at('plain'), history: first })).at(-1).type, 'done'); assert.equal(seen(a), 0);
  });
});
