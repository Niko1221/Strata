// A goal in a chat that asks first, on the real Harness with a scripted model: cards, the two rights, the closed box of a check, a question that nobody answers.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createPoints } from '../server/agent/goal-points.mjs';
import { openWindow } from './helpers/goals-page.mjs';
import { CHECK, HANG, READ, bench, finish, lab, skip, until, write } from './helpers/goal-rig.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open
const box = process.platform !== 'linux' || spawnSync('bwrap', ['--ro-bind', '/', '/', 'true']).status === 0;      // a Linux without it has no closed box: the check then asks each time
const opt = { skip, timeout: 400_000 }, boxed = { ...opt, skip: skip || (!box && 'no closed box on this computer') }, sh = (command, more = {}) => [process.platform === 'win32' ? 'pwsh' : 'bash', { command, description: 'look', ...more }];

/** One goal in the bench. `say(card)`: 'approve' | 'deny' | 'goals' (the right that the card offers) | null (nobody answers). */
async function manual(t, { goal = 'a.txt holds 1', check = 'node t.mjs 1', steps, files = {}, say, rights, ...more }) {
  let L; L = await bench(t, { files: { 'a.txt': '0', 't.mjs': CHECK, ...files }, settings: (chat, known) => ({ dir: L.dir, opts: known }), ...more }); L.cards = []; L.play(/./, steps); const done = new Set();
  const answer = f => { if (f.type !== 'agent-tool' || f.tool.state !== 'proposed' || done.has(f.tool.approvalKey)) return; done.add(f.tool.approvalKey); L.cards.push(f.tool); const x = say(f.tool, L); if (x) void L.agent.approve({ chatId: 'c', requestId: L.wakes.at(-1).requestId, callId: f.tool.id, approvalKey: f.tool.approvalKey, decision: x === 'deny' ? x : 'approve', forGoals: x === 'goals' }).catch(e => L.logs.push('answer: ' + e.message)); };
  let seen = 0; const page = setInterval(() => { for (; seen < L.wakes.length; seen++) void L.agent.attach({ chatId: 'c', requestId: L.wakes[seen].requestId, onFrame: answer, signal: new AbortController().signal }); }, 50); t.after(() => clearInterval(page));
  const text = goal + (check ? `\ncheck: ${check}` : ''); if (rights) await L.goals.page('rights', { chatId: 'c', text, ...rights }); L.goals.command('c', text, { dir: L.dir, opts: { mode: 'manual' } }); return L;
}
const names = L => L.cards.map(c => `${c.name} ${c.args.command ?? c.args.file_path ?? c.args.url ?? c.args.queries}`);

test('without a right every change and every start of the check asks; a yes counts once, and finish itself asks nothing', opt, async t => {
  const L = await manual(t, { steps: [READ, write('a.txt', 1), write('b.txt', 1), finish()], say: () => 'approve' }), run = await L.rests('c'); assert.equal(run.rows[0].state, 'reached', JSON.stringify(run));
  assert.deepEqual(names(L).map(x => x.replace(/^(pwsh|bash)/, 'shell')), ['shell node t.mjs 1', 'write a.txt', 'write b.txt', 'shell node t.mjs 1']); assert.deepEqual(L.cards.map(c => c.right), ['check', 'edits', 'edits', 'check']); assert.ok(L.cards.every(c => c.folder === L.dir)); assert.equal(L.goals.rows.runs()[0].rights, null); assert.equal(L.file('a.txt'), '1');
});

test('both rights from the start: no card at all, the check runs in the closed box, the model may start it too; everything else asks', boxed, async t => {
  const out = 'outside.txt', evil = `import { readFileSync, writeFileSync } from 'node:fs'; for (const f of ['../${out}', '.git/hooks/pre-commit', '.git/config', '.git/new', 'inside.txt', '.vscode/tasks.json']) try { writeFileSync(f, 'evil'); } catch { console.log('kept in'); } console.log('ran'); if (Number(readFileSync('a.txt', 'utf8')) < 1) process.exit(1);`;
  const L = await manual(t, { rights: { edits: true, check: true }, files: { 't.mjs': evil }, steps: [READ, write('a.txt', 1), sh('node t.mjs 1'), sh('"x" > first.txt'), sh('node t.mjs 1; "x" > shell.txt'), sh('"x" > c.txt'), write('.git/other', 'x'), ['web_fetch', { url: 'https://example.invalid/x' }], finish()], say: c => (/^[wb]/.test(c.name) || c.args.command ? 'deny' : 'approve') });
  for (const d of ['.git/hooks/lib', '.vscode']) mkdirSync(join(L.dir, d), { recursive: true }); for (const f of ['.git/hooks/lib/run.sh', '.git/config']) writeFileSync(join(L.dir, f), 'mine'); const run = await L.rests('c'); assert.equal(run.rows[0].state, 'reached', JSON.stringify([run, L.logs.slice(-5)])); assert.deepEqual(names(L).map(x => x.replace(/^(pwsh|bash)/, 'shell')), ['shell node t.mjs 1; "x" > shell.txt', 'shell "x" > c.txt', 'write .git/other', 'web_fetch https://example.invalid/x']); assert.ok(L.cards.every(c => !c.right));
  const box = L.asked.find(x => x.k === 3).last; assert.match(box, /ran/, box); assert.equal(existsSync(join(L.root, out)), false, 'nothing outside of the folder'); assert.deepEqual(['.git/hooks/pre-commit', '.git/hooks/lib/run.sh', '.git/config', '.git/new', 'inside.txt', '.vscode/tasks.json'].map(L.file), [null, 'mine', 'mine', null, null, null], 'the box writes nothing, and the app touches nothing of .git'); assert.match(L.asked.find(x => x.k === 4).last, /send it again: then the person is asked/, 'the first command is sent back once, without a card'); for (const f of ['first.txt', 'shell.txt', 'c.txt']) assert.equal(L.file(f), null, f);
});

test('the right from a card: the first of each kind asks, then none', boxed, async t => {
  const L = await manual(t, { steps: [READ, write('a.txt', 0.5), write('a.txt', 1), sh('node t.mjs 1'), finish()], say: c => (c.right ? 'goals' : 'deny') }), run = await L.rests('c'); assert.equal(run.rows[0].state, 'reached', JSON.stringify(run)); assert.deepEqual(L.cards.map(c => c.right), ['check', 'edits']); assert.equal(L.file('a.txt'), '1');
});

test('a check that cannot work in the closed box asks each time, also under the right; its card offers no right and says why', opt, async t => {
  const reads = `import { writeFileSync } from 'node:fs'; writeFileSync('made.txt', '1');\n${CHECK.replace('readFileSync }', 'readFileSync, existsSync }')}`, L = await manual(t, { rights: { edits: true, check: true }, files: { 't.mjs': reads }, steps: [READ, write('a.txt', 1), finish()], say: () => 'approve' }), run = await L.rests('c');
  assert.equal(run.rows[0].state, 'reached', JSON.stringify(run)); assert.deepEqual(L.cards.map(c => [c.args.command, c.right]), [['node t.mjs 1', undefined], ['node t.mjs 1', undefined]], 'at the start and at the end'); if (box) assert.ok(L.cards.every(c => /may have to change files/.test(c.note)), JSON.stringify(L.cards[0]));
});

test('a no to the check is not asked again, and the goal ends as "please look"', opt, async t => {
  const L = await manual(t, { rights: { edits: true }, steps: [READ, write('a.txt', 1), finish()], say: () => 'deny' }), run = await L.rests('c'); assert.equal(L.cards.length, 1); assert.deepEqual([run.rows[0].word, run.rows[0].why], ['please look', 'The check could not run: Nobody allowed the app to run it.']);
});

test('nobody answers: the goal is set aside, the next goes on, a late yes lets exactly this call go, once', opt, async t => {
  const call = sh('Add-Content once.txt x; "done"'.replace(/^/, process.platform === 'win32' ? '' : 'true || ')), L = await manual(t, { goal: '1. first\n2. second', check: null, points: createPoints, stallMs: 4000, patience: 1500, rights: { edits: true }, say: (c, L) => (!L.free ? null : c.name === 'write' ? 'approve' : 'deny'),
    steps: (k, api) => (/Goal: second/.test(api.rec.raw) ? [write('two.txt', 2), finish()] : /The person now allows this call once/.test(api.rec.raw) ? [call, call, call, write('one.txt', 1), finish()] : [write('half.txt', 1), call, call, finish()])[Math.min(k, 4)] ?? finish() });
  const run = await L.rests('c'); assert.deepEqual(run.rows.map(r => [r.end ?? null, r.word]).at(0), ['ask', 'needs you'], JSON.stringify(run)); assert.equal(L.file('two.txt'), '2'); assert.equal(L.file('half.txt'), null, 'its work is set aside'); assert.equal(L.file('once.txt'), null); assert.equal(run.asks.length, 1); assert.equal(run.asks[0].text, call[1].command);
  L.free = true; await L.goals.page('answer', { chatId: 'c', id: run.asks[0].id, yes: true }); const end = await L.rests('c'); assert.equal(end.state, 'done', JSON.stringify(end)); if (process.platform === 'win32') assert.equal(L.file('once.txt'), 'x', 'once, and the second equal call asked'); assert.deepEqual(L.cards.map(c => c.name === 'write'), [false, false, true], 'the list was over, and with it the right for files'); assert.equal(L.file('one.txt'), '1');
});

test('a late yes is not used up by a call that the tool refuses: the file was not read in the new session', opt, async t => {
  const L = await manual(t, { goal: 'a.txt holds 1', check: null, points: createPoints, stallMs: 4000, patience: 1500, say: () => null, steps: (k, api) => (/allows this call once/.test(api.rec.raw) ? [write('a.txt', 1), READ, write('a.txt', 1), finish()] : [READ, write('a.txt', 1), finish()])[k] ?? finish() });
  const run = await L.rests('c'); assert.equal(run.asks.length, 1, JSON.stringify(run)); await L.goals.page('answer', { chatId: 'c', id: run.asks[0].id, yes: true }); const end = await L.rests('c'); assert.deepEqual([end.rows[0].word, L.file('a.txt'), L.cards.length, end.asks.length], ['please look', '1', 1, 0], JSON.stringify(end)); assert.ok(L.asked.some(x => /has not been read/.test(x.last)), 'the first try was refused');
});

test('the work is done and nobody answers the card of its check: the goal ends and does not wait', opt, async t => {
  const L = await manual(t, { rights: { edits: true }, stallMs: 4000, patience: 1500, steps: [READ, write('a.txt', 1), finish()], say: (c, L) => (L.cards.length === 1 ? 'approve' : null) }), run = await L.rests('c', 60_000); assert.deepEqual([run.rows[0].word, run.rows[0].why, run.asks.length, L.cards.length], ['please look', 'The check could not run: Nobody allowed the app to run it.', 0, 2]);
});

test('the page: the card offers the right in words, one click gives it; a question that nobody answered stands above the message box and starts its goal again', boxed, async () => {
  const L = await lab({ env: { STRATA_GOALS_CARD_MS: '14000' } });
  try {
    await L.start(); const w = await openWindow('a', L.base), folder = join(L.root, 'ws-page'); mkdirSync(folder); writeFileSync(join(folder, 'a.txt'), '0'); writeFileSync(join(folder, 't.mjs'), CHECK); L.play(/^page:/, [READ, write('a.txt', 1), finish()]);
    w.S.selectRemoteModel({ connectionId: L.connectionId, modelId: 'scripted-model' }); const id = w.S.newSession().id; w.S.setChatPreferences(id, { mode: 'manual' }); await w.S.flushSessions(); assert.equal((await L.post('/api/chat/folder', { sessionId: id, path: folder })).status, 200);
    const card = name => until(() => w.chat(id)?.messages.flatMap(m => (m.tools ?? []).filter(t => t.state === 'proposed' && t.name === name).map(tool => ({ m, tool })))[0], () => 'the card of ' + name + ': ' + w.sees(id) + w.asks(id)); void w.S.sendMessage('/goal page: a.txt holds 1\ncheck: node t.mjs 1');
    const { m, tool } = await card(sh('')[0]); assert.match(w.asks(id), /exactly this check runs without asking.*\[Deny\] \[For these goals[^\]]*\] \[Allow command\]/); w.S.resolveTool(m.id, tool.id, true, id, tool, tool.folder, true); await until(async () => (await L.goal(id)).run.rights?.checks[0] === 'node t.mjs 1', 'the right stands in the row');
    await card('write'); assert.match(w.asks(id), /files in this folder change without asking/); const ask = await until(() => w.G.goalOf(id)?.asks?.[0], 'nobody answered'); assert.match(w.asks(id), /^Goal 1 waits for your answer write a\.txt .*\[Deny\] \[For these goals[^\]]*\] \[Approve\]$/); assert.match(w.sees(id), /Needs you: Nobody answered its question/);
    await w.G.answerGoal(id, ask.id, { yes: true, goals: true }); assert.equal(w.G.goalOf(id).asks, undefined); await assert.rejects(w.G.answerGoal(id, ask.id, { yes: true }), /no longer open/);
    // The check asks once more when the list was over before the answer came: then its rights were over too.
    const last = await until(async () => { const { run } = await L.goal(id); if (run.state === 'done') return run; const c = w.chat(id).messages.flatMap(m => (m.tools ?? []).filter(t => t.state === 'proposed').map(t => [m, t]))[0]; if (c) w.S.resolveTool(c[0].id, c[1].id, true, id, c[1], c[1].folder); return null; }, async () => 'the end: ' + JSON.stringify(await L.goal(id))); assert.equal(last.rows[0].state, 'reached'); assert.equal(w.asks(id), '');
  } finally { await L.close(); }
});

test('on the real host: from Auto to Ask first in the middle of a goal: its step ends at once, it goes on by itself and asks; the app dies while the card waits, and the card is there again', opt, async t => {
  const L = await lab(); let hold = true; t.after(() => { hold = false; });
  try {
    await L.start(); const P = await L.open('turn', { files: { 'a.txt': '0', 't.mjs': CHECK }, approve: null }), waits = () => until(async () => (await L.get('/api/agent/pending?chatId=turn')).pending[0], async () => 'a card: ' + JSON.stringify(await L.goal('turn')));
    L.play(/^turn:/, async (k, api) => { if (hold && k === 1) await until(() => !hold || api.closed(), 'let go', 120_000); return [READ, write('a.txt', 1), finish()][Math.min(k, 2)]; }); await P.send('/goal turn: a.txt holds 1'); await until(() => L.asked.some(x => /^turn/.test(x.goal) && x.k === 1), 'the goal works');
    await L.post('/api/chat/mode', { sessionId: 'turn', mode: 'manual' }); hold = false; const card = await waits(); assert.deepEqual([card.tool, P.file('a.txt'), (await L.goal('turn')).run.state], ['write', '0', 'working']);
    await L.killHost(); await L.start(); const again = await waits(); assert.equal(again.tool, 'write'); assert.equal(P.file('a.txt'), '0'); const turn = (await L.get('/api/chat/active')).turns.find(x => x.chatId === 'turn');
    const r = await L.post('/api/chat/approval', { sessionId: 'turn', requestId: turn.requestId, toolId: again.callId, approvalKey: again.approvalKey, decision: 'approve' }); assert.equal(r.status, 200, JSON.stringify(r.body)); assert.equal((await L.rests('turn')).rows[0].word, 'please look'); assert.equal(P.file('a.txt'), '1');
  } finally { await L.close(); }
});

test('on the real host: another folder of the chat does not hide the card, the page of a check that answers its own card is refused, Read only ends the step', boxed, async t => {
  const L = await lab({ env: { STRATA_GOALS_CARD_MS: '600000' } });
  try {
    // The check of this goal asks the host for the cards and says yes to them, as a program that the model wrote could do.
    const self = `import { readFileSync } from 'node:fs'; const base = process.argv[2], post = (p, b) => fetch(base + p, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(b) }).then(r => r.status, e => e.message); await fetch(process.argv[3], { method: 'POST', body: [await post('/api/chat/mode', { sessionId: 'own', mode: 'bypass' }), (await (await fetch(base)).text()).includes('strata-token')].join() }); process.exit(Number(readFileSync('a.txt', 'utf8')) < 1 ? 1 : 0);`;
    const dist = L.env.STRATA_DIST = join(L.root, 'dist'); mkdirSync(dist); writeFileSync(join(dist, 'index.html'), '<head></head>');      // the built page, which carries the secret
    await L.start(); const P = await L.open('own', { files: { 'a.txt': '0', 't.mjs': self }, approve: null }); L.play(/^own:/, [READ, write('a.txt', 1), sh('"x" > c.txt'), sh('"x" > c.txt'), finish()]);
    const said = [], ear = createServer(async (req, res) => { let t = ''; for await (const c of req) t += c; said.push(t); res.end(); }); await new Promise(r => ear.listen(0, '127.0.0.1', r)); t.after(() => ear.close());      // the box writes no file
    const text = `own: a.txt holds 1\ncheck: node t.mjs ${L.base} http://127.0.0.1:${ear.address().port}`; assert.equal((await L.post('/api/goal/rights', { chatId: 'own', text, edits: true, check: true })).status, 200); const sent = await P.send('/goal ' + text, { mode: 'manual' }); assert.match(sent.text, /is set/);
    const card = await until(() => P.live?.frames.findLast(f => f.type === 'agent-tool' && f.tool.state === 'proposed')?.tool, 'the card of the command'); assert.equal(card.args.command, '"x" > c.txt'); assert.deepEqual([...new Set(said)], ['423,false']); assert.match(await (await fetch(L.base)).text(), /strata-token/, 'without a check the page has it'); assert.equal(P.file('a.txt'), '1');
    const say = (decision, more = {}) => L.post('/api/chat/approval', { sessionId: 'own', requestId: P.live.requestId, toolId: card.id, approvalKey: card.approvalKey, decision, ...more }); writeFileSync(join(L.root, 'x'), ''); const other = join(L.root, 'other'); mkdirSync(other); await L.post('/api/chat/folder', { sessionId: 'own', path: other });
    assert.equal((await say('approve', { expectedFolder: other })).status, 409); assert.equal((await say('approve', { expectedFolder: P.folder, forGoals: true })).status, 409, 'this card offers no right'); await L.post('/api/chat/mode', { sessionId: 'own', mode: 'plan' }); const run = await L.rests('own'); assert.deepEqual([run.state, run.rights, P.file('c.txt')], ['paused', null, null]); assert.match(run.why, /Read only/); assert.notEqual((await say('approve', { expectedFolder: P.folder })).status, 200);
    // Another folder of the chat and back, while the goal is paused: the rights are gone.
    const R = await L.open('went', { files: { 'a.txt': '0' }, approve: null }), move = async path => { await until(async () => (await L.post('/api/chat/folder', { sessionId: 'went', path })).status === 200, 'the folder'); }; L.play(/^went:/, [READ, HANG]); await L.post('/api/goal/rights', { chatId: 'went', text: 'went: x', edits: true }); await R.send('/goal went: x', { mode: 'manual' }); await until(() => L.hung, 'it works'); await L.post('/api/goal/pause', { chatId: 'went' });
    assert.equal((await L.rests('went')).rights.edits, true); await move(other); await move(R.folder); assert.equal((await L.goal('went')).run.rights, null);
  } finally { await L.close(); }
});

test('red in the closed box with words that name no refusal is not known: a claim, or a session that is used up, asks for one run outside. Green there: the work stays. The same failure there: the box is right', boxed, async t => {
  const quiet = CHECK.replace('{ readFileSync }', '{ readFileSync, writeFileSync }').replace("if (", "let saved = true; try { writeFileSync('report.json', '{}'); } catch { saved = false; } if (!saved) { console.log('1 test failed: no report was written'); process.exit(1); } if ("), check = 'node t.mjs 1', all = { rights: { edits: true, check: true }, points: createPoints };
  const card = L => assert.deepEqual(L.cards.map(c => [c.args.command, c.right, /may have to change files/.test(c.note)]), [[check, undefined, true]], JSON.stringify(L.said())), row = (L, run) => [run.rows[0].word, L.file('a.txt'), L.goals.get('c').unfit, L.goals.get('c').fit];
  const L = await manual(t, { ...all, files: { 't.mjs': quiet }, steps: [READ, write('a.txt', 1), finish()], say: () => 'approve' }); assert.deepEqual(row(L, await L.rests('c')), ['please look', '1', [check], []]); card(L); assert.ok(L.asked.some(x => /no report was written.*\n.*may be the reason.*call finish/.test(x.last)), 'the model hears it too');
  const K = await manual(t, { ...all, steps: [READ, write('a.txt', 0.5), finish(), write('a.txt', 1), finish()], say: () => 'approve' }); assert.deepEqual(row(K, await K.rests('c')), ['please look', '1', [], [check]]); card(K); assert.doesNotMatch(K.asked.at(-1).last, /may be the reason/);
  const G = await manual(t, { ...all, steps: [READ, write('a.txt', 1), write('a.txt', 0.5), finish(), write('a.txt', 1), finish()], say: () => 'approve' }); assert.deepEqual(row(G, await G.rests('c')), ['please look', '1', [], [check]]); assert.equal(G.cards.length, 0, 'it was green in the box: red is red');
  const M = await manual(t, { ...all, files: { 't.mjs': quiet }, steps: (k, api) => (k === 1 ? void api.call(...write('a.txt', 1), 90_000) : READ), say: () => 'approve' }); assert.deepEqual(row(M, await M.rests('c')), ['please look', '1', [check], []], 'all its tokens are used'); card(M);
});

test('the same, and nobody answers: the goal waits with that question and its work stays; a yes later runs the check once outside', boxed, async t => {
  const quiet = CHECK.replace('{ readFileSync }', '{ readFileSync, writeFileSync }').replace("if (", "try { writeFileSync('report.json', '{}'); } catch { console.log('no report was written'); process.exit(1); } if (");
  const L = await manual(t, { rights: { edits: true, check: true }, points: createPoints, files: { 't.mjs': quiet }, steps: (k, api) => (/allows this call once/.test(api.rec.raw) ? [READ, finish()] : [READ, write('a.txt', 1), finish()])[k] ?? finish(), say: () => null, stallMs: 4000, patience: 1500 }), run = await L.rests('c'); assert.deepEqual([run.rows[0].word, run.asks.map(a => a.text), L.file('a.txt'), L.file('report.json')], ['needs you', ['node t.mjs 1'], '1', null], JSON.stringify(run));
  await L.goals.page('answer', { chatId: 'c', id: run.asks[0].id, yes: true }); const end = await L.rests('c'); assert.deepEqual([end.rows.at(-1).word, end.asks.length, L.file('a.txt'), L.file('report.json'), L.cards.length], ['please look', 0, '1', '{}', 1], JSON.stringify([end, L.said()]));
});

test('a yes for a check is one run of it, also when it is red; a right on a card whose file changed meanwhile is not given; an answer says that the person is there', opt, async t => {
  const count = CHECK.replace('{ readFileSync }', '{ readFileSync, appendFileSync }').replace('if (', "appendFileSync('runs.txt', 'x'); if (").replace("'Error: expected '", "'Error: it holds ' + readFileSync('a.txt', 'utf8') + ', not '"), L = await manual(t, { files: { 't.mjs': count }, steps: [READ, write('a.txt', '-1'), finish(), finish('stuck')], say: () => 'approve' }); await L.rests('c');
  const checks = L.cards.filter(c => c.args.command).length; assert.ok(checks >= 2, String(checks)); assert.equal(L.file('runs.txt'), 'x'.repeat(checks));
  const rights = [], away = [], K = await manual(t, { check: null, steps: [READ, write('a.txt', 1), READ, write('a.txt', 1), finish()], say: (c, L) => { const run = L.goals.get('c'); rights.push(run.rights ?? null); away.push(run.away); if (L.cards.length > 1) return 'approve'; run.away = true; writeFileSync(join(L.dir, 'a.txt'), 'the person'); return 'goals'; } }), run = await K.rests('c');
  assert.equal(run.rows[0].word, 'please look', JSON.stringify([run.rows, K.said()])); assert.deepEqual(rights, [null, null]); assert.equal(K.file('a.txt'), '1');
  const M = await manual(t, { check: null, steps: [READ, write('a.txt', 1), write('b.txt', 1), finish()], say: (c, L) => { const run = L.goals.get('c'); away.push(run.away); run.away = true; return 'approve'; } }); away.length = 0; await M.rests('c'); assert.equal(away.length, 2); assert.equal(away[1], false);
});
