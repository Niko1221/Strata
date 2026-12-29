// A goal of the engine works in the chat as it is now: mode, model, folder, rules, blocked places, pictures. Nothing of an earlier run is used again.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';
import { createChatNow } from '../server/agent/chat-now.mjs';
import { createGoalChain } from '../server/agent/goal-chain.mjs';
import { createPoints } from '../server/agent/goal-points.mjs';
import { GatewayClient } from '../server/agent/gateway-client.mjs';
import { CHECK, READ, bench, finish, lab, skip, sleep, startModel, until, write } from './helpers/goal-rig.mjs';
import { world } from './helpers/goal-versions-rig.mjs';
const opt = { skip, timeout: 400_000 }, words = x => x.end?.message ?? x.text ?? x.gone, files = { 'a.txt': '0', 't.mjs': CHECK };

test('what a chat is now: the last message or pick, the model that is chosen in the saved chat, the local model that is loaded', () => {
  let saved = null, local = 'one', folder = '/a'; const heard = [], now = createChatNow({ saved: () => saved, localId: () => local, folder: () => { if (!folder) throw new Error('gone'); return folder; }, changed: (c, m) => heard.push(m) }), api = { connectionId: 'k', modelId: 'm' };
  assert.deepEqual(now.of('c'), { dir: '/a', opts: null }, 'nobody knows its mode');
  assert.equal(now.of('c', { mode: 'bypass', choice: api }).opts.choice.modelId, 'm', 'after a restart: what the open run knew');
  now.message('c', { choice: { instanceId: 'one' }, mode: 'bypass', thinking: 'High', thinkingBudget: 0 }); local = 'two'; assert.deepEqual(now.of('c', { mode: 'plan', choice: api }).opts, { choice: { instanceId: 'two' }, mode: 'bypass', thinking: 'High', thinkingBudget: 0 }, 'another model was loaded');
  local = null; assert.equal(now.of('c').opts.choice.instanceId, 'one', 'none is loaded: it waits for the one it had');
  saved = { remoteModel: api, thinking: 'Low' }; now.mode('c', 'manual'); assert.deepEqual(now.of('c').opts, { choice: api, mode: 'manual', thinking: 'Low', thinkingBudget: 0 }); saved = { remoteModel: null }; assert.equal(now.of('c').opts.choice.connectionId, undefined);
  folder = null; assert.equal(now.of('c').dir, null); assert.deepEqual(heard, ['bypass', 'manual']); now.forget('c'); assert.equal(now.of('c').opts, null);
});

test('the chain asks at each start: a finished run gives nothing on, an open one stays in its folder and says so; pictures go with the goals of their message', async t => {
  const root = mkdtempSync(join(tmpdir(), 'belongs-')), dir = join(root, 'one'), other = join(root, 'two'); mkdirSync(dir); mkdirSync(other); let now = { dir, opts: { mode: 'bypass', choice: 'A' } }; const asked = [], seen = [];
  const chain = createGoalChain({ root: join(root, 'data'), settings: (c, known) => { asked.push(known); return now; }, runGoal: async o => { seen.push([o.goal.text, o.run.folder, o.run.opts.choice, o.images.map(p => p.name)]); return { end: 'ended', phase: 'complete', label: 'look', why: 'seen', files: [] }; } });
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); const go = async () => { for (let i = 0; i < 9 && chain.get('c').state === 'working'; i++) await chain.tick(); return chain.get('c').state; };
  assert.match(chain.command('c', '1. a\n2. b', { ...now, images: [{ url: 'x', name: 'p1' }] }), /The picture goes along/); chain.command('c', 'c'); await chain.tick(); now = { dir: other, opts: { mode: 'bypass', choice: 'B' } };
  assert.throws(() => chain.command('c', 'd'), /still has goals in .*one\. The folder of this chat is .*two now/); assert.match(chain.command('c', 'status'), /These goals work in .*one\. The folder of this chat is .*two now/); assert.match(chain.command('c', 'resume'), /^Going on\. These goals work in/);
  assert.equal(await go(), 'done'); assert.doesNotMatch(chain.command('c', 'status'), /These goals work/); now.opts = { mode: 'plan', choice: 'C' }; asked.length = 0;
  assert.throws(() => chain.command('c', 'd'), /nothing starts in Read only/); assert.deepEqual(asked, [null], 'nothing of the run that is over'); now.opts = { mode: 'bypass', choice: 'C' }; assert.match(chain.command('c', 'd'), /is set/); assert.equal(await go(), 'done');
  assert.deepEqual(seen.map(([text, folder, choice, p]) => [text, folder.endsWith('two'), choice, p]), [['a', false, 'A', ['p1']], ['b', false, 'B', ['p1']], ['c', false, 'B', []], ['d', true, 'C', []]]);
  assert.equal(chain.rows.pictures(chain.rows.goals(chain.rows.runs(false)[0].id)[0].pictures).length, 0, 'the last goal that needed it is over');
});

const chunk = (type, data) => { const b = Buffer.concat([Buffer.from(type), data]), n = Buffer.alloc(4), c = Buffer.alloc(4); n.writeUInt32BE(data.length); c.writeUInt32BE(crc32(b)); return Buffer.concat([n, b, c]); }, head = Buffer.alloc(13); head.writeUInt32BE(8, 0); head.writeUInt32BE(8, 4); head[8] = 8; head[9] = 2;
const PNG = 'data:image/png;base64,' + Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', deflateSync(Buffer.alloc(8 * 25, 0))), chunk('IEND', Buffer.alloc(0))]).toString('base64');
/** Rows, saves and loop are real, the session is played. A list of two whose shared check is still red when both are done; then a reply runs. meanwhile(L, n): in session n; what it gives back ends that session. */
async function stillRed(t, meanwhile = async () => {}) {
  let talks = false, L = null; const now = createChatNow({ folder: () => L.dir, changed: (c, m) => L?.chain.mode(c, m) }); now.message('c', { choice: { instanceId: 'i' }, mode: 'bypass' });
  const modes = []; L = world(t, async (S, o) => { modes.push(o.run.opts.mode); await S.write('a.txt', o.goal.text); const r = await meanwhile(L, S.nth); if (S.nth === 2) talks = true; return r ?? S.done({ level: { state: o.goal.by === 'check' ? 'passed' : 'failed' } }); }, { settings: now.of, ready: () => (talks ? 'Waiting for your message to be answered' : null) });
  const say = text => L.chain.command('c', text, now.of('c')), pass = async (n = 6) => { for (let i = 0; i < n; i++) { L.clock += 20_000; await L.chain.tick(); } }; say('check: node t.mjs\n1. one\n2. two'); for (const end = Date.now() + 60_000; !talks && Date.now() < end;) await L.chain.tick(); await pass(3);
  return { L, now, modes, say, pass, free: () => { talks = false; return pass(); }, state: () => { const { state, why } = L.chain.view('c').run; return [state, why]; } };
}
test('the extra goal for a check that is still red behind a list is a goal like the others: another mode, /goal pause and "stop after this goal" reach it before it starts', async t => {
  const m = await stillRed(t); m.now.mode('c', 'manual'); await m.free(); assert.deepEqual([m.state()[0], m.modes], ['done', ['bypass', 'bypass', 'manual']]);
  const x = await stillRed(t); assert.deepEqual(x.L.chain.view('c').run.next.map(g => g.text), ['Make this check pass: node t.mjs']); x.now.mode('c', 'plan'); await x.free(); assert.deepEqual([x.state()[0], x.L.sessions.length], ['paused', 2]); assert.match(x.state()[1], /nothing starts in Read only/);
  assert.throws(() => x.say('resume'), /nothing starts in Read only\..*then type \/goal resume$/, 'the word that goes on'); x.now.mode('c', 'bypass'); await x.pass(); assert.equal(x.L.sessions.length, 2, 'a wider mode starts nothing'); x.say('resume'); await x.pass(); assert.deepEqual([x.state()[0], x.L.sessions.length], ['done', 3]);
  const p = await stillRed(t); assert.match(p.say('pause'), /^Paused\./); await p.free(); assert.deepEqual([p.state()[0], p.L.sessions.length], ['paused', 2]);
  const a = await stillRed(t, async (L, n) => { if (n === 2) L.chain.command('c', 'stop after this goal'); }); await a.free(); assert.deepEqual([a.state(), a.L.sessions.length], [['paused', 'You wanted it to stop after that goal'], 2]);
});
/** The disk refuses one write of the run: the first that `which` names. */
const refuseOnce = (L, which) => { const { rows } = L.chain, put = rows.putRun, was = { hit: false }; rows.putRun = r => { if (!was.hit && which(r)) { was.hit = true; throw Object.assign(new Error('disk full'), { errcode: 13 }); } return put(r); }; return was; };
test('the disk refuses what comes behind a goal: /goal pause and /goal edit reach it all the same, and new words keep their picture', async t => {
  const extra = r => r.goal === null && r.list[0]?.by === 'check', late = async () => { let hit; const m = await stillRed(t, (L, n) => { if (n === 2) hit = refuseOnce(L, extra); }); assert.deepEqual([hit.hit, m.L.run().list.length], [true, 0], 'it is not on the list'); return m; };
  const p = await late(); assert.match(p.say('pause'), /^Paused\./); await p.free(); assert.deepEqual([p.state()[0], p.L.sessions.length], ['paused', 2]); p.say('resume'); await p.pass(); assert.deepEqual([p.state()[0], p.L.sessions.length], ['done', 3]);
  const e = await late(); assert.equal(e.say('edit make a.txt right'), 'Changed.'); await e.free(); assert.deepEqual([e.state()[0], e.L.rows().map(r => r.text)], ['done', ['one', 'two', 'make a.txt right']]);
  const seen = [], pic = name => ({ dir: L.dir, opts: { mode: 'bypass' }, images: [{ url: 'x', name }] }); let hit;
  const L = world(t, async (S, o) => { seen.push([o.goal.text, o.images.map(x => x.name)]); await S.write('a.txt', o.goal.text); if (S.nth === 1) { L.chain.command('c', 'edit in blue', pic('p2')); hit = refuseOnce(L, r => r.goal === null && !r.edit && r.list.length); } return S.done(); });
  L.chain.command('c', 'in red', pic('p1')); await L.go(); assert.equal(hit.hit, true); assert.deepEqual(seen, [['in red', ['p1']], ['in blue', ['p1', 'p2']]]);
});

test('new words of the person for a goal that the app made: it is a goal of the person from then on, whether it waits or works', async t => {
  const by = m => m.L.chain.rows.goals(m.L.run().id).map(g => [g.by, g.text]), waits = await stillRed(t); assert.equal(waits.say('edit make a.txt right'), 'Changed.'); await waits.free(); assert.deepEqual([waits.state()[0], by(waits).at(-1)], ['done', ['person', 'make a.txt right']]);
  const works = await stillRed(t, async (L, n) => { if (n !== 3) return; assert.equal(L.chain.goalOf('c').by, 'check'); L.chain.command('c', 'edit make a.txt right'); return { end: 'stopped' }; }); await works.free(); assert.deepEqual([works.state()[0], works.L.sessions.length, by(works).slice(2)], ['done', 4, [['person', 'make a.txt right']]]);
});

test('"stop after this goal" and then new words that the goal does not hear: they wait. A pause while the changed files are looked up holds', async t => {
  const L = world(t, async (S, o) => { await S.write('a.txt', o.goal.text); if (S.nth === 1) { L.say('stop after this goal'); L.say('edit later words'); } return S.done(); });
  L.say('only one'); await L.go(); assert.deepEqual([L.run().state, L.run().why, L.sessions.length], ['paused', 'You wanted it to stop after that goal', 1]); L.say('resume'); await L.go(); assert.deepEqual(L.rows().map(r => r.text), ['only one', 'later words']);
  const base = mkdtempSync(join(tmpdir(), 'belongs-')); let looked = null; const points = o => { const p = createPoints({ ...o, options: { reserve: 0, patience: 100, home: base } }), real = p.touched; p.touched = async r => { const x = await real(r); looked?.(); looked = null; return x; }; return p; };
  const P = world(t, async (S, o) => { await S.write('a.txt', o.goal.text); if (S.nth > 1) return S.done(); P.say('edit in blue'); looked = () => P.say('pause'); return { end: 'stopped' }; }, { base, points });
  P.say('in red'); await P.go(); assert.deepEqual([looked, P.run().state, P.run().why, P.sessions.length], [null, 'paused', 'You paused it', 1]); P.say('resume'); await P.go(); assert.deepEqual([P.run().state, P.rows().map(r => r.text)], ['done', ['in blue']]);
});

test('pictures and new words: those of /goal edit go along with those of the goal, also when it ended before it heard them, and Clear deletes them', async t => {
  const root = mkdtempSync(join(tmpdir(), 'belongs-')), dir = join(root, 'ws'), now = { dir, opts: { mode: 'bypass' } }, pic = name => ({ ...now, images: [{ url: 'x', name }] }), seen = []; mkdirSync(dir); let wait = true, free = null;
  const chain = createGoalChain({ root: join(root, 'data'), settings: () => now, ready: () => (wait ? 'later' : null), runGoal: async o => { seen.push([o.goal.text, o.images.map(p => p.name)]); if (o.goal.text === 'slow') await new Promise(r => { free = r; }); return { end: 'ended', phase: 'complete', label: 'look', why: 'seen', files: [] }; } });
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); const go = async () => { wait = false; chain.resume('c'); for (let i = 0; i < 9 && chain.get('c').state !== 'done'; i++) await chain.tick(); wait = true; }, ids = () => chain.get('c').list.flatMap(g => g.pictures ?? []);
  chain.command('c', '1. a\n2. b', pic('p1')); assert.equal(chain.command('c', 'edit new a', pic('p2')), 'Changed. The picture goes along.'); assert.equal(chain.command('c', 'edit newer a', now), 'Changed.'); await go(); assert.deepEqual(seen.splice(0), [['newer a', ['p1', 'p2']], ['b', ['p1']]]);
  chain.command('c', 'slow', pic('p3')); wait = false; const run = chain.tick(); await until(() => free, 'it works'); assert.equal(chain.command('c', 'edit late', pic('p4')), 'Changed. The goal goes on with the new words. The picture goes along.'); wait = true; free(); await run;
  assert.match(chain.command('c', 'edit later', now), /^Changed\.$/, 'the new words are the next goal, and can be changed again'); await go(); assert.deepEqual(seen.splice(0), [['slow', ['p3']], ['later', ['p3', 'p4']]]);
  // No more than a message can have: the newest stay, and the answer says it.
  chain.command('c', 'like it', pic('p6')); assert.equal(chain.command('c', 'edit like these', { ...now, images: ['q1', 'q2', 'q3', 'q4'].map(name => ({ url: 'x', name })) }), 'Changed. Only the newest 4 pictures go along.'); assert.equal(chain.command('c', 'edit like this', pic('q5')), 'Changed. Only the newest 4 pictures go along.'); await go(); assert.deepEqual(seen.splice(0), [['like this', ['q2', 'q3', 'q4', 'q5']]]);
  chain.command('c', 'one more', pic('p5')); const [id] = ids(); assert.equal(chain.rows.pictures([id]).length, 1); chain.command('c', 'clear'); assert.equal(chain.rows.pictures([id]).length, 0);
});

test('Try again: with the pictures, without a check that the model wrote; a refusal leaves the question; the old goal no longer needs the person, and a second click does nothing', async t => {
  const root = mkdtempSync(join(tmpdir(), 'belongs-')), dir = join(root, 'ws'), now = { dir, opts: { mode: 'bypass' } }, seen = []; mkdirSync(dir); let code = 'stuck';
  const chain = createGoalChain({ root: join(root, 'data'), settings: () => now, runGoal: async o => { seen.push([o.goal.text, o.goal.check, o.images.map(p => p.name)]); return { end: 'ended', phase: 'blocked', code, why: 'the key', note: 'the key', files: [], check: 'node mine.mjs' }; } });
  t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); }); const go = async () => { for (let i = 0; i < 9 && chain.get('c').state === 'working'; i++) await chain.tick(); }, again = goal => chain.page('again', { chatId: 'c', goal }), of = () => { const { run } = chain.view('c'); return [run.rows.map(r => r.word), run.asks.map(a => a.seq)]; };
  chain.command('c', 'like the picture', { ...now, images: [{ url: 'x', name: 'design.png' }] }); await go(); assert.deepEqual(of(), [['needs you'], [1]]); now.opts = { mode: 'plan' }; await assert.rejects(again(1), /Read only/); assert.deepEqual(of(), [['needs you'], [1]], 'nothing was changed');
  now.opts = { mode: 'bypass' }; code = 'idle'; assert.match((await again(1)).said.map(l => l.text).join(' '), /The picture goes along/); await go(); assert.deepEqual(of(), [['not reached', 'not reached'], []]); assert.deepEqual((await again(1)).said, []); await go(); assert.equal(seen.length, 2); await again(2); await go();
  assert.deepEqual(seen, Array(3).fill(['like the picture', null, ['design.png']]), 'also behind a goal that was not reached'); chain.command('c', 'clear'); assert.equal(chain.rows.pictures(chain.rows.goals(chain.rows.runs(false)[0].id).flatMap(g => g.pictures)).length, 0);
});

test('Try again from the saved versions after Clear, in another chat with this folder: the rules of the list go along, mode and folder are those of this chat; not while goals are turned off', async t => {
  const seen = [], mode = { c: 'bypass', d: 'plan' }; let off = false; const L = world(t, async (S, o) => { seen.push([o.run.chat, o.run.folder, o.card.rules]); await S.write('a.txt', String(seen.length)); return S.fail('idle'); }, { off: x => off && x === 'goals', settings: (chat, known) => ({ dir: null, opts: known ?? { mode: mode[chat] } }) }), again = () => L.chain.page('again', { chatId: 'd', dir: L.dir, goal: 1 }), rules = ['Never delete c.txt'];
  L.say('1. one\n2. two\n\nRules:\n- Never delete c.txt'); await L.go(); L.say('clear'); await assert.rejects(again(), /nothing starts in Read only/); mode.d = 'bypass'; off = true; await assert.rejects(again(), /Goals are turned off/); off = false; assert.equal(L.chain.get('d'), null); await again(); while (L.chain.get('d').state !== 'done') { await L.chain.tick(); await sleep(1); }
  const at = realpathSync.native(L.dir); assert.deepEqual(seen, [['c', at, rules], ['c', at, rules], ['d', at, rules]]);
});

test('ticks of the start card count for its words for ten minutes; ticks that were taken out again count no more', async t => {
  const root = mkdtempSync(join(tmpdir(), 'belongs-')), dir = join(root, 'ws'), now = { dir, opts: { mode: 'manual' } }; mkdirSync(dir); let clock = 1e9; const chain = createGoalChain({ root: join(root, 'data'), now: () => clock, settings: () => now, ready: () => 'later' }); t.after(() => { chain.close(); rmSync(root, { recursive: true, force: true, maxRetries: 5 }); });
  for (const [ms, edits] of [[60_000, true], [600_000, undefined]]) { await chain.page('rights', { chatId: 'c', text: 'one', edits: true }); clock += ms; chain.command('c', 'one', now); assert.equal(chain.get('c').rights?.edits, edits); chain.command('c', 'clear'); }
  for (const edits of [true, false]) await chain.page('rights', { chatId: 'c', text: 'one', edits }); chain.command('c', 'one', now); assert.equal(chain.get('c').rights, null); chain.command('c', 'clear');
  await chain.page('rights', { chatId: 'c', text: 'one', edits: true }); chain.mode('c', 'plan'); chain.mode('c', 'manual'); chain.command('c', 'one', now); assert.equal(chain.get('c').rights, null, 'Read only drops them');
});

test('Try again: a goal that was not reached starts with its pictures, also after a restart of the app; one that was reached, a list in another folder and Clear leave none behind', async t => {
  const seen = [], pic = name => ({ dir: L.dir, opts: { mode: 'bypass' }, images: [{ url: 'x', name }] }), kept = () => { const all = L.chain.rows.runs(false).flatMap(r => L.chain.rows.goals(r.id)).flatMap(g => g.pictures ?? []); return L.chain.rows.pictures([...new Set(all)]).map(p => p.name); }; let how = 'idle', mode = 'bypass', dir = null;
  const L = world(t, async (S, o) => { seen.push([o.goal.text, o.images.map(p => p.name)]); await S.write('a.txt', String(seen.length)); return how ? S.fail(how) : S.done(); }, { settings: () => ({ dir: dir ?? L.dir, opts: { mode } }) }), again = goal => L.chain.page('again', { chatId: 'c', goal }).then(r => r.said.map(l => l.text).join(' '));
  L.chain.command('c', 'like it', pic('p1')); await L.go(); await L.close(); L.open(); assert.match(await again(1), /The picture goes along\./); await L.go(); assert.deepEqual(seen.splice(0), [['like it', ['p1']], ['like it', ['p1']]]);
  how = 'question'; L.chain.command('c', 'ask me', pic('p2')); await L.go(); const open = () => L.chain.rows.asks(L.run().id).filter(a => a.state === 'open').length; assert.equal(open(), 1); mode = 'plan'; await assert.rejects(again(3), /nothing starts in Read only/); assert.equal(open(), 1, 'nothing began, so the question stays'); mode = 'bypass';
  how = null; assert.match(await again(3), /The picture goes along\./); assert.equal(open(), 0); await L.go(); assert.deepEqual(seen.splice(0), [['ask me', ['p2']], ['ask me', ['p2']]]); assert.deepEqual(kept(), ['p1'], 'one that was reached or tried again already keeps none');
  dir = join(L.base, 'other'); mkdirSync(dir); how = 'idle'; await assert.rejects(again(2), e => e.message === `These goals work in ${realpathSync.native(L.dir)}. The folder of this chat is ${realpathSync.native(dir)} now.`); assert.deepEqual([L.run().list, kept()], [[], ['p1']], 'nothing began in the other folder'); L.chain.command('c', 'like it', { ...pic('p3'), dir }); await L.go(); assert.deepEqual([seen.splice(0), kept()], [[['like it', ['p3']]], ['p3']], 'the list before is over'); L.chain.command('c', 'clear'); assert.deepEqual(kept(), []);
});

test('a goal that steps back behind a repair and waits there keeps its pictures. New words typed in that moment are its words: the old ones do not run', async t => {
  const seen = []; let red = false, said = null, L = null; const pic = name => ({ dir: L.dir, opts: { mode: 'bypass' }, images: [{ url: 'x', name }] });
  L = world(t, async (S, o) => {
    if (o.goal.by === 'repair') { red = false; L.chain.command('c', 'edit three in light blue', pic('r')); } else if (red && !o.goal.start && await o.onCall('outside', { check: 'node a', first: 'x' })) { said = L.chain.command('c', 'edit no red\n1. [x] two\n2. [ ] three in blue', pic('q')); return S.fail('outside'); }
    if (!o.goal.start) o.onCall('start', { before: null, old: [] }); seen.push([o.goal.text, o.images.map(p => p.name)]); await S.write('a.txt', o.goal.text); if (o.goal.text === 'two') red = true; return S.done();
  });
  L.chain.command('c', '1. one\n   check: node a\n2. two\n3. three', pic('p')); const run = await L.go(); assert.equal(run.state, 'done', run.why); assert.deepEqual(seen.map(x => x[0]), ['one', 'two', 'Make this check pass again: node a', 'three in light blue']); assert.deepEqual(seen.at(-1), ['three in light blue', ['p', 'q', 'r']]); assert.equal(said, 'Changed. The goal goes on with the new words. The picture goes along.'); assert.deepEqual([run.rows.map(r => r.text), L.run().rules], [['one', 'two', 'three in light blue', 'Make this check pass again: node a'], ['no red']]);
});

test('pictures that could not be handed over stop the start: the goal says it and begins with them a moment later; a model that reads none is told', { skip, timeout: 200_000 }, async t => {
  const real = GatewayClient.prototype.rpc; let lost = 0; GatewayClient.prototype.rpc = function (method, args, ...more) { if (/^\/strata-note/.test(args?.line ?? '') && !lost++) return Promise.resolve({ result: { kind: 'error', text: 'no' } }); return real.call(this, method, args, ...more); }; t.after(() => { GatewayClient.prototype.rpc = real; });
  for (const vision of [true, false]) {
    lost = 0; let url = ''; const L = await bench(t, { files, localInstances: () => (url ? [{ id: 'inst-1', label: 'Scripted', baseUrl: url, modelId: 'scripted-model', context: 32768, slots: 2, vision }] : []) }), said = new Set(); url = L.model.url; L.play(/./, [READ, write('a.txt', 1), finish()]);
    L.goals.command('c', 'like it\ncheck: node t.mjs 1', { dir: L.dir, opts: { mode: 'bypass' }, images: [{ url: PNG, name: 'p.png' }] }); const run = await L.rests('c', 120_000).finally(() => { for (const x of L.goals.rows.goals(L.goals.get('c').id)) said.add(x.back); });
    assert.equal(run.rows[0].state, 'reached'); assert.equal(lost, 2, 'handed over again'); assert.equal(L.asked.length, 3, 'nothing was asked without them'); const first = L.asked[0].rec.raw; assert.deepEqual([first.includes('image_url'), /this model cannot read pictures/.test(first)], [vision, !vision]);
  }
});

let host = null; const up = () => (host ??= (async () => {
  const L = await lab(), home = join(L.root, 'data/agent/home'); mkdirSync(home, { recursive: true }); writeFileSync(join(home, 'person-rules.md'), Array.from({ length: 12 }, (_, i) => `Rule ${i + 1}: ${i === 10 ? 'never delete files in archive' : 'answer in German'}`).join('\n')); await L.start();
  L.put = async (path, body, headers = {}) => { const r = await fetch(L.base + path, { method: 'PUT', headers: { 'content-type': 'application/json', ...headers }, body: JSON.stringify(body) }); return { status: r.status, body: await r.json().catch(() => null) }; };
  L.add = async (name, url, more = {}) => ({ connectionId: (await L.post('/api/model-providers', { kind: 'custom', name, baseUrl: url, protocol: 'openai-chat', apiKey: 'sk-two-0123456789', models: [{ id: name + '-model', name, contextMax: 32768, ...more }] })).body.connections.find(c => c.name === name).id, modelId: name + '-model' }); return L;
})());
test.after(async () => { if (host) await (await host).close(); });
/** A chat whose first goal is done, and then a reply that runs until `free()`. `now`: what this reply was sent with. `type`: words typed into it, the way of the page. */
async function typing(t, id, now = {}) {
  const L = await up(), P = await L.open(id, { files }); L.play(new RegExp(`^${id}: one`), [READ, write('a.txt', 1), finish()]); L.play(new RegExp(`^${id}: two`), [READ, write('b.txt', 5), finish()]);
  await P.send(`/goal ${id}: one\ncheck: node t.mjs 1`); assert.equal((await L.rests(id)).rows[0].state, 'reached'); await until(() => !P.live, 'the page is idle');
  let hold = true; L.talk = async api => { await until(() => !hold || api.closed(), 'let go', 90_000); return api.say('TALK ok'); };
  if (now.folder) { const { folder, ...rest } = now; mkdirSync(folder); for (const [name, text] of Object.entries(files)) writeFileSync(join(folder, name), text); assert.equal((await L.post('/api/chat/folder', { sessionId: id, path: folder })).status, 200); now = rest; }
  const reply = P.send('SAY:x', now), turn = await until(async () => (await L.get('/api/chat/active')).turns.find(t => t.chatId === id && t.state === 'running'), 'the reply runs');
  t.after(() => { hold = false; });      // a red case holds nobody up
  return { L, P, turn, n: L.asked.length, type: (message, path = 'queue') => L.post('/api/chat/' + path, { sessionId: id, requestId: turn.requestId, message }), free: async () => { hold = false; await reply; L.talk = null; } };
}

test('mode: a goal typed into a reply, or sent by a late click, starts nothing in a chat that only reads', opt, async t => {
  const { L, P, n, type, free } = await typing(t, 'mode', { mode: 'plan' }), two = '/goal mode: two\ncheck: node t.mjs 0';
  for (const path of ['queue', 'steer']) { const r = await type(two, path); assert.ok(r.status >= 400, JSON.stringify(r)); assert.match(JSON.stringify(r.body), /nothing starts in Read only/); }
  await free(); assert.match(JSON.stringify((await type(two)).body), /nothing starts in Read only/, 'the reply is over'); await sleep(1000); assert.equal(L.asked.length, n); assert.equal(P.file('b.txt'), null);
  // The pick of a chat where nothing runs is known too, and a wider one starts nothing by itself.
  await L.post('/api/chat/mode', { sessionId: 'mode', mode: 'bypass' }); await sleep(500); assert.equal(L.asked.length, n); assert.match((await type(two)).body.text, /is set/); assert.equal((await L.rests('mode')).rows[1].state, 'reached');
});

test('pick: Read only ends the goal also when the page cannot name the reply that runs; nothing more is written, and the chat itself has the new mode', opt, async t => {
  const L = await up(), P = await L.open('pick', { files, attach: false }); let hold = true, seen = false; t.after(() => { hold = false; L.talk = null; }); L.play(/^pick:/, async (k, api) => { if (k === 1) await until(() => !hold || api.closed(), 'let go', 90_000); return [READ, write('a.txt', 1), finish()][Math.min(k, 2)]; });
  await P.send('/goal pick: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.asked.filter(x => /^pick/.test(x.goal)).length === 2, 'the goal works');
  L.talk = async api => { seen = true; await until(() => !hold || api.closed(), 'let go', 90_000); return api.say('TALK ok'); }; const reply = P.send('SAY:x'); await until(() => seen, 'a reply runs beside it');
  await L.post('/api/chat/mode', { sessionId: 'pick', mode: 'plan' }); const { state, why } = (await L.goal('pick')).run; assert.deepEqual([state, /nothing starts in Read only/.test(why)], ['paused', true]);
  hold = false; await reply; L.talk = null; await sleep(1000); assert.equal(P.file('a.txt'), '0'); assert.match(words(await P.send('/goal resume', { mode: 'plan' })), /nothing starts in Read only/);
  // The page follows the goal and names its reply: the answer is a yes, and the chat's own next words are asked about.
  assert.equal((await P.send('/goal resume')).text, 'Going on.'); hold = true; const goal = await until(async () => (await L.get('/api/chat/active')).turns.find(t => t.chatId === 'pick'), 'the goal goes on');
  const r = await L.post('/api/chat/mode', { sessionId: 'pick', requestId: goal.requestId, mode: 'plan' }); assert.deepEqual([r.status, r.body.applied], [200, true], JSON.stringify(r.body)); hold = false; assert.equal((await L.rests('pick')).state, 'paused'); assert.equal(P.file('a.txt'), '0');
});

test('model: a goal typed into a reply goes to the model of this chat, and not one word of it to the model it had before', opt, async t => {
  const L = await up(); let hold = true; const second = await startModel(async api => { if (api.goal) return api.call(...finish('stuck', 'second')); await until(() => !hold || api.closed(), 'let go', 90_000); return api.say('SECOND ok'); }); t.after(() => { hold = false; return second.close(); });
  const remoteModel = await L.add('Private', second.url), { P, type, free } = await typing(t, 'model', { remoteModel }), n = L.model.requests.length; assert.match((await type('/goal model: two PRIVATE-WORDS')).body.text, /is set/); hold = false; await free();
  await L.rests('model'); const at = m => m.requests.filter(r => r.raw.includes('PRIVATE-WORDS') && r.tools.includes('finish')).length; assert.equal(L.model.requests.slice(n).filter(r => r.raw.includes('PRIVATE-WORDS')).length, 0); assert.ok(at(second) > 0); assert.equal(P.file('b.txt'), null);
});

test('folder: a goal typed into a reply works in the folder that the chat has now', opt, async t => {
  const L = await up(), folder = join(L.root, 'moved'), { P, type, free } = await typing(t, 'folder', { folder }); L.play(/^folder: two/, [['glob', { pattern: '*' }], write('b.txt', 5), finish()]); assert.match((await type('/goal folder: two\ncheck: node t.mjs 0')).body.text, /is set/); await free(); assert.equal((await L.rests('folder')).rows.at(-1).state, 'reached'); assert.equal(P.file('b.txt'), null); assert.equal(P.file('../moved/b.txt'), '5');
});

test('first: the first goal of a chat typed into its reply is no word for the model: the page is told to send it when the reply is over', opt, async t => {
  const L = await up(), P = await L.open('first', { files }); let hold = true, seen = false; t.after(() => { hold = false; L.talk = null; }); L.play(/^first:/, [READ, write('a.txt', 1), finish()]);
  L.talk = async api => { seen = true; await until(() => !hold || api.closed(), 'let go', 90_000); return api.say('TALK ok'); }; const reply = P.send('SAY:x'); await until(() => seen, 'the reply runs');
  const r = await L.post('/api/chat/steer', { sessionId: 'first', requestId: P.live.requestId, message: '/goal first: a.txt holds 1\ncheck: node t.mjs 1' }); assert.equal(r.status, 409, JSON.stringify(r)); assert.equal((await L.post('/api/chat/queue', { sessionId: 'first', requestId: P.live.requestId, message: '/goal first: x' })).status, 409); hold = false; await reply; L.talk = null; await sleep(500);
  assert.equal((await L.goal('first'))?.run ?? null, null); assert.ok(L.model.requests.every(x => !/\/goal first/.test(x.raw)));
});

test('rules: a goal reads the general rules and the AGENTS.md of the project like a reply of the chat', opt, async () => {
  const L = await up(), P = await L.open('rules', { files: { ...files, 'AGENTS.md': `# Rules\nFIRST-RULE\n${Array.from({ length: 90 }, (_, i) => `- line ${i} ${'x'.repeat(76)}`).join('\n')}\nLAST-RULE never touch the folder archive.\n` } }); L.play(/^rules:/, [READ, write('a.txt', 1), finish()]);
  await P.send('SAY:x'); const chat = L.model.requests.at(-1); await P.send('/goal rules: a.txt holds 1\ncheck: node t.mjs 1'); await L.rests('rules'); const goal = L.asked.findLast(x => /^rules:/.test(x.goal)).rec, part = (r, re) => re.exec(r.raw)?.[0];
  for (const w of ['Rule 1:', 'Rule 8:', 'Rule 9:', 'Rule 11: never delete files in archive', 'FIRST-RULE', 'LAST-RULE']) assert.deepEqual([w, chat.raw.includes(w), goal.raw.includes(w)], [w, true, true]);
  for (const re of [/The person you are helping set these rules.*?Rule 12: [\w ]+/, /The following workspace instructions.*?LAST-RULE[\w ]+/]) assert.equal(part(goal, re), part(chat, re));
});

test('picture: it is in the first request of the goal, not in the next goal; a model that reads none is named before anything starts', opt, async () => {
  const L = await up(), P = await L.open('picture', { files }), eyes = await L.add('Eyes', L.model.url, { vision: true }), blind = await L.add('Blind', L.model.url, { vision: false }), images = [{ url: PNG, name: 'p.png' }], has = n => L.asked.slice(n).map(x => x.rec.raw.includes('image_url')); L.play(/^picture:/, [READ, write('a.txt', 1), finish()]);
  const no = await P.send('/goal picture: like it', { images, remoteModel: blind }); assert.match(no.gone, /not to read pictures/); assert.equal((await L.goal('picture'))?.run ?? null, null);
  let n = L.asked.length; assert.match(words(await P.send('/goal picture: like it\ncheck: node t.mjs 1', { images, remoteModel: eyes })), /The picture goes along/); assert.equal((await L.rests('picture')).rows[0].state, 'reached'); assert.equal(has(n)[0], true); assert.equal(L.asked.length - n, 3, 'no request more than without it');
  n = L.asked.length; await P.send('/goal picture: again\ncheck: node t.mjs 0', { remoteModel: eyes }); await L.rests('picture'); assert.ok(L.asked.length > n && has(n).every(x => !x));
  // Another model is chosen while the first goal of a list works: the next one is told that it cannot see the picture. And new words bring a picture of their own.
  let hold = true; n = L.asked.length; L.play(/^picture:/, async (k, api) => { if (!k) await until(() => !hold || api.closed(), 'let go', 90_000); return [READ, write('b.txt', n), finish()][Math.min(k, 2)]; });
  await P.send('/goal 1. picture: like this\n2. picture: like that', { images, remoteModel: eyes }); await until(() => L.asked.length > n, 'the first one works'); await P.send('/goal', { remoteModel: blind }); hold = false; await L.rests('picture'); const that = L.asked.slice(n).filter(x => x.goal === 'picture: like that');
  assert.equal(has(n)[0], true); assert.ok(that.length && that.every(x => !x.rec.raw.includes('image_url'))); assert.match(that[0].rec.raw, /this model cannot read pictures/);
  hold = true; n = L.asked.length; await P.send('/goal picture: one', { remoteModel: eyes }); await until(() => L.asked.length > n, 'it works'); assert.equal(words(await P.send('/goal edit picture: like the new one', { images, remoteModel: eyes })), 'Changed. The goal goes on with the new words. The picture goes along.');
  hold = false; await L.rests('picture'); assert.deepEqual([has(n)[0], has(n).at(-1), L.asked.at(-1).goal], [false, true, 'picture: like the new one']);
});

test('blocked: a folder blocked while a goal works is closed from its next call on', opt, async t => {
  const L = await up(); let hold = true; t.after(() => { hold = false; }); L.play(/^blocked:/, async (k, api) => { if (k === 1) await until(() => !hold || api.closed(), 'let go', 90_000); return [READ, ['read', { file_path: 'private/s.txt' }], write('private/n.txt', 'x'), ['grep', { pattern: 'SECRET', path: '.' }], write('a.txt', 1), finish()][Math.min(k, 5)]; });
  const P = await L.open('blocked', { files: { ...files, 'private/s.txt': 'SECRET-WORD' } }); await P.send('/goal blocked: a.txt holds 1\ncheck: node t.mjs 1'); await until(() => L.asked.some(x => /^blocked/.test(x.goal) && x.k === 1), 'the goal works');
  assert.equal((await L.put('/api/agent/tools', { blockedFolders: { add: join(P.folder, 'private') } })).status, 200); hold = false; assert.equal((await L.rests('blocked')).rows[0].state, 'reached');
  assert.equal(L.model.requests.some(r => r.raw.includes('SECRET-WORD')), false); assert.equal(P.file('private/n.txt'), null); assert.match(L.asked.find(x => /^blocked/.test(x.goal) && x.k === 2).last, /blocked in Settings/);
});
