// Work that goes on in a chat without a reply: a helper that the person wrote to while the chat was idle, and a Time-skip run. The mode, the Stop button
// and the row of the helper hold for it too. Real page modules, the real host and the real Harness.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync } from 'node:fs';
import { until, wait } from './helpers/goals-rig.mjs';
import { openWindow, realHost } from './helpers/goals-page.mjs';
test.after(() => { setTimeout(() => process.exit(process.exitCode ?? 0), 800); });   // the page's own timers would keep the process open

const opt = { skip: process.env.STRATA_HARNESS_DIR ? false : 'set STRATA_HARNESS_DIR to the staged Strata Harness', timeout: 120_000 };

test('a helper that works in an idle chat: its row says so, the picked mode holds for it, Stop of the chat ends it', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model);
  const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'bypass' });
  const has = file => readdirSync(h.home, { recursive: true }).some(f => String(f).endsWith(file)), idle = async () => !(await h.api('/api/chat/active')).turns.length && !a.S.liveChatIds().length;
  await a.S.sendMessage('SCRIPT:spawn 1 echo READY', { target: id }); await until(idle, 'the chat rests');
  const row = () => a.chat(id).agents[0], tell = message => h.api('/api/chat/helper', { sessionId: id, helperId: row().id, message, delivery: 'queue' });
  assert.equal(row().status, 'completed');

  await tell('SCRIPT:slow 100'); await tell('SCRIPT:call write {"file_path":"after-plan.txt","content":"x"}');
  await until(() => row().status === 'working', 'the row says that the helper works', 3000); assert.ok(await idle(), 'the chat itself rests');
  const told = a.S.getState().toasts.length; a.S.setChatPreferences(id, { mode: 'plan' });
  await until(() => h.worker.requests.some(q => q.lastRole === 'tool' && q.raw.includes('after-plan.txt')), 'the call of the helper is answered');
  await until(() => row().status === 'completed', 'the row says that the helper is done'); await until(idle, 'the chat has read the report');
  assert.deepEqual([a.chat(id).preferences.mode, has('after-plan.txt'), a.S.getState().toasts.slice(told).map(x => x.title)], ['plan', false, []]);

  await tell('SCRIPT:slow 1500'); await until(() => row().status === 'working', 'the helper works again', 5000);
  const sent = a.S.sendMessage('SCRIPT:slow 1500 chat', { target: id }); await until(() => h.worker.requests.some(q => q.raw.includes('1500 chat')), 'the reply runs');
  await wait(300); const closed = h.worker.aborted; a.S.stopSession(id); await sent;
  await until(() => h.worker.aborted === closed + 2, 'the model works for neither of them', 5000); await until(() => row().status === 'cancelled', 'the row says that it was stopped', 5000);
  await until(idle, 'the chat rests'); assert.equal(await a.S.changeTrash(id), true, 'nothing is in the way of the Trash');
});

test('a command typed into a running answer or behind a goal is no word for the model: it waits and keeps its promise', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model); const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'bypass' });
  const has = file => readdirSync(h.home, { recursive: true }).some(f => String(f).endsWith(file)), rest = () => until(() => !a.S.liveChatIds().length, 'the chat rests'), lines = ['/research x', '/time-skip x', '/loop 5m x', '/compact', '/goal build x'];
  const say = (how, line) => how(id, line, a.chat(id).messages.at(-1).requestId, () => {});
  const answer = a.S.sendMessage('SCRIPT:slow 60', { target: id }); await until(() => h.worker.requests.some(q => q.raw.includes('slow 60')), 'it answers'); await wait(500);
  for (const line of lines) assert.equal(await say(a.S.steerMessage, line), false, line);
  const plan = '/plan SCRIPT:call write {"file_path":"by-plan.txt","content":"x"}'; assert.equal(await say(a.S.steerMessage, plan), false); assert.ok(a.S.parkMessage(id, plan, a.chat(id).messages.at(-1).requestId));
  await answer; await until(() => h.worker.requests.some(q => q.lastRole === 'tool' && q.raw.includes('by-plan.txt')), 'the plan is made after the answer'); await rest(); assert.equal(has('by-plan.txt'), false, 'a plan only looks');
  const goal = a.S.sendMessage('/goal SCRIPT:firstslow colours', { target: id }); await until(() => h.worker.requests.some(q => q.raw.includes('firstslow colours')), 'the goal works'); await wait(500);
  for (const line of [plan, ...lines]) assert.equal(await say(a.P.queueMessage, line), false, line);
  assert.equal(await say(a.P.queueMessage, 'make it blue'), true, 'words wait behind the goal'); a.S.stopSession(id); await goal; await rest();
  assert.ok(!h.worker.requests.some(q => /5m x|build x|research x/.test(q.raw)), 'the model has read none of them');
});

test('in Ask first a helper that works in an idle chat hears that nobody is there, not that the person said no; a Time-skip run that nobody knows is named as that', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model); const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'manual' });
  await a.S.sendMessage('SCRIPT:spawn 1 echo READY', { target: id }); await until(async () => !(await h.api('/api/chat/active')).turns.length && !a.S.liveChatIds().length, 'the chat rests');
  await h.api('/api/chat/helper', { sessionId: id, helperId: a.chat(id).agents[0].id, message: 'SCRIPT:call write {"file_path":"ask.txt","content":"x"}', delivery: 'queue' });
  const told = () => h.worker.requests.find(q => q.lastRole === 'tool' && q.raw.includes('ask.txt')); await until(told, 'the call is answered');
  assert.match(told().raw, /Nobody is here to allow this/); assert.doesNotMatch(told().raw, /user rejected/);
  assert.deepEqual(await h.api('/api/timeskip/apply', { id: '0123456789abcdef', restore: true }), { error: 'No such Time-skip run.' });
});

test('a model connection that is removed while a chat and its helper work gets nothing more from them, and the chat says why', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model); const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'bypass' });
  const answer = a.S.sendMessage('SCRIPT:spawn 1 slow 100', { target: id }); await until(() => a.chat(id).agents?.[0]?.status === 'working', 'the helper works'); await wait(300);
  await fetch(h.base + '/api/model-providers/' + h.model.connectionId, { method: 'DELETE' }); const n = h.worker.requests.length;
  await answer; assert.equal(a.chat(id).messages.at(-1).error, 'This API model is no longer available. Choose another model in the chat picker.'); assert.equal(h.worker.requests.length, n);
});

test('the rows of the helpers are on the disk while the reply still runs, so the end of the app loses none', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model); const id = a.S.newSession().id; a.S.setChatPreferences(id, { mode: 'bypass' });
  void a.S.sendMessage('SCRIPT:multi {"calls":[["subagent",{"description":"quick","prompt":"SCRIPT:echo READY"}],["subagent",{"description":"slow","prompt":"SCRIPT:slow 4000"}]],"say":"started"}', { target: id }).catch(() => {});
  await until(() => a.chat(id).agents?.map(x => x.status).sort().join() === 'completed,working', 'one works, one is done'); assert.equal(a.S.liveChatIds().length, 1);
  await until(async () => (await h.api('/api/chats/' + id)).session.agents?.map(x => x.status).sort().join() === 'completed,working', 'both are saved', 3000);
  a.source.close();
});

test('a Time-skip run hears what was said in the chat; the Stop button of the chat ends it, and the chat hears what became of it', opt, async t => {
  const h = await realHost(t), a = await openWindow('a', h.base); a.S.selectRemoteModel(h.model);
  const id = a.S.newSession().id, job = () => a.chat(id)?.timeSkips?.at(-1)?.job;
  await a.S.sendMessage('The colour is always PURPLE-77.', { target: id });
  await a.S.sendMessage('/time-skip Build the shop. SCRIPT:planslow'); await until(() => job()?.phase === 'generating' && h.worker.requests.some(q => /You are on step 2 of 3/.test(q.raw)), 'the second step runs', 60_000);
  assert.equal(h.worker.requests.filter(q => /Build the shop/.test(q.raw) && q.toolNames.length && !/biggest lever/.test(q.raw) && !q.raw.includes('PURPLE-77')).length, 0, 'the plan and every step');
  assert.deepEqual(a.S.liveChatIds(), [id]); a.S.stopSession(id);
  await until(() => job().phase === 'cancelled' && !a.S.liveChatIds().length, 'the run has ended', 12_000);
  const n = h.worker.requests.length; await wait(1500); assert.equal(h.worker.requests.length, n, 'nothing works on');
  await a.S.sendMessage('SCRIPT:echo go on', { target: id }); assert.ok(h.worker.requests.some(q => q.raw.includes('go on') && /time-skip Build the shop[^]*Nothing of it is in the folder/.test(q.raw)));
});
